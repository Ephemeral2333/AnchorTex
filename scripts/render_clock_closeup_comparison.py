#!/usr/bin/env python3
"""Render close-up clock-dial comparisons for textured and vertex-color meshes."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import kaolin as kal
import nvdiffrast.torch as dr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.camera_utils import render_per_vertex_color_mesh, render_textured_mesh  # noqa: E402


OBJECT = "Crosley_Alarm_Clock_Vintage_Metal"


@dataclass(frozen=True)
class Method:
    label: str
    path: Path
    kind: str
    texture_flip_v: bool = True


def font(size: int) -> ImageFont.ImageFont:
    for candidate in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def make_camera(eye: list[float], res: int, fov_deg: float, device: torch.device):
    eye_np = np.asarray(eye, dtype=np.float32)
    at = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
    world_up = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    gaze = at - eye_np
    if np.linalg.norm(np.cross(gaze, world_up)) < 1e-6:
        up = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        side = np.cross(gaze, world_up)
        up = np.cross(side, gaze)
        up = up / np.linalg.norm(up)
    return kal.render.camera.Camera.from_args(
        eye=eye_np,
        at=at,
        up=up,
        fov=math.radians(fov_deg),
        width=res,
        height=res,
        device=device,
    )


def render_method(method: Method, out_dir: Path, cams, device: torch.device, glctx) -> list[Path]:
    render_dir = out_dir / method.label.replace(" ", "_")
    if method.kind == "textured":
        render_textured_mesh(
            str(method.path),
            cams,
            device,
            str(render_dir),
            glctx,
            save=True,
            normalize_mesh=True,
            texture_flip_v=method.texture_flip_v,
        )
    elif method.kind == "vertex":
        render_per_vertex_color_mesh(str(method.path), cams, device, str(render_dir), glctx)
    else:
        raise ValueError(method.kind)
    return [render_dir / f"albedo_{idx + 1:03d}.png" for idx in range(len(cams))]


def composite(path: Path, size: int) -> Image.Image:
    image = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
    bg.alpha_composite(image)
    return bg.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def make_grid(paths_by_method: list[tuple[str, list[Path]]], out_path: Path, cell: int) -> None:
    title_h = 50
    header_h = 44
    label_w = 120
    pad = 12
    row_h = cell + 26
    cols = [label for label, _ in paths_by_method]
    view_count = len(paths_by_method[0][1])
    width = label_w + len(cols) * (cell + pad) + pad
    height = title_h + header_h + view_count * row_h + pad
    canvas = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_font = font(20)
    header_font = font(12)
    small_font = font(10)
    draw.rectangle((0, 0, width, title_h), fill=(31, 35, 42))
    draw.text((pad, 14), "Clock close-up mesh render comparison", font=title_font, fill=(255, 255, 255))
    draw.text((pad, title_h + 16), "camera", font=header_font, fill=(25, 30, 38))
    for i, col in enumerate(cols):
        x = label_w + i * (cell + pad)
        draw.multiline_text((x + 4, title_h + 8), col, font=header_font, fill=(25, 30, 38), spacing=2)
    for view_i in range(view_count):
        y = title_h + header_h + view_i * row_h
        if view_i % 2 == 0:
            draw.rectangle((0, y, width, y + row_h), fill=(255, 255, 255))
        draw.text((pad, y + 14), f"close {view_i + 1}", font=header_font, fill=(32, 36, 44))
        for method_i, (_label, paths) in enumerate(paths_by_method):
            x = label_w + method_i * (cell + pad)
            canvas.paste(composite(paths[view_i], cell), (x, y + 8))
            draw.text((x, y + cell + 10), paths[view_i].parent.name, font=small_font, fill=(92, 98, 108))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="output/10_大狠劲视觉补图/173_ClockDialDetailDiagnosis/closeup")
    parser.add_argument("--res", type=int, default=1024)
    parser.add_argument("--cell", type=int, default=260)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    device = torch.device("cuda")
    try:
        glctx = dr.RasterizeGLContext(False, device=device)
    except Exception:
        glctx = dr.RasterizeCudaContext(device=device)

    # Directions are based on the official 20-view front-ish clock views, with a narrower FOV.
    cams = [
        make_camera([0.0, -1.618, 0.618], args.res, 23.0, device),
        make_camera([0.0, -1.35, 0.95], args.res, 22.0, device),
        make_camera([0.25, -1.50, 0.70], args.res, 22.0, device),
    ]

    methods = [
        Method(
            "Clean GT",
            Path("datasets/google_scanned_objects/meshes/google_scanned_objects")
            / OBJECT
            / "meshes/model.obj",
            "textured",
            texture_flip_v=False,
        ),
        Method(
            "Screen 288",
            Path("output/10_大狠劲视觉补图/161_ScreenSplatFull54MipmapOfficial/official_eval_full54_screen_splat_288_bicubic")
            / "meshes/google_scanned_objects"
            / OBJECT
            / "models/model_normalized.obj",
            "textured",
            texture_flip_v=True,
        ),
        Method(
            "Screen 1024",
            Path("output/10_大狠劲视觉补图/161_ScreenSplatFull54MipmapOfficial/official_eval_full54_screen_splat_1024_bicubic")
            / "meshes/google_scanned_objects"
            / OBJECT
            / "models/model_normalized.obj",
            "textured",
            texture_flip_v=True,
        ),
        Method(
            "WriteGate 168",
            Path("output/10_大狠劲视觉补图/164_WriteGateBlendSweep/official_eval_full54_writegate_s1200_size256_dual_bce100_168_bicubic")
            / "meshes/google_scanned_objects"
            / OBJECT
            / "models/model_normalized.obj",
            "textured",
            texture_flip_v=True,
        ),
        Method(
            "AtlasBake",
            Path("output/10_大狠劲视觉补图/167_VertexColorFusionFull54/full54_atlasBake_wedge_sub2_a000")
            / "meshes/google_scanned_objects"
            / OBJECT
            / "models/model_normalized.obj",
            "vertex",
        ),
        Method(
            "PC expert",
            Path("output/10_大狠劲视觉补图/166_PCNearestVertexColorFull54/full54_anchorGeom_pcNearestVertex_sub2")
            / "meshes/google_scanned_objects"
            / OBJECT
            / "models/model_normalized.obj",
            "vertex",
        ),
        Method(
            "Local dial T",
            Path("output/10_大狠劲视觉补图/09_纹理重建_局部高清表盘_strength015")
            / f"{OBJECT}_local_dial_texture_recon_strength015/models/model_normalized.obj",
            "textured",
            texture_flip_v=True,
        ),
        Method(
            "Local dial F",
            Path("output/10_大狠劲视觉补图/09_纹理重建_局部高清表盘_strength015")
            / f"{OBJECT}_local_dial_texture_recon_strength015/models/model_normalized.obj",
            "textured",
            texture_flip_v=False,
        ),
    ]

    paths_by_method = []
    for method in methods:
        print(f"[render] {method.label}: {method.path}", flush=True)
        paths_by_method.append((method.label, render_method(method, out_dir, cams, device, glctx)))
    make_grid(paths_by_method, out_dir / "clock_closeup_mesh_render_comparison.png", args.cell)
    print(out_dir / "clock_closeup_mesh_render_comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
