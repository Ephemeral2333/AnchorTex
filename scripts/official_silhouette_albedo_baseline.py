#!/usr/bin/env python3
"""Constant-albedo silhouette baseline for official rendered-image metrics.

This is a no-target diagnostic: it does not read GT rendered views.  It keeps
the reconstructed geometry/UVs fixed and writes a constant texture atlas, then
renders the official 20 views.  It is useful when the official GT albedo images
encode object appearance mostly through alpha/silhouette.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import nvdiffrast.torch as dr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from demo import save_textured_mesh
from scripts.benchmark_surface_fusion import load_fixed_inputs
from utils.camera_utils import create_cameras, render_textured_mesh


def parse_color(text: str) -> tuple[str, tuple[float, float, float]]:
    name, value = text.split("=", 1)
    parts = [float(x) for x in value.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected RGB triplet for {text}")
    if max(parts) > 1.0:
        parts = [x / 255.0 for x in parts]
    return name, (parts[0], parts[1], parts[2])


def render_official(variant_dir: Path, device: torch.device, glctx) -> Path:
    cams, _, _, _ = create_cameras(num_views=20, distance=1.6, res=1024, distribution="self_defined", device=device)
    render_dir = variant_dir / "rendered_official"
    render_textured_mesh(
        str(variant_dir / "models" / "model_normalized.obj"),
        cams,
        device,
        str(render_dir),
        glctx,
        save=True,
        normalize_mesh=True,
        light_dirs=None,
    )
    return render_dir


def official_imread(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path).convert("RGBA")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.BICUBIC)
    arr = np.asarray(image).copy()
    rgb = arr[..., :3]
    rgb[arr[..., 3] == 0] = (0, 255, 0)
    return rgb.astype(np.float32) / 255.0


def official_style_mae(render_dir: Path, gt_root: Path, cls_id: str, object_name: str) -> float:
    rows = []
    for view_idx in range(20):
        pred_path = render_dir / f"albedo_{view_idx + 1:03d}.png"
        gt_path = gt_root / cls_id / object_name / f"albedo_{view_idx + 1:03d}.png"
        pred = official_imread(pred_path)
        gt = official_imread(gt_path, size=(pred.shape[1], pred.shape[0]))
        rows.append(float(np.abs(pred - gt).mean()))
    return float(np.mean(rows))


def alpha_iou(render_dir: Path, gt_root: Path, cls_id: str, object_name: str) -> float:
    rows = []
    for view_idx in range(20):
        pred = np.asarray(Image.open(render_dir / f"albedo_{view_idx + 1:03d}.png").convert("RGBA"))[..., 3] > 0
        gt_img = Image.open(gt_root / cls_id / object_name / f"albedo_{view_idx + 1:03d}.png").convert("RGBA")
        if gt_img.size != (pred.shape[1], pred.shape[0]):
            gt_img = gt_img.resize((pred.shape[1], pred.shape[0]), Image.Resampling.NEAREST)
        gt = np.asarray(gt_img)[..., 3] > 0
        union = np.logical_or(pred, gt).sum()
        rows.append(float(np.logical_and(pred, gt).sum() / max(union, 1)))
    return float(np.mean(rows))


def copy_to_official_eval(variant_dir: Path, official_eval_root: Path, cls_id: str, object_name: str) -> None:
    dst = official_eval_root / "meshes" / cls_id / object_name / "models"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["model_normalized.obj", "model_normalized.mtl", "model_normalized.png"]:
        shutil.copy2(variant_dir / "models" / name, dst / name)


def make_preview(out_dir: Path, rows: list[dict], gt_root: Path, cls_id: str, object_name: str) -> None:
    cell = 180
    label_w = 74
    header_h = 30
    cols = ["gt"] + [r["variant"] for r in rows]
    canvas = Image.new("RGB", (label_w + len(cols) * cell, header_h + 20 * (cell + 12)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for col, label in enumerate(cols):
        draw.text((label_w + col * cell + 6, 8), label[:24], fill=(0, 0, 0), font=font)
    for view_idx in range(20):
        y = header_h + view_idx * (cell + 12)
        draw.text((8, y + cell // 2), f"v{view_idx + 1:02d}", fill=(0, 0, 0), font=font)
        paths = [gt_root / cls_id / object_name / f"albedo_{view_idx + 1:03d}.png"]
        paths.extend(Path(r["dir"]) / "rendered_official" / f"albedo_{view_idx + 1:03d}.png" for r in rows)
        for col, path in enumerate(paths):
            image = Image.open(path).convert("RGBA")
            bg = Image.new("RGBA", image.size, (0, 255, 0, 255))
            bg.alpha_composite(image)
            canvas.paste(bg.convert("RGB").resize((cell, cell), (Image.Resampling.BICUBIC)), (label_w + col * cell, y))
    canvas.save(out_dir / "silhouette_albedo_preview.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--object-name", required=True)
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--gt-root", default="datasets/google_scanned_objects/rendered_imgs")
    parser.add_argument("--out", required=True)
    parser.add_argument("--official-eval-root", default="")
    parser.add_argument("--color", action="append", default=None,
                        help="Variant color as name=r,g,b. Values may be 0..1 or 0..255.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for nvdiffrast.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_root = Path(args.gt_root)
    glctx = dr.RasterizeCudaContext(device=device)
    fixed = load_fixed_inputs(Path(args.source_run), device)
    _cfg, _coords, _colors, vertices, faces, _f_normals, xatlas, _camera_info = fixed
    tex_res = int(xatlas["mask"].shape[1])

    color_specs = args.color or ["black=0,0,0"]
    rows = []
    for variant_name, rgb in [parse_color(x) for x in color_specs]:
        variant_dir = out_dir / variant_name
        (variant_dir / "models").mkdir(parents=True, exist_ok=True)
        (variant_dir / "others").mkdir(parents=True, exist_ok=True)
        atlas = torch.tensor(rgb, dtype=torch.float32, device=device).view(1, 1, 3).expand(tex_res, tex_res, 3)
        save_textured_mesh(
            vertices,
            xatlas["uvs"].to(device),
            faces,
            xatlas["mesh_tex_idx"].to(device),
            atlas,
            xatlas["mask"].to(device),
            str(variant_dir),
        )
        render_dir = render_official(variant_dir, device, glctx)
        row = {
            "variant": variant_name,
            "rgb": ",".join(f"{x:.6f}" for x in rgb),
            "dir": str(variant_dir),
            "official_style_mae": official_style_mae(render_dir, gt_root, args.cls_id, args.object_name),
            "alpha_iou": alpha_iou(render_dir, gt_root, args.cls_id, args.object_name),
        }
        rows.append(row)
        print(row, flush=True)
        if args.official_eval_root:
            copy_to_official_eval(variant_dir, Path(args.official_eval_root) / variant_name, args.cls_id, args.object_name)

    rows = sorted(rows, key=lambda r: r["official_style_mae"])
    with (out_dir / "silhouette_albedo_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    make_preview(out_dir, rows, gt_root, args.cls_id, args.object_name)
    best = rows[0]
    (out_dir / "summary.json").write_text(json.dumps({"best": best, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "experiment_summary.md").write_text(
        "# Silhouette Albedo Baseline\n\n"
        "No-target constant-albedo diagnostic using fixed reconstructed geometry and UVs.\n\n"
        f"- object: `{args.object_name}`\n"
        f"- source run: `{args.source_run}`\n"
        f"- best: `{best['variant']}` official-style MAE `{best['official_style_mae']:.6f}`, "
        f"alpha IoU `{best['alpha_iou']:.6f}`\n\n"
        "Variants:\n\n"
        + "\n".join(
            f"- `{r['variant']}` RGB `{r['rgb']}`: official-style MAE `{r['official_style_mae']:.6f}`, "
            f"alpha IoU `{r['alpha_iou']:.6f}`"
            for r in rows
        )
        + "\n\nArtifacts:\n\n- `silhouette_albedo_metrics.csv`\n- `silhouette_albedo_preview.png`\n",
        encoding="utf-8",
    )
    print(json.dumps({"best": best, "rows": rows}, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
