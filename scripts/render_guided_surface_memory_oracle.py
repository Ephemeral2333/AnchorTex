#!/usr/bin/env python3
"""Render-guided surface-memory oracle for official 20-view metrics.

This is a diagnostic upper bound, not a deployable test-time method: it uses the
official GT rendered images as source pixels, then writes those pixels into the
same reconstructed geometry/xatlas via Screen-Splat.  The result tells us how
much official PSNR/SSIM/LPIPS/FID can improve if a future no-target surface
memory learns the right cross-view accept/write policy.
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
from pointdreamer.screen_splat_surface import screen_splat_fuse
from scripts.benchmark_surface_fusion import load_fixed_inputs
from utils.camera_utils import create_cameras, render_textured_mesh


def load_official_gt(gt_root: Path, cls_id: str, object_name: str, view_num: int, res: int, device: torch.device) -> torch.Tensor:
    images = []
    obj_root = gt_root / cls_id / object_name
    for view_idx in range(view_num):
        path = obj_root / f"albedo_{view_idx + 1:03d}.png"
        if not path.exists():
            path = obj_root / f"color_{view_idx + 1:03d}.png"
        image = Image.open(path).convert("RGB").resize((res, res), Image.Resampling.BICUBIC)
        images.append(torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1))
    return torch.stack(images).to(device)


def render_official_views(variant_dir: Path, view_num: int, res: int, device: torch.device, glctx) -> Path:
    cams, _, _, _ = create_cameras(num_views=view_num, distance=1.6, res=res, distribution="self_defined", device=device)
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


def image_mae(render_dir: Path, gt_root: Path, cls_id: str, object_name: str, view_num: int) -> dict:
    obj = []
    for view_idx in range(view_num):
        pred = Image.open(render_dir / f"albedo_{view_idx + 1:03d}.png").convert("RGBA")
        gt = Image.open(gt_root / cls_id / object_name / f"albedo_{view_idx + 1:03d}.png").convert("RGB").resize(
            pred.size, Image.Resampling.BICUBIC
        )
        p = np.asarray(pred).astype(np.float32) / 255.0
        g = np.asarray(gt).astype(np.float32) / 255.0
        alpha = p[..., 3] > 0.5
        err = np.abs(p[..., :3] - g).mean(axis=-1)
        obj.append(float(err[alpha].mean()))
    return {"render_gt_mae": float(np.mean(obj))}


def copy_to_official_eval(variant_dir: Path, official_eval_root: Path, cls_id: str, object_name: str) -> Path:
    dst = official_eval_root / "meshes" / cls_id / object_name / "models"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["model_normalized.obj", "model_normalized.mtl", "model_normalized.png"]:
        shutil.copy2(variant_dir / "models" / name, dst / name)
    return official_eval_root


def make_preview(out_dir: Path, rows: list[dict], gt_root: Path, cls_id: str, object_name: str, view_num: int) -> None:
    cols = ["gt"] + [r["variant"] for r in rows]
    cell = 180
    label_w = 74
    header_h = 30
    canvas = Image.new("RGB", (label_w + len(cols) * cell, header_h + view_num * (cell + 12)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for col, label in enumerate(cols):
        draw.text((label_w + col * cell + 6, 8), label[:24], fill=(0, 0, 0), font=font)
    for view_idx in range(view_num):
        y = header_h + view_idx * (cell + 12)
        draw.text((8, y + cell // 2), f"v{view_idx + 1:02d}", fill=(0, 0, 0), font=font)
        paths = [gt_root / cls_id / object_name / f"albedo_{view_idx + 1:03d}.png"]
        paths.extend(Path(r["dir"]) / "rendered_official" / f"albedo_{view_idx + 1:03d}.png" for r in rows)
        for col, path in enumerate(paths):
            image = Image.open(path).convert("RGBA")
            bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
            bg.alpha_composite(image)
            canvas.paste(bg.convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC), (label_w + col * cell, y))
    canvas.save(out_dir / "render_guided_oracle_preview.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Existing run containing config.yaml, geo/xatlas, input_pc, geometry.")
    parser.add_argument("--object-name", required=True)
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--gt-root", default="datasets/google_scanned_objects/rendered_imgs")
    parser.add_argument("--out", required=True)
    parser.add_argument("--official-eval-root", default="")
    parser.add_argument("--view-num", type=int, default=20)
    parser.add_argument("--res", type=int, default=1024)
    parser.add_argument("--splat-radius", type=int, default=1)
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
    _cfg, _coords, _colors, vertices, faces, f_normals, xatlas, _camera_info = fixed
    cams, base_dirs, _eyes, _ups = create_cameras(
        num_views=args.view_num,
        distance=1.6,
        res=args.res,
        distribution="self_defined",
        device=device,
    )
    gt_images = load_official_gt(gt_root, args.cls_id, args.object_name, args.view_num, args.res, device)

    specs = [
        {"variant": "gt20_screenSplat_avg", "view_weight_power": 0.0, "conflict_tau": 0.0},
        {"variant": "gt20_screenSplat_weighted", "view_weight_power": 1.5, "conflict_tau": 0.0},
        {"variant": "gt20_screenSplat_weighted_conflictTau004", "view_weight_power": 1.5, "conflict_tau": 0.04},
    ]
    rows = []
    for spec in specs:
        variant_dir = out_dir / spec["variant"]
        (variant_dir / "models").mkdir(parents=True, exist_ok=True)
        (variant_dir / "others").mkdir(parents=True, exist_ok=True)
        atlas, painted = screen_splat_fuse(
            gt_images,
            vertices,
            faces,
            f_normals,
            xatlas,
            cams,
            base_dirs,
            args.res,
            int(xatlas["mask"].shape[1]),
            glctx,
            splat_radius=args.splat_radius,
            view_weight_power=spec["view_weight_power"],
            conflict_tau=spec["conflict_tau"],
        )
        save_textured_mesh(
            vertices,
            xatlas["uvs"].to(device),
            faces,
            xatlas["mesh_tex_idx"].to(device),
            atlas,
            xatlas["mask"].to(device),
            str(variant_dir),
        )
        render_dir = render_official_views(variant_dir, args.view_num, args.res, device, glctx)
        row = {
            **spec,
            "dir": str(variant_dir),
            "render_dir": str(render_dir),
            "painted_ratio": float(painted.float().mean().item()),
            **image_mae(render_dir, gt_root, args.cls_id, args.object_name, args.view_num),
        }
        rows.append(row)
        print(row, flush=True)

        if args.official_eval_root:
            copy_to_official_eval(variant_dir, Path(args.official_eval_root) / spec["variant"], args.cls_id, args.object_name)

    with (out_dir / "render_guided_oracle_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    make_preview(out_dir, rows, gt_root, args.cls_id, args.object_name, args.view_num)
    best = min(rows, key=lambda r: r["render_gt_mae"])
    (out_dir / "experiment_summary.md").write_text(
        "# Render-Guided Surface Memory Oracle\n\n"
        "This is an upper-bound diagnostic: official GT 20-view renders are used as source pixels for Screen-Splat. "
        "It is not a test-time method. It measures whether the current reconstructed geometry/xatlas can carry "
        "official-view texture if a future surface-memory gate writes the right pixels.\n\n"
        f"- source run: `{args.source_run}`\n"
        f"- object: `{args.object_name}`\n"
        f"- best render MAE: `{best['variant']}` = `{best['render_gt_mae']:.6f}`\n\n"
        "Variants:\n\n"
        + "\n".join(
            f"- `{r['variant']}`: render MAE `{r['render_gt_mae']:.6f}`, painted `{r['painted_ratio']:.6f}`"
            for r in rows
        )
        + "\n\nArtifacts:\n\n- `render_guided_oracle_metrics.csv`\n- `render_guided_oracle_preview.png`\n",
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(json.dumps({"best": best, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"best": best, "rows": rows}, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
