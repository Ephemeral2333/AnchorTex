#!/usr/bin/env python3
"""Refine a screen-splat atlas by matching the generated source views."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import nvdiffrast.torch as dr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from demo import save_textured_mesh
from scripts.benchmark_surface_fusion import load_fixed_inputs, render_mesh_views
from scripts.multiview_screen_splat_fusion import metric_against_eval_views
from scripts.screen_splat_texture_bake import load_views
from utils.camera_utils import create_cameras


@dataclass(frozen=True)
class OptVariant:
    name: str
    steps: int
    lr: float
    max_delta: float
    photo_weight: float
    anchor_weight: float
    tv_weight: float
    grad_weight: float
    unknown_weight: float


VARIANTS = [
    OptVariant("viewMatch_delta006", 220, 0.035, 0.06, 1.0, 2.5, 0.001, 0.0, 1.0),
    OptVariant("viewMatch_delta012", 300, 0.030, 0.12, 1.0, 1.6, 0.001, 0.05, 1.0),
    OptVariant("viewMatch_unknown2_delta012", 320, 0.030, 0.12, 1.0, 1.6, 0.001, 0.05, 2.0),
    OptVariant("viewMatch_detail_delta018", 380, 0.025, 0.18, 1.0, 1.1, 0.0015, 0.12, 1.5),
]


def make_uv_maps(vertices, faces, uvs, face_uvs_idx, cams, res: int, glctx):
    device = vertices.device
    uvs_pad = F.pad(uvs.unsqueeze(0), (0, 0, 0, 1))
    face_uvs_idx = face_uvs_idx.long().clone()
    face_uvs_idx[face_uvs_idx == -1] = uvs_pad.shape[1] - 1

    pos = torch.zeros((len(cams), vertices.shape[0], 4), device=device)
    for i, cam in enumerate(cams):
        pos[i] = F.pad(cam.transform(vertices.unsqueeze(0)), (0, 1), value=1.0).contiguous()
    rast = dr.rasterize(glctx, pos, faces.int(), resolution=[res, res], grad_db=False)[0]
    hard_mask = (rast[..., -1:] != 0).float()
    uv_map = dr.interpolate(uvs_pad, rast, face_uvs_idx.int())[0]
    return uv_map, torch.flip(hard_mask.permute(0, 3, 1, 2), dims=[2])


def render_atlas(atlas_bchw: torch.Tensor, uv_map: torch.Tensor) -> torch.Tensor:
    rendered = []
    for i in range(uv_map.shape[0]):
        grid = (uv_map[i].unsqueeze(0) % 1.0) * 2.0 - 1.0
        grid[..., 1] = -grid[..., 1]
        image = F.grid_sample(
            atlas_bchw,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )[0]
        rendered.append(torch.flip(image, dims=[1]))
    return torch.stack(rendered)


def load_internal_atlas(model_dir: Path, device: torch.device) -> torch.Tensor:
    saved = np.asarray(Image.open(model_dir / "models/model_normalized.png").convert("RGB")).astype(np.float32) / 255.0
    internal = np.flipud(saved).copy()
    return torch.from_numpy(internal).to(device).permute(2, 0, 1).unsqueeze(0)


def sobel_gray(images: torch.Tensor) -> torch.Tensor:
    gray = images.mean(dim=1, keepdim=True)
    kx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=images.device).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=images.device).view(1, 1, 3, 3) / 4.0
    return torch.cat([F.conv2d(gray, kx, padding=1), F.conv2d(gray, ky, padding=1)], dim=1)


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def load_unknown_masks(view_dir: Path, view_num: int, res: int, device: torch.device) -> torch.Tensor:
    masks = []
    for i in range(view_num):
        image = Image.open(view_dir / f"{i}_mask.png").convert("L").resize((res, res), Image.Resampling.NEAREST)
        masks.append(torch.from_numpy((np.asarray(image).astype(np.float32) / 255.0)[None]))
    return torch.stack(masks).to(device)


def copy_obj_files(init_dir: Path, variant_dir: Path) -> None:
    models = variant_dir / "models"
    models.mkdir(parents=True, exist_ok=True)
    (variant_dir / "others").mkdir(parents=True, exist_ok=True)
    for name in ["model_normalized.obj", "model_normalized.mtl"]:
        shutil.copy2(init_dir / "models" / name, models / name)


def make_comparison(out_dir: Path, rows: list[dict], eval_views: Path, cfg) -> None:
    font = ImageFont.load_default()
    cell = 190
    label_w = 78
    header_h = 30
    cols = ["SCN45 view", "target"] + [r["variant"] for r in rows]
    canvas = Image.new("RGB", (label_w + len(cols) * cell, header_h + cfg.view_num * (cell + 14)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(cols):
        draw.text((label_w + j * cell + 5, 8), label[:26], fill=(0, 0, 0), font=font)
    for i in range(cfg.view_num):
        y = header_h + i * (cell + 14)
        draw.text((8, y + cell // 2), f"view {i:02d}", fill=(0, 0, 0), font=font)
        paths = [eval_views / f"{i}_inpainted.png", eval_views / f"{i}_target.png"]
        paths += [Path(r["dir"]) / "rendered_albedo" / f"albedo_{i + 1:03d}.png" for r in rows]
        for j, path in enumerate(paths):
            image = Image.open(path).convert("RGBA")
            bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
            bg.alpha_composite(image)
            canvas.paste(bg.convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC), (label_w + j * cell, y))
    canvas.save(out_dir / "screen_splat_atlas_opt_comparison.png")


def optimize_one(variant: OptVariant, args, fixed, base_atlas, uv_map, render_mask, targets, unknown_masks, device, glctx):
    cfg, _coords, _colors, vertices, faces, _f_normals, xatlas, _camera_info = fixed
    out_dir = Path(args.out)
    init_dir = Path(args.init_mesh_dir)
    variant_dir = out_dir / variant.name
    copy_obj_files(init_dir, variant_dir)

    delta = torch.zeros_like(base_atlas, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=variant.lr)
    target_grad = sobel_gray(targets).detach()
    weight = render_mask * (1.0 + (variant.unknown_weight - 1.0) * unknown_masks)

    logs = []
    for step in range(variant.steps):
        opt.zero_grad(set_to_none=True)
        atlas = (base_atlas + torch.tanh(delta) * variant.max_delta).clamp(0.0, 1.0)
        rendered = render_atlas(atlas, uv_map)
        photo = masked_mean((rendered - targets).abs().mean(dim=1, keepdim=True), weight)
        anchor = (atlas - base_atlas).abs().mean()
        tv = (atlas[:, :, 1:] - atlas[:, :, :-1]).abs().mean() + (atlas[:, :, :, 1:] - atlas[:, :, :, :-1]).abs().mean()
        grad = masked_mean((sobel_gray(rendered) - target_grad).abs().mean(dim=1, keepdim=True), weight)
        loss = variant.photo_weight * photo + variant.anchor_weight * anchor + variant.tv_weight * tv + variant.grad_weight * grad
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == variant.steps - 1:
            logs.append({"step": step, "loss": float(loss.item()), "photo": float(photo.item()), "anchor": float(anchor.item()), "grad": float(grad.item())})
            print(variant.name, logs[-1], flush=True)

    atlas_hw3 = (base_atlas + torch.tanh(delta) * variant.max_delta).clamp(0.0, 1.0)[0].permute(1, 2, 0)
    save_textured_mesh(
        vertices,
        xatlas["uvs"].to(device),
        faces,
        xatlas["mesh_tex_idx"].to(device),
        atlas_hw3,
        xatlas["mask"].to(device),
        str(variant_dir),
    )
    render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
    row = metric_against_eval_views(variant_dir, Path(args.eval_views), cfg, device, glctx)
    row.update({"steps": variant.steps, "max_delta": variant.max_delta, "anchor_weight": variant.anchor_weight, "grad_weight": variant.grad_weight, "unknown_weight": variant.unknown_weight})
    (variant_dir / "opt_log.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    print(row, flush=True)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Optimize a screen-splat atlas against generated views.")
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--init-mesh-dir", required=True)
    parser.add_argument("--eval-views", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for nvdiffrast.")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    glctx = dr.RasterizeCudaContext(device=device)

    fixed = load_fixed_inputs(Path(args.source_run), device)
    cfg, _coords, _colors, vertices, faces, _f_normals, xatlas, _camera_info = fixed
    cams, _base_dirs, _eyes, _ups = create_cameras(cfg.view_num, 1.6, cfg.cam_res, cfg.camera_distribution, device)
    uv_map, render_mask = make_uv_maps(vertices, faces, xatlas["uvs"].to(device), xatlas["mesh_tex_idx"].to(device), cams, cfg.res, glctx)
    targets = load_views(Path(args.eval_views), "inpainted", cfg.view_num, cfg.res, device)
    unknown_masks = load_unknown_masks(Path(args.eval_views), cfg.view_num, cfg.res, device)
    base_atlas = load_internal_atlas(Path(args.init_mesh_dir), device)

    rows = [metric_against_eval_views(Path(args.init_mesh_dir), Path(args.eval_views), cfg, device, glctx)]
    rows[-1]["variant"] = "init_" + rows[-1]["variant"]
    for variant in VARIANTS:
        rows.append(optimize_one(variant, args, fixed, base_atlas, uv_map, render_mask, targets, unknown_masks, device, glctx))

    with (out_dir / "screen_splat_atlas_opt_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = sorted(set().union(*[r.keys() for r in rows]))
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    make_comparison(out_dir, rows, Path(args.eval_views), cfg)
    best = min(rows, key=lambda r: r["render_target_mae_unknownmask"])
    (out_dir / "experiment_summary.md").write_text(
        "# Screen-Splat Atlas Optimization\n\n"
        f"- init mesh: `{args.init_mesh_dir}`\n"
        f"- best unknown: `{best['variant']}` = `{best['render_target_mae_unknownmask']:.6f}`\n\n"
        "Metrics:\n\n"
        + "\n".join(
            f"- `{r['variant']}`: obj `{r['render_target_mae_obj']:.6f}`, unknown `{r['render_target_mae_unknownmask']:.6f}`"
            for r in rows
        )
        + "\n\nArtifacts:\n\n- `screen_splat_atlas_opt_comparison.png`\n- `screen_splat_atlas_opt_metrics.csv`\n",
        encoding="utf-8",
    )
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
