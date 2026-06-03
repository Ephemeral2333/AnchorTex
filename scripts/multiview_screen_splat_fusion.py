#!/usr/bin/env python3
"""Multi-view screen-splat texture fusion.

This turns the successful single-view diagnostic from experiment 74/75/76 into
a real mesh texture: all visible screen pixels from all source views are splatted
back into the xatlas texture with a fixed, verified orientation.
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
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from demo import save_textured_mesh
from scripts.benchmark_surface_fusion import load_fixed_inputs, render_mesh_views, run_variant
from pointdreamer.screen_splat_surface import (
    make_source_confidence,
    make_uv_raster_with_faces,
    nearest_fill,
    screen_splat_fuse,
)
from scripts.screen_splat_texture_bake import load_views
from utils.camera_utils import create_cameras


def splat_multiview(
    images,
    uv_map,
    hard_mask,
    face_idx,
    f_normals,
    base_dirs,
    xatlas,
    tex_res,
    splat_radius,
    weighted,
):
    device = images.device
    accum = torch.zeros((tex_res, tex_res, 3), device=device)
    counts = torch.zeros((tex_res, tex_res, 1), device=device)
    offsets = [(0, 0)]
    for d in range(1, splat_radius + 1):
        offsets.extend([(d, 0), (-d, 0), (0, d), (0, -d), (d, d), (d, -d), (-d, d), (-d, -d)])

    base_dirs = F.normalize(base_dirs.float().to(device), dim=1)
    normals = F.normalize(f_normals.float().to(device), dim=1)
    for view_idx in range(images.shape[0]):
        source = torch.flip(images[view_idx], [1]).permute(1, 2, 0)
        mask = hard_mask[view_idx]
        uv = uv_map[view_idx][mask] % 1.0
        colors = source[mask]
        x = (uv[:, 0] * (tex_res - 1)).round().long().clamp(0, tex_res - 1)
        y = ((1.0 - uv[:, 1]) * (tex_res - 1)).round().long().clamp(0, tex_res - 1)
        if weighted:
            fi = face_idx[view_idx][mask].clamp_min(0)
            w = (normals[fi] @ base_dirs[view_idx]).clamp_min(0.02).pow(1.5).unsqueeze(1)
        else:
            w = torch.ones((colors.shape[0], 1), device=device)
        for dy, dx in offsets:
            yy = (y + dy).clamp(0, tex_res - 1)
            xx = (x + dx).clamp(0, tex_res - 1)
            accum.index_put_((yy, xx), colors * w, accumulate=True)
            counts.index_put_((yy, xx), w, accumulate=True)
    painted = counts[..., 0] > 0
    atlas = accum / counts.clamp_min(1e-6)
    valid = xatlas["mask"][0, :, :, 0].bool().to(device)
    atlas = nearest_fill(atlas, painted, valid)
    return atlas, painted


def splat_select_best_view(
    images,
    uv_map,
    hard_mask,
    face_idx,
    f_normals,
    base_dirs,
    xatlas,
    tex_res,
    splat_radius,
    view_weight_power,
    source_confidence=None,
    confidence_power=1.0,
):
    """Winner-take-all screen splat.

    Averaging several slightly misaligned views destroys periodic texture. This
    variant keeps the single strongest source contribution per atlas pixel.
    """
    device = images.device
    offsets = [(0, 0)]
    for d in range(1, splat_radius + 1):
        offsets.extend([(d, 0), (-d, 0), (0, d), (0, -d), (d, d), (d, -d), (-d, d), (-d, -d)])

    base_dirs = F.normalize(base_dirs.float().to(device), dim=1)
    normals = F.normalize(f_normals.float().to(device), dim=1)
    all_lin = []
    all_scores = []
    all_colors = []
    for view_idx in range(images.shape[0]):
        source = torch.flip(images[view_idx], [1]).permute(1, 2, 0)
        mask = hard_mask[view_idx]
        uv = uv_map[view_idx][mask] % 1.0
        colors = source[mask]
        x = (uv[:, 0] * (tex_res - 1)).round().long().clamp(0, tex_res - 1)
        y = ((1.0 - uv[:, 1]) * (tex_res - 1)).round().long().clamp(0, tex_res - 1)
        fi = face_idx[view_idx][mask].clamp_min(0)
        score = (normals[fi] @ base_dirs[view_idx]).clamp_min(0.02).pow(view_weight_power)
        if source_confidence is not None:
            conf = source_confidence[view_idx]
            if conf.dim() == 3:
                conf = conf[:1]
            conf_hwc = torch.flip(conf, [1]).permute(1, 2, 0)
            score = score * conf_hwc[mask][:, 0].clamp_min(1e-4).pow(float(confidence_power))
        for dy, dx in offsets:
            yy = (y + dy).clamp(0, tex_res - 1)
            xx = (x + dx).clamp(0, tex_res - 1)
            all_lin.append(yy * tex_res + xx)
            all_scores.append(score)
            all_colors.append(colors)

    lin = torch.cat(all_lin)
    scores = torch.cat(all_scores)
    colors = torch.cat(all_colors)
    best_scores = torch.full((tex_res * tex_res,), -1.0, device=device)
    best_scores.scatter_reduce_(0, lin, scores, reduce="amax", include_self=True)
    keep = scores >= best_scores[lin] - 1e-8
    accum = torch.zeros((tex_res * tex_res, 3), device=device)
    counts = torch.zeros((tex_res * tex_res, 1), device=device)
    accum.index_put_((lin[keep],), colors[keep], accumulate=True)
    counts.index_put_((lin[keep],), torch.ones((int(keep.sum().item()), 1), device=device), accumulate=True)
    atlas = (accum / counts.clamp_min(1.0)).view(tex_res, tex_res, 3)
    painted = counts[:, 0].view(tex_res, tex_res) > 0
    valid = xatlas["mask"][0, :, :, 0].bool().to(device)
    atlas = nearest_fill(atlas, painted, valid)
    return atlas, painted


def metric_against_eval_views(variant_dir: Path, eval_views: Path, cfg, device, glctx) -> dict:
    render_dir = variant_dir / "rendered_albedo"
    if not render_dir.exists():
        render_mesh_views(variant_dir / "models", render_dir, cfg.view_num, cfg.camera_distribution, device, glctx)
    obj = []
    unk = []
    for i in range(cfg.view_num):
        rendered = Image.open(render_dir / f"albedo_{i + 1:03d}.png").convert("RGBA")
        target = Image.open(eval_views / f"{i}_target.png").convert("RGB").resize(rendered.size, Image.Resampling.BICUBIC)
        mask = Image.open(eval_views / f"{i}_mask.png").convert("L").resize(rendered.size, Image.Resampling.NEAREST)
        r = np.asarray(rendered).astype(np.float32) / 255.0
        t = np.asarray(target).astype(np.float32) / 255.0
        alpha = r[..., 3] > 0.5
        unknown = np.asarray(mask) > 127
        err = np.abs(r[..., :3] - t).mean(axis=-1)
        obj.append(float(err[alpha].mean()))
        unk.append(float(err[alpha & unknown].mean()))
    return {
        "variant": variant_dir.name,
        "render_target_mae_obj": float(np.mean(obj)),
        "render_target_mae_unknownmask": float(np.mean(unk)),
        "dir": str(variant_dir),
    }


def load_unknown_masks(view_dir: Path, view_num: int, res: int, device: torch.device) -> torch.Tensor:
    masks = []
    for i in range(view_num):
        mask = Image.open(view_dir / f"{i}_mask.png").convert("L").resize((res, res), Image.Resampling.NEAREST)
        masks.append(torch.from_numpy((np.asarray(mask).astype(np.float32) / 255.0)[None]))
    return torch.stack(masks).to(device)


def load_confidence_maps(path: Path, view_num: int, res: int, device: torch.device) -> torch.Tensor:
    """Load learned confidence maps as [V, 1, H, W] in [0, 1]."""
    if path.suffix == ".pt":
        conf = torch.load(path, map_location=device).float()
        if conf.dim() == 3:
            conf = conf[:, None]
        if conf.shape[-2:] != (res, res):
            conf = F.interpolate(conf, size=(res, res), mode="bilinear", align_corners=False)
        return conf[:view_num].clamp(1e-4, 1.0)
    maps = []
    for i in range(view_num):
        image = Image.open(path / f"{i}_confidence.png").convert("L").resize((res, res), Image.Resampling.BICUBIC)
        maps.append(torch.from_numpy((np.asarray(image).astype(np.float32) / 255.0)[None]))
    return torch.stack(maps).to(device).clamp(1e-4, 1.0)


def export_viewer_compatible_variant(variant_dir: Path, cfg, device, glctx) -> Path:
    """Flip only the atlas image so standard OBJ viewers match project renders."""
    dst = variant_dir.with_name(f"{variant_dir.name}_viewerCompat")
    models = dst / "models"
    models.mkdir(parents=True, exist_ok=True)
    for name in ["model_normalized.obj", "model_normalized.mtl"]:
        shutil.copy2(variant_dir / "models" / name, models / name)
    atlas = Image.open(variant_dir / "models" / "model_normalized.png").convert("RGB")
    Image.fromarray(np.flipud(np.asarray(atlas)).copy()).save(models / "model_normalized.png")

    from utils.camera_utils import render_textured_mesh

    cams, _, _, _ = create_cameras(
        num_views=cfg.view_num,
        distance=1.6,
        res=512,
        distribution=cfg.camera_distribution,
        device=device,
    )
    render_textured_mesh(
        str(models / "model_normalized.obj"),
        cams,
        device,
        str(dst / "rendered_albedo_noTextureFlip"),
        glctx,
        save=True,
        normalize_mesh=True,
        light_dirs=None,
        texture_flip_v=False,
    )
    return dst


def render_no_texture_flip(variant_dir: Path, cfg, device, glctx) -> None:
    from utils.camera_utils import render_textured_mesh

    cams, _, _, _ = create_cameras(
        num_views=cfg.view_num,
        distance=1.6,
        res=512,
        distribution=cfg.camera_distribution,
        device=device,
    )
    render_textured_mesh(
        str(variant_dir / "models" / "model_normalized.obj"),
        cams,
        device,
        str(variant_dir / "rendered_albedo_noTextureFlip"),
        glctx,
        save=True,
        normalize_mesh=True,
        light_dirs=None,
        texture_flip_v=False,
    )


def make_comparison(out_dir: Path, rows: list[dict], eval_views: Path, cfg) -> None:
    font = ImageFont.load_default()
    cell = 220
    label_w = 82
    header_h = 30
    row_h = cell + 16
    cols = ["SCN45 view", "target"] + [r["variant"] for r in rows]
    canvas = Image.new("RGB", (label_w + len(cols) * cell, header_h + cfg.view_num * row_h), "white")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(cols):
        draw.text((label_w + j * cell + 6, 9), label[:28], fill=(0, 0, 0), font=font)
    for i in range(cfg.view_num):
        y = header_h + i * row_h
        draw.text((8, y + cell // 2), f"view {i:02d}", fill=(0, 0, 0), font=font)
        paths = [eval_views / f"{i}_inpainted.png", eval_views / f"{i}_target.png"]
        paths += [Path(r["dir"]) / "rendered_albedo" / f"albedo_{i + 1:03d}.png" for r in rows]
        for j, path in enumerate(paths):
            image = Image.open(path).convert("RGBA")
            bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
            bg.alpha_composite(image)
            canvas.paste(bg.convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC), (label_w + j * cell, y))
    canvas.save(out_dir / "multiview_screen_splat_comparison.png")


def make_viewer_compat_check(out_dir: Path, variant_dir: Path, viewer_dir: Path) -> None:
    paths = [
        ("project render\nflip_v=True", variant_dir / "rendered_albedo" / "albedo_008.png"),
        ("raw OBJ\nflip_v=False", variant_dir / "rendered_albedo_noTextureFlip" / "albedo_008.png"),
        ("viewer-compatible OBJ\nflip_v=False", viewer_dir / "rendered_albedo_noTextureFlip" / "albedo_008.png"),
    ]
    if not all(path.exists() for _, path in paths):
        return
    images = [Image.open(path).convert("RGB") for _, path in paths]
    w, h = images[0].size
    pad = 12
    label_h = 54
    canvas = Image.new("RGB", (w * len(paths) + pad * (len(paths) + 1), h + label_h + pad * 2), "white")
    draw = ImageDraw.Draw(canvas)
    for i, ((label, _), image) in enumerate(zip(paths, images)):
        x = pad + i * (w + pad)
        canvas.paste(image, (x, label_h + pad))
        y = 8
        for line in label.split("\n"):
            draw.text((x + 8, y), line, fill=(20, 20, 20))
            y += 20
    canvas.save(out_dir / "viewer_compat_vflip_check.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-view screen splat fusion.")
    parser.add_argument(
        "--source-run",
        default="output/10_大狠劲视觉补图/53_纹理重建_SurfaceControlNet45_faceBestBilinearK5_TagDishtowelBasket/"
        "Tag_Dishtowel_Basket_Weave_Red_18_x_26_surface_controlnet45_texture_recon_facebest_bilinear_k5",
    )
    parser.add_argument("--eval-views", default="output/10_大狠劲视觉补图/47_SurfaceControlNet45_directX0_TagDishtowelBasket_t80/views")
    parser.add_argument("--out", default="output/10_大狠劲视觉补图/77_MultiViewScreenSplatFusion_TagDishtowelBasket")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--splat-radius", type=int, default=1)
    parser.add_argument("--run-legacy-baseline", action="store_true",
                        help="Run the old atlas-unproject faceBest baseline with the same source views.")
    parser.add_argument("--run-pointdreamer-original", action="store_true",
                        help="Run a PointDreamer-style original atlas-unproject baseline: pixelBest, nearest, k21, neighbor.")
    parser.add_argument("--baseline-dirs", nargs="*", default=None,
                        help="Existing baseline variant dirs to include in metrics/comparison.")
    parser.add_argument("--export-viewer-compatible", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-advanced-splat", action="store_true",
                        help="Run edge/conflict-aware screen-splat variants for the inpainted views.")
    parser.add_argument("--run-quality-splat", action="store_true",
                        help="Run source-confidence-aware screen-splat variants for the inpainted views.")
    parser.add_argument("--run-select-splat", action="store_true",
                        help="Run winner-take-all best-view screen-splat variants for the inpainted views.")
    parser.add_argument("--learned-confidence", default=None,
                        help="Path to confidence.pt or a directory with {i}_confidence.png maps.")
    parser.add_argument("--learned-confidence-powers", nargs="+", type=float, default=[1.0, 1.5, 2.0])
    parser.add_argument("--learned-confidence-floors", nargs="+", type=float, default=[0.0],
                        help="Optional floors applied as floor + (1-floor)*confidence before power sweep.")
    parser.add_argument("--learned-confidence-final-weight-powers", nargs="+", type=float, default=[1.0, 1.5],
                        help="Final atlas write weight powers to sweep for learned-confidence variants.")
    parser.add_argument("--learned-confidence-conflict-taus", nargs="+", type=float, default=[0.04],
                        help="Conflict tau values to sweep for learned-confidence variants.")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for nvdiffrast.")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    glctx = dr.RasterizeCudaContext(device=device)
    fixed = load_fixed_inputs(Path(args.source_run), device)
    cfg, _coords, _colors, vertices, faces, f_normals, xatlas, _camera_info = fixed
    cams, base_dirs, _eyes, _ups = create_cameras(cfg.view_num, 1.6, cfg.cam_res, cfg.camera_distribution, device)
    uv_map, hard_mask, face_idx = make_uv_raster_with_faces(vertices, faces, xatlas, cams, cfg.res, glctx)

    rows = []
    baseline_dirs = [Path(p) for p in args.baseline_dirs] if args.baseline_dirs is not None else [
        Path("output/10_大狠劲视觉补图/61_AdaptiveCamera_SCN45_TagDishtowelBasket/adaptive8+4_poorOnlyGate"),
        Path("output/10_大狠劲视觉补图/71_DetailPreservingSurfaceOpt_TagDishtowelBasket/wideDetailGate_d31_delta045"),
    ]
    for baseline in baseline_dirs:
        if baseline.exists():
            rows.append(metric_against_eval_views(baseline, Path(args.eval_views), cfg, device, glctx))

    if args.run_pointdreamer_original:
        pointdreamer_dir = run_variant(
            "pointDreamerOriginal_pixelBest_nearest_k21_neighbor",
            {
                "surface_fusion_mode": "pixel_best",
                "surface_sample_mode": "nearest",
                "edge_dilate_kernels": [21],
                "complete_unseen_by": "neighbor",
            },
            out_dir,
            Path(args.eval_views),
            fixed,
            device,
            glctx,
        )
        rows.append(metric_against_eval_views(pointdreamer_dir, Path(args.eval_views), cfg, device, glctx))

    if args.run_legacy_baseline:
        legacy_dir = run_variant(
            "legacyFaceBest_bilinear_k5_neighbor",
            {
                "surface_fusion_mode": "face_best",
                "surface_sample_mode": "bilinear",
                "edge_dilate_kernels": [5],
                "complete_unseen_by": "neighbor",
            },
            out_dir,
            Path(args.eval_views),
            fixed,
            device,
            glctx,
        )
        rows.append(metric_against_eval_views(legacy_dir, Path(args.eval_views), cfg, device, glctx))

    for suffix in ["target", "inpainted"]:
        images = load_views(Path(args.eval_views), suffix, cfg.view_num, cfg.res, device)
        for weighted in [False, True]:
            name = f"screenSplat_{suffix}_{'weighted' if weighted else 'avg'}"
            variant_dir = out_dir / name
            (variant_dir / "models").mkdir(parents=True, exist_ok=True)
            (variant_dir / "others").mkdir(parents=True, exist_ok=True)
            atlas, painted = splat_multiview(
                images,
                uv_map,
                hard_mask,
                face_idx,
                f_normals,
                base_dirs,
                xatlas,
                cfg.xatlas_texture_res,
                args.splat_radius,
                weighted,
            )
            save_textured_mesh(vertices, xatlas["uvs"].to(device), faces, xatlas["mesh_tex_idx"].to(device), atlas, xatlas["mask"].to(device), str(variant_dir))
            render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
            row = metric_against_eval_views(variant_dir, Path(args.eval_views), cfg, device, glctx)
            row["painted_ratio"] = float(painted.float().mean().item())
            rows.append(row)
            print(row, flush=True)

        if suffix == "inpainted" and args.run_advanced_splat:
            advanced_specs = [
                {"name": "edge1", "edge": 1.0, "tau": 0.0, "view_power": 1.5, "final_power": 1.0},
                {"name": "conflictTau002", "edge": 0.0, "tau": 0.02, "view_power": 1.5, "final_power": 1.0},
                {"name": "conflictTau003", "edge": 0.0, "tau": 0.03, "view_power": 1.5, "final_power": 1.0},
                {"name": "conflictTau004", "edge": 0.0, "tau": 0.04, "view_power": 1.5, "final_power": 1.0},
                {"name": "conflictTau008", "edge": 0.0, "tau": 0.08, "view_power": 1.5, "final_power": 1.0},
                {"name": "edge1_conflictTau004", "edge": 1.0, "tau": 0.04, "view_power": 1.5, "final_power": 1.0},
                {"name": "edge2_conflictTau006", "edge": 2.0, "tau": 0.06, "view_power": 1.5, "final_power": 1.0},
                {"name": "viewPow25_conflictTau004", "edge": 0.0, "tau": 0.04, "view_power": 2.5, "final_power": 1.0},
                {"name": "viewPow35_conflictTau004", "edge": 0.0, "tau": 0.04, "view_power": 3.5, "final_power": 1.0},
                {"name": "viewPow25_edge1_conflictTau004", "edge": 1.0, "tau": 0.04, "view_power": 2.5, "final_power": 1.0},
                {"name": "selective15_conflictTau004", "edge": 0.0, "tau": 0.04, "view_power": 1.5, "final_power": 1.5},
                {"name": "viewPow25_selective15_conflictTau004", "edge": 0.0, "tau": 0.04, "view_power": 2.5, "final_power": 1.5},
            ]
            for spec in advanced_specs:
                spec_name = spec["name"]
                name = f"screenSplat_{suffix}_weighted_{spec_name}"
                variant_dir = out_dir / name
                (variant_dir / "models").mkdir(parents=True, exist_ok=True)
                (variant_dir / "others").mkdir(parents=True, exist_ok=True)
                atlas, painted = screen_splat_fuse(
                    images,
                    vertices,
                    faces,
                    f_normals,
                    xatlas,
                    cams,
                    base_dirs,
                    cfg.res,
                    cfg.xatlas_texture_res,
                    glctx,
                    splat_radius=args.splat_radius,
                    view_weight_power=spec["view_power"],
                    edge_weight_strength=spec["edge"],
                    conflict_tau=spec["tau"],
                    final_weight_power=spec["final_power"],
                    uv_map=uv_map,
                    hard_mask=hard_mask,
                    face_idx=face_idx,
                )
                save_textured_mesh(vertices, xatlas["uvs"].to(device), faces, xatlas["mesh_tex_idx"].to(device), atlas, xatlas["mask"].to(device), str(variant_dir))
                render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
                row = metric_against_eval_views(variant_dir, Path(args.eval_views), cfg, device, glctx)
                row["painted_ratio"] = float(painted.float().mean().item())
                row["edge_weight_strength"] = spec["edge"]
                row["conflict_tau"] = spec["tau"]
                row["view_weight_power"] = spec["view_power"]
                row["final_weight_power"] = spec["final_power"]
                rows.append(row)
                print(row, flush=True)

        if suffix == "inpainted" and args.run_quality_splat:
            c_prior = load_views(Path(args.eval_views), "c_prior", cfg.view_num, cfg.res, device)
            unknown_mask = load_unknown_masks(Path(args.eval_views), cfg.view_num, cfg.res, device)
            source_specs = [
                ("cPriorSource_conflictTau004", c_prior, 0.04, 0.0),
                ("hybridKnownCprior_conflictTau004", images * unknown_mask + c_prior * (1.0 - unknown_mask), 0.04, 0.0),
                ("hybridKnownCprior_edge1_conflictTau004", images * unknown_mask + c_prior * (1.0 - unknown_mask), 0.04, 1.0),
            ]
            for spec_name, source_images, conflict_tau, edge_strength in source_specs:
                name = f"screenSplat_{suffix}_weighted_{spec_name}"
                variant_dir = out_dir / name
                (variant_dir / "models").mkdir(parents=True, exist_ok=True)
                (variant_dir / "others").mkdir(parents=True, exist_ok=True)
                atlas, painted = screen_splat_fuse(
                    source_images,
                    vertices,
                    faces,
                    f_normals,
                    xatlas,
                    cams,
                    base_dirs,
                    cfg.res,
                    cfg.xatlas_texture_res,
                    glctx,
                    splat_radius=args.splat_radius,
                    edge_weight_strength=edge_strength,
                    conflict_tau=conflict_tau,
                    uv_map=uv_map,
                    hard_mask=hard_mask,
                    face_idx=face_idx,
                )
                save_textured_mesh(vertices, xatlas["uvs"].to(device), faces, xatlas["mesh_tex_idx"].to(device), atlas, xatlas["mask"].to(device), str(variant_dir))
                render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
                row = metric_against_eval_views(variant_dir, Path(args.eval_views), cfg, device, glctx)
                row["painted_ratio"] = float(painted.float().mean().item())
                row["source_kind"] = spec_name
                row["conflict_tau"] = conflict_tau
                row["edge_weight_strength"] = edge_strength
                rows.append(row)
                print(row, flush=True)

        if suffix == "inpainted" and args.learned_confidence:
            raw_learned_confidence = load_confidence_maps(Path(args.learned_confidence), cfg.view_num, cfg.res, device)
            learned_specs = []
            for tau in args.learned_confidence_conflict_taus:
                tau_tag = str(tau).replace(".", "").rstrip("0") or "0"
                for floor in args.learned_confidence_floors:
                    floor_tag = str(floor).replace(".", "p")
                    for power in args.learned_confidence_powers:
                        power_tag = str(power).replace(".", "p")
                        prefix = f"learnedConf_p{power_tag}"
                        if floor > 0.0:
                            prefix = f"{prefix}_floor{floor_tag}"
                        for final_weight_power in args.learned_confidence_final_weight_powers:
                            final_tag = ""
                            if final_weight_power != 1.0:
                                final_tag = f"_selective{str(final_weight_power).replace('.', '')}"
                            learned_specs.append(
                                {
                                    "name": f"{prefix}{final_tag}_conflictTau{tau_tag}",
                                    "confidence_floor": floor,
                                    "confidence_power": power,
                                    "final_weight_power": final_weight_power,
                                    "conflict_tau": tau,
                                    "edge_weight_strength": 0.0,
                                }
                            )
            for spec in learned_specs:
                name = f"screenSplat_{suffix}_weighted_{spec['name']}"
                variant_dir = out_dir / name
                (variant_dir / "models").mkdir(parents=True, exist_ok=True)
                (variant_dir / "others").mkdir(parents=True, exist_ok=True)
                floor = float(spec["confidence_floor"])
                learned_confidence = raw_learned_confidence
                if floor > 0.0:
                    learned_confidence = (floor + (1.0 - floor) * learned_confidence).clamp(1e-4, 1.0)
                atlas, painted = screen_splat_fuse(
                    images,
                    vertices,
                    faces,
                    f_normals,
                    xatlas,
                    cams,
                    base_dirs,
                    cfg.res,
                    cfg.xatlas_texture_res,
                    glctx,
                    splat_radius=args.splat_radius,
                    edge_weight_strength=spec["edge_weight_strength"],
                    conflict_tau=spec["conflict_tau"],
                    source_confidence=learned_confidence,
                    confidence_power=spec["confidence_power"],
                    final_weight_power=spec["final_weight_power"],
                    uv_map=uv_map,
                    hard_mask=hard_mask,
                    face_idx=face_idx,
                )
                save_textured_mesh(vertices, xatlas["uvs"].to(device), faces, xatlas["mesh_tex_idx"].to(device), atlas, xatlas["mask"].to(device), str(variant_dir))
                render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
                row = metric_against_eval_views(variant_dir, Path(args.eval_views), cfg, device, glctx)
                row["painted_ratio"] = float(painted.float().mean().item())
                row["learned_confidence"] = str(args.learned_confidence)
                for key, value in spec.items():
                    if key != "name":
                        row[key] = value
                rows.append(row)
                print(row, flush=True)

        if suffix == "inpainted" and args.run_select_splat:
            c_prior = load_views(Path(args.eval_views), "c_prior", cfg.view_num, cfg.res, device)
            unknown_mask = load_unknown_masks(Path(args.eval_views), cfg.view_num, cfg.res, device)
            select_specs = [
                {
                    "name": "selectBest_viewPow15",
                    "source": images,
                    "view_power": 1.5,
                    "confidence": None,
                    "confidence_power": 1.0,
                },
                {
                    "name": "selectBest_viewPow30",
                    "source": images,
                    "view_power": 3.0,
                    "confidence": None,
                    "confidence_power": 1.0,
                },
                {
                    "name": "selectBest_hybridKnownCprior_viewPow25",
                    "source": images * unknown_mask + c_prior * (1.0 - unknown_mask),
                    "view_power": 2.5,
                    "confidence": None,
                    "confidence_power": 1.0,
                },
                {
                    "name": "selectBest_qualitySharp_viewPow25",
                    "source": images,
                    "view_power": 2.5,
                    "confidence": make_source_confidence(
                        images,
                        c_prior=c_prior,
                        unknown_mask=unknown_mask,
                        sharpness_strength=1.0,
                        known_preserve_tau=0.08,
                    ),
                    "confidence_power": 1.25,
                },
            ]
            for spec in select_specs:
                name = f"screenSplat_{suffix}_weighted_{spec['name']}"
                variant_dir = out_dir / name
                (variant_dir / "models").mkdir(parents=True, exist_ok=True)
                (variant_dir / "others").mkdir(parents=True, exist_ok=True)
                atlas, painted = splat_select_best_view(
                    spec["source"],
                    uv_map,
                    hard_mask,
                    face_idx,
                    f_normals,
                    base_dirs,
                    xatlas,
                    cfg.xatlas_texture_res,
                    args.splat_radius,
                    spec["view_power"],
                    source_confidence=spec["confidence"],
                    confidence_power=spec["confidence_power"],
                )
                save_textured_mesh(vertices, xatlas["uvs"].to(device), faces, xatlas["mesh_tex_idx"].to(device), atlas, xatlas["mask"].to(device), str(variant_dir))
                render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
                row = metric_against_eval_views(variant_dir, Path(args.eval_views), cfg, device, glctx)
                row["painted_ratio"] = float(painted.float().mean().item())
                row["select_best_view"] = True
                row["view_weight_power"] = spec["view_power"]
                row["confidence_power"] = spec["confidence_power"]
                rows.append(row)
                print(row, flush=True)

            quality_specs = [
                {
                    "name": "qualitySharp_conflictTau004",
                    "sharpness_strength": 1.0,
                    "prior_tau": 0.0,
                    "known_preserve_tau": 0.0,
                    "unknown_base": 1.0,
                    "confidence_power": 1.0,
                    "final_weight_power": 1.0,
                    "conflict_tau": 0.04,
                    "edge_weight_strength": 0.0,
                },
                {
                    "name": "qualityKnown_conflictTau004",
                    "sharpness_strength": 0.0,
                    "prior_tau": 0.0,
                    "known_preserve_tau": 0.08,
                    "unknown_base": 1.0,
                    "confidence_power": 1.0,
                    "final_weight_power": 1.0,
                    "conflict_tau": 0.04,
                    "edge_weight_strength": 0.0,
                },
                {
                    "name": "qualityPriorSoft_conflictTau004",
                    "sharpness_strength": 0.5,
                    "prior_tau": 0.35,
                    "known_preserve_tau": 0.08,
                    "unknown_base": 1.0,
                    "confidence_power": 1.0,
                    "final_weight_power": 1.0,
                    "conflict_tau": 0.04,
                    "edge_weight_strength": 0.0,
                },
                {
                    "name": "qualitySharp_selective",
                    "sharpness_strength": 1.0,
                    "prior_tau": 0.0,
                    "known_preserve_tau": 0.08,
                    "unknown_base": 1.0,
                    "confidence_power": 1.25,
                    "final_weight_power": 1.5,
                    "conflict_tau": 0.04,
                    "edge_weight_strength": 0.0,
                },
                {
                    "name": "qualitySharpEdge_selective",
                    "sharpness_strength": 0.75,
                    "prior_tau": 0.0,
                    "known_preserve_tau": 0.08,
                    "unknown_base": 1.0,
                    "confidence_power": 1.25,
                    "final_weight_power": 1.5,
                    "conflict_tau": 0.04,
                    "edge_weight_strength": 0.75,
                },
            ]
            for spec in quality_specs:
                name = f"screenSplat_{suffix}_weighted_{spec['name']}"
                variant_dir = out_dir / name
                (variant_dir / "models").mkdir(parents=True, exist_ok=True)
                (variant_dir / "others").mkdir(parents=True, exist_ok=True)
                confidence = make_source_confidence(
                    images,
                    c_prior=c_prior,
                    unknown_mask=unknown_mask,
                    sharpness_strength=spec["sharpness_strength"],
                    prior_tau=spec["prior_tau"],
                    known_preserve_tau=spec["known_preserve_tau"],
                    unknown_base=spec["unknown_base"],
                )
                atlas, painted = screen_splat_fuse(
                    images,
                    vertices,
                    faces,
                    f_normals,
                    xatlas,
                    cams,
                    base_dirs,
                    cfg.res,
                    cfg.xatlas_texture_res,
                    glctx,
                    splat_radius=args.splat_radius,
                    edge_weight_strength=spec["edge_weight_strength"],
                    conflict_tau=spec["conflict_tau"],
                    source_confidence=confidence,
                    confidence_power=spec["confidence_power"],
                    final_weight_power=spec["final_weight_power"],
                    uv_map=uv_map,
                    hard_mask=hard_mask,
                    face_idx=face_idx,
                )
                save_textured_mesh(vertices, xatlas["uvs"].to(device), faces, xatlas["mesh_tex_idx"].to(device), atlas, xatlas["mask"].to(device), str(variant_dir))
                render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
                row = metric_against_eval_views(variant_dir, Path(args.eval_views), cfg, device, glctx)
                row["painted_ratio"] = float(painted.float().mean().item())
                for key, value in spec.items():
                    if key != "name":
                        row[key] = value
                rows.append(row)
                print(row, flush=True)

    viewer_note = ""
    viewer_variant = out_dir / "screenSplat_inpainted_weighted"
    if args.export_viewer_compatible and viewer_variant.exists():
        render_no_texture_flip(viewer_variant, cfg, device, glctx)
        viewer_dir = export_viewer_compatible_variant(viewer_variant, cfg, device, glctx)
        make_viewer_compat_check(out_dir, viewer_variant, viewer_dir)
        viewer_note = (
            "\nViewer compatibility:\n\n"
            "The metric/comparison renders use the project renderer with `texture_flip_v=True`. "
            "For standard OBJ viewers, use the automatically exported copy:\n\n"
            f"- `{viewer_dir.name}/models/model_normalized.obj`\n"
            "- `viewer_compat_vflip_check.png`\n\n"
        )

    with (out_dir / "multiview_screen_splat_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = sorted(set().union(*[r.keys() for r in rows]))
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    make_comparison(out_dir, rows, Path(args.eval_views), cfg)
    best = min(rows, key=lambda r: r["render_target_mae_unknownmask"])
    (out_dir / "experiment_summary.md").write_text(
        "# Multi-View Screen Splat Fusion\n\n"
        "This replaces atlas-texel unprojection with direct screen-pixel-to-UV splatting using the verified orientation "
        "`source flip Y + atlas inverse V`. It is the first end-to-end mesh texture experiment after the 74/75/76 oracle fix.\n\n"
        f"- source run: `{args.source_run}`\n"
        f"- eval/source views: `{args.eval_views}`\n"
        f"- splat radius: `{args.splat_radius}`\n\n"
        "Metrics:\n\n"
        + "\n".join(
            f"- `{r['variant']}`: obj `{r['render_target_mae_obj']:.6f}`, unknown `{r['render_target_mae_unknownmask']:.6f}`"
            for r in rows
        )
        + f"\n\nBest unknown: `{best['variant']}` = `{best['render_target_mae_unknownmask']:.6f}`.\n\n"
        + viewer_note
        + "Artifacts:\n\n- `multiview_screen_splat_comparison.png`\n- `multiview_screen_splat_metrics.csv`\n",
        encoding="utf-8",
    )
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
