#!/usr/bin/env python3
"""Fairly compare atlas fusion strategies on fixed geometry, UVs, and views."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import kaolin as kal
import nvdiffrast.torch as dr
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from munch import Munch

import demo
from demo import colorize_one_mesh, save_textured_mesh
from utils.camera_utils import create_cameras, render_textured_mesh
from utils.other_utils import read_ply_xyzrgb


def load_cfg(path: Path) -> Munch:
    with path.open("r", encoding="utf-8") as f:
        return Munch.fromDict(yaml.safe_load(f))


def load_fixed_inputs(source_run: Path, device: torch.device):
    cfg = load_cfg(source_run / "config.yaml")
    xatlas_dict = torch.load(source_run / "geo" / f"xatlas_{cfg.xatlas_texture_res}.pth", map_location=device)
    for key, value in list(xatlas_dict.items()):
        if torch.is_tensor(value):
            xatlas_dict[key] = value.to(device)

    mesh_candidates = sorted((source_run / "geo").glob("*_untextured/models/model_normalized.obj"))
    if not mesh_candidates:
        raise FileNotFoundError(f"Missing fixed untextured mesh under {source_run / 'geo'}")
    mesh = kal.io.obj.import_mesh(str(mesh_candidates[0]))
    vertices = mesh.vertices.to(device)
    faces = mesh.faces.to(device).long()
    f_normals = kal.ops.mesh.face_normals(face_vertices=vertices[faces].unsqueeze(0), unit=True)[0]

    xyz, rgb = read_ply_xyzrgb(str(source_run / "input_pc.ply"))
    coords = torch.tensor(xyz, device=device).float()
    colors = torch.tensor(rgb, device=device).float()
    if colors.max() > 1.0:
        colors = colors / 255.0

    cams, base_dirs, eye_positions, up_dirs = create_cameras(
        num_views=cfg.view_num,
        distance=1.6,
        res=cfg.cam_res,
        distribution=cfg.camera_distribution,
        device=device,
    )
    camera_info = {
        "cams": cams,
        "base_dirs": base_dirs,
        "eye_positions": eye_positions,
        "up_dirs": up_dirs,
        "cam_RTs": None,
        "cam_K": None,
    }
    return cfg, coords, colors, vertices, faces, f_normals, xatlas_dict, camera_info


def copy_fixed_views(source_views: Path, dest_others: Path, view_num: int) -> None:
    dest_others.mkdir(parents=True, exist_ok=True)
    for i in range(view_num):
        shutil.copy2(source_views / f"{i}_inpainted.png", dest_others / f"{i}_inpainted.png")


def render_mesh_views(mesh_dir: Path, out_dir: Path, view_num: int, camera_distribution: str, device: torch.device, glctx) -> None:
    cams, _, _, _ = create_cameras(
        num_views=view_num,
        distance=1.6,
        res=512,
        distribution=camera_distribution,
        device=device,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    render_textured_mesh(
        str(mesh_dir / "model_normalized.obj"),
        cams,
        device,
        str(out_dir),
        glctx,
        save=True,
        normalize_mesh=True,
        light_dirs=None,
    )


def make_comparison(out_dir: Path, source_views: Path, variant_dirs: list[Path], variant_labels: list[str], view_num: int) -> None:
    font = ImageFont.load_default()
    cell = 176
    label_w = 70
    header_h = 28
    row_h = cell + 16
    cols = ["SCN45 view", "target"] + variant_labels
    canvas = Image.new("RGB", (label_w + len(cols) * cell, header_h + view_num * row_h), "white")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(cols):
        draw.text((label_w + j * cell + 6, 8), label, fill=(0, 0, 0), font=font)
    for i in range(view_num):
        y = header_h + i * row_h
        draw.text((8, y + cell // 2), f"view {i:02d}", fill=(0, 0, 0), font=font)
        paths = [source_views / f"{i}_inpainted.png", source_views / f"{i}_target.png"]
        paths += [d / "rendered_albedo" / f"albedo_{i + 1:03d}.png" for d in variant_dirs]
        for j, path in enumerate(paths):
            image = Image.open(path).convert("RGBA")
            bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
            bg.alpha_composite(image)
            canvas.paste(bg.convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC), (label_w + j * cell, y))
    canvas.save(out_dir / "fair_fusion_comparison.png")

    atlas_w = 320
    atlas = Image.new("RGB", (atlas_w * len(variant_dirs), atlas_w + 30), "white")
    draw = ImageDraw.Draw(atlas)
    for j, (label, variant_dir) in enumerate(zip(variant_labels, variant_dirs)):
        draw.text((j * atlas_w + 8, 8), f"{label} atlas", fill=(0, 0, 0), font=font)
        image = Image.open(variant_dir / "models" / "model_normalized.png").convert("RGB")
        atlas.paste(image.resize((atlas_w, atlas_w), Image.Resampling.BICUBIC), (j * atlas_w, 30))
    atlas.save(out_dir / "fair_atlas_comparison.png")


def run_variant(
    name: str,
    params: dict,
    out_dir: Path,
    source_views: Path,
    fixed,
    device: torch.device,
    glctx,
) -> Path:
    cfg, coords, colors, vertices, faces, f_normals, xatlas_dict, camera_info = fixed
    variant_dir = out_dir / name
    others_dir = variant_dir / "others"
    (variant_dir / "models").mkdir(parents=True, exist_ok=True)
    copy_fixed_views(source_views, others_dir, cfg.view_num)

    vertices_out, uvs, faces_out, mesh_tex_idx, atlas_img, mask = colorize_one_mesh(
        coords,
        colors,
        vertices,
        faces,
        f_normals,
        xatlas_dict,
        camera_info,
        view_num=cfg.view_num,
        res=cfg.res,
        cam_res=cfg.cam_res,
        refine_res=cfg.refine_res,
        device=device,
        save_img_path=str(others_dir),
        point_validation_by_o3d=cfg.point_validation_by_o3d,
        refine_point_validation_by_remove_abnormal_depth=cfg.refine_point_validation_by_remove_abnormal_depth,
        hidden_point_removal_radius=cfg.hidden_point_removal_radius,
        texture_gen_method=cfg.texture_gen_method,
        point_size=cfg.point_size,
        edge_point_size=cfg.edge_point_size,
        crop_img=cfg.crop_img,
        crop_padding=cfg.crop_padding,
        mask_ratio_thresh=cfg.mask_ratio_thresh,
        optimize_from=cfg.optimize_from,
        edge_dilate_kernels=params["edge_dilate_kernels"],
        complete_unseen_by=params["complete_unseen_by"],
        inpainter=None,
        glctx=glctx,
        logger=None,
        xatlas_texture_res=cfg.xatlas_texture_res,
        surface_fusion_mode=params["surface_fusion_mode"],
        surface_sample_mode=params["surface_sample_mode"],
        surface_agreement_temperature=params.get("surface_agreement_temperature", 0.15),
        surface_agreement_sigma=params.get("surface_agreement_sigma", 0.08),
    )
    save_textured_mesh(vertices_out, uvs, faces_out, mesh_tex_idx, atlas_img, mask, str(variant_dir))
    render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
    (variant_dir / "fusion_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    return variant_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark surface fusion with fixed geometry/UV/views.")
    parser.add_argument(
        "--source-run",
        default="output/10_大狠劲视觉补图/53_纹理重建_SurfaceControlNet45_faceBestBilinearK5_TagDishtowelBasket/"
        "Tag_Dishtowel_Basket_Weave_Red_18_x_26_surface_controlnet45_texture_recon_facebest_bilinear_k5",
    )
    parser.add_argument(
        "--source-views",
        default="output/10_大狠劲视觉补图/47_SurfaceControlNet45_directX0_TagDishtowelBasket_t80/views",
    )
    parser.add_argument("--out", default="output/10_大狠劲视觉补图/57_SurfaceFusion_fairAblation_TagDishtowelBasket")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("nvdiffrast benchmark requires CUDA.")
    glctx = dr.RasterizeCudaContext(device=device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_run = Path(args.source_run)
    source_views = Path(args.source_views)

    fixed = load_fixed_inputs(source_run, device)
    variants = [
        (
            "pixelBest_nearest_k21_neighbor",
            {
                "surface_fusion_mode": "pixel_best",
                "surface_sample_mode": "nearest",
                "edge_dilate_kernels": [21],
                "complete_unseen_by": "neighbor",
            },
        ),
        (
            "faceBest_bilinear_k21_neighbor",
            {
                "surface_fusion_mode": "face_best",
                "surface_sample_mode": "bilinear",
                "edge_dilate_kernels": [21],
                "complete_unseen_by": "neighbor",
            },
        ),
        (
            "faceBest_bilinear_k5_neighbor",
            {
                "surface_fusion_mode": "face_best",
                "surface_sample_mode": "bilinear",
                "edge_dilate_kernels": [5],
                "complete_unseen_by": "neighbor",
            },
        ),
        (
            "faceBest_bilinear_k5_unproject",
            {
                "surface_fusion_mode": "face_best",
                "surface_sample_mode": "bilinear",
                "edge_dilate_kernels": [5],
                "complete_unseen_by": "unproject",
            },
        ),
        (
            "agreementWeighted_bilinear_k5_neighbor",
            {
                "surface_fusion_mode": "agreement_weighted",
                "surface_sample_mode": "bilinear",
                "edge_dilate_kernels": [5],
                "complete_unseen_by": "neighbor",
                "surface_agreement_temperature": 0.12,
                "surface_agreement_sigma": 0.06,
            },
        ),
    ]

    variant_dirs = []
    labels = []
    for label, params in variants:
        print(f"[variant] {label}")
        variant_dirs.append(run_variant(label, params, out_dir, source_views, fixed, device, glctx))
        labels.append(label.replace("_", "\n"))

    make_comparison(out_dir, source_views, variant_dirs, labels, fixed[0].view_num)
    summary = (
        "# Fair Surface Fusion Ablation\n\n"
        "Fixed inputs:\n\n"
        f"- source run: `{source_run}`\n"
        f"- source views: `{source_views}`\n"
        "- geometry, xatlas UVs, camera set, and SCN45 inpainted views are held fixed.\n\n"
        "Variants:\n\n"
        + "\n".join(f"- `{name}`: `{params}`" for name, params in variants)
        + "\n\nArtifacts:\n\n"
        "- `fair_fusion_comparison.png`\n"
        "- `fair_atlas_comparison.png`\n"
        "- one textured mesh per variant directory\n"
    )
    (out_dir / "experiment_summary.md").write_text(summary, encoding="utf-8")
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
