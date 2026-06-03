#!/usr/bin/env python3
"""GT-geometry oracle for texture baking limits.

This tests whether the poor target-view oracle in experiment 72 is caused by
the reconstructed POCO geometry or by the atlas baking/projection path itself.
It uses the original textured GSO mesh as geometry, unwraps it with xatlas, then
bakes each GT target view back to the xatlas texture and renders from the same
camera.  It also renders the original GT mesh natively to verify camera/target
alignment.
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

import kaolin as kal
import nvdiffrast.torch as dr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from demo import save_textured_mesh
from models.get3d.extract_texture_map import xatlas_uvmap_w_face_id
from pointdreamer.ours_utils import get_point_validation_by_depth, get_rendered_hard_mask_and_face_idx_batch
from scripts.benchmark_surface_fusion import load_cfg, render_mesh_views
from utils.camera_utils import create_cameras, render_textured_mesh
from utils.other_utils import read_ply_xyzrgb


OBJECT_NAME = "Tag_Dishtowel_Basket_Weave_Red_18_x_26"


def normalize_by_mesh(points: torch.Tensor, vertices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    vertices_min = vertices.min(0)[0]
    vertices_max = vertices.max(0)[0]
    center = (vertices_max + vertices_min) / 2.0
    scale = (vertices_max - vertices_min).max()
    return (points - center) / scale, (vertices - center) / scale


def load_target_stack(view_dir: Path, view_num: int, res: int, device: torch.device) -> torch.Tensor:
    images = []
    for i in range(view_num):
        image = Image.open(view_dir / f"{i}_target.png").convert("RGB").resize((res, res), Image.Resampling.BICUBIC)
        arr = np.asarray(image).astype(np.float32) / 255.0
        images.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(images).to(device)


def sample_targets(images: torch.Tensor, uv: torch.Tensor, flip_source: bool) -> torch.Tensor:
    sampled = []
    for i in range(images.shape[0]):
        view = torch.flip(images[i], [1]) if flip_source else images[i]
        grid = (uv[i].float().clamp(0, 1) * 2.0 - 1.0).view(1, -1, 1, 2)
        values = F.grid_sample(
            view.unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )[0, :, :, 0].t()
        sampled.append(values)
    return torch.stack(sampled)


def metric_render_dir(render_dir: Path, eval_views: Path, view_num: int) -> dict:
    obj_errs = []
    unknown_errs = []
    per_view = []
    for i in range(view_num):
        rendered = Image.open(render_dir / f"albedo_{i + 1:03d}.png").convert("RGBA")
        target = Image.open(eval_views / f"{i}_target.png").convert("RGB").resize(rendered.size, Image.Resampling.BICUBIC)
        mask = Image.open(eval_views / f"{i}_mask.png").convert("L").resize(rendered.size, Image.Resampling.NEAREST)
        r = np.asarray(rendered).astype(np.float32) / 255.0
        t = np.asarray(target).astype(np.float32) / 255.0
        alpha = r[..., 3] > 0.5
        unknown = np.asarray(mask) > 127
        err = np.abs(r[..., :3] - t).mean(axis=-1)
        obj = float(err[alpha].mean())
        unk = float(err[alpha & unknown].mean())
        obj_errs.append(obj)
        unknown_errs.append(unk)
        per_view.append({"view": i, "obj": obj, "unknown": unk})
    return {
        "render_target_mae_obj": float(np.mean(obj_errs)),
        "render_target_mae_unknownmask": float(np.mean(unknown_errs)),
        "per_view": per_view,
    }


def metric_same_view(render_path: Path, eval_views: Path, view_idx: int) -> dict:
    rendered = Image.open(render_path).convert("RGBA")
    target = Image.open(eval_views / f"{view_idx}_target.png").convert("RGB").resize(rendered.size, Image.Resampling.BICUBIC)
    mask = Image.open(eval_views / f"{view_idx}_mask.png").convert("L").resize(rendered.size, Image.Resampling.NEAREST)
    r = np.asarray(rendered).astype(np.float32) / 255.0
    t = np.asarray(target).astype(np.float32) / 255.0
    alpha = r[..., 3] > 0.5
    unknown = np.asarray(mask) > 127
    err = np.abs(r[..., :3] - t).mean(axis=-1)
    return {"view": view_idx, "same_view_obj": float(err[alpha].mean()), "same_view_unknown": float(err[alpha & unknown].mean())}


def nearest_fill_atlas(atlas: torch.Tensor, painted: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    atlas_np = atlas.detach().cpu().numpy()
    painted_np = painted.detach().cpu().numpy().astype(bool)
    valid_np = valid_mask.detach().cpu().numpy().astype(bool)
    fill_np = atlas_np.copy()
    if painted_np.any():
        _, indices = ndimage.distance_transform_edt(~painted_np, return_indices=True)
        nearest = atlas_np[indices[0], indices[1]]
        fill_np[valid_np & ~painted_np] = nearest[valid_np & ~painted_np]
    return torch.from_numpy(fill_np).to(atlas.device).float()


def compute_atlas_projection(cfg, coords, vertices, faces, xatlas, cams, glctx, device, depth_offset):
    hard_masks, _face_idxs, mesh_depths, _vert_uvs, _uv_centers, _uv_scales, _padding, _point_uvs, _point_depths = (
        get_rendered_hard_mask_and_face_idx_batch(
            cams,
            vertices,
            faces,
            coords,
            glctx=glctx,
            rescale=False,
            padding=cfg.crop_padding,
        )
    )
    mask = xatlas["mask"].to(device)
    gb_pos = xatlas["gb_pos"].to(device)
    per_pixel_mask = mask[0, :, :, 0].bool()
    points = gb_pos[0][per_pixel_mask]
    transformed = torch.stack([cam.transform(points) for cam in cams], dim=0)
    depths = transformed[..., 2]
    uvs = transformed[..., :2] * 0.5 + 0.5
    visibility, _ = get_point_validation_by_depth(cfg.cam_res, uvs, depths, mesh_depths, offset=depth_offset, vis=False)
    return {
        "points": points,
        "uvs": uvs,
        "visibility": visibility.t().contiguous(),
        "per_pixel_mask": per_pixel_mask,
        "mask": mask,
    }


def bake_single_view_oracle(
    view_idx: int,
    flip_source: bool,
    images: torch.Tensor,
    fixed,
    proj: dict,
    out_dir: Path,
    device,
) -> Path:
    cfg, _coords, _colors, vertices, faces, _f_normals, xatlas, _camera_info = fixed
    sampled = sample_targets(images, proj["uvs"], flip_source).permute(1, 0, 2)  # [N,V,3]
    colors = sampled[:, view_idx].clamp(0, 1)
    valid = proj["visibility"][:, view_idx]
    res = cfg.xatlas_texture_res
    yyxx = torch.stack(torch.meshgrid(torch.arange(res, device=device), torch.arange(res, device=device), indexing="ij"), dim=-1)
    coords = yyxx[proj["per_pixel_mask"]]
    atlas = torch.zeros((res, res, 3), device=device)
    painted = torch.zeros((res, res), device=device).bool()
    atlas[coords[valid][:, 0], coords[valid][:, 1]] = colors[valid]
    painted[coords[valid][:, 0], coords[valid][:, 1]] = True
    atlas = nearest_fill_atlas(atlas, painted, proj["per_pixel_mask"])
    variant_dir = out_dir / f"gtgeom_target_single_view_{view_idx:02d}_{'flip' if flip_source else 'noflip'}"
    (variant_dir / "models").mkdir(parents=True, exist_ok=True)
    (variant_dir / "others").mkdir(parents=True, exist_ok=True)
    save_textured_mesh(
        vertices,
        xatlas["uvs"].to(device),
        faces,
        xatlas["mesh_tex_idx"].to(device),
        atlas,
        xatlas["mask"].to(device),
        str(variant_dir),
    )
    return variant_dir


def make_comparison(out_dir: Path, eval_views: Path, rows: list[dict], view_num: int) -> None:
    font = ImageFont.load_default()
    cell = 192
    label_w = 82
    header_h = 30
    row_h = cell + 16
    cols = ["target"] + [r["label"] for r in rows]
    canvas = Image.new("RGB", (label_w + len(cols) * cell, header_h + view_num * row_h), "white")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(cols):
        draw.text((label_w + j * cell + 6, 9), label[:25], fill=(0, 0, 0), font=font)
    for i in range(view_num):
        y = header_h + i * row_h
        draw.text((8, y + cell // 2), f"view {i:02d}", fill=(0, 0, 0), font=font)
        paths = [eval_views / f"{i}_target.png"]
        paths += [Path(r["render_dir"]) / f"albedo_{i + 1:03d}.png" for r in rows]
        for j, path in enumerate(paths):
            image = Image.open(path).convert("RGBA")
            bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
            bg.alpha_composite(image)
            canvas.paste(bg.convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC), (label_w + j * cell, y))
    canvas.save(out_dir / "gt_geometry_oracle_comparison.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="GT geometry target-bake oracle.")
    parser.add_argument(
        "--source-config",
        default="output/10_大狠劲视觉补图/53_纹理重建_SurfaceControlNet45_faceBestBilinearK5_TagDishtowelBasket/"
        "Tag_Dishtowel_Basket_Weave_Red_18_x_26_surface_controlnet45_texture_recon_facebest_bilinear_k5/config.yaml",
    )
    parser.add_argument(
        "--gt-mesh",
        default=f"datasets/google_scanned_objects/meshes/google_scanned_objects/{OBJECT_NAME}/meshes/model.obj",
    )
    parser.add_argument(
        "--pc",
        default=f"datasets/google_scanned_objects/pc_ply/{OBJECT_NAME}.ply",
    )
    parser.add_argument(
        "--eval-views",
        default="output/10_大狠劲视觉补图/47_SurfaceControlNet45_directX0_TagDishtowelBasket_t80/views",
    )
    parser.add_argument("--out", default="output/10_大狠劲视觉补图/73_GTGeometryTextureOracle_TagDishtowelBasket")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--depth-offset", type=float, default=0.0001)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for nvdiffrast.")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    glctx = dr.RasterizeCudaContext(device=device)
    cfg = load_cfg(Path(args.source_config))
    cfg.xatlas_texture_res = int(cfg.xatlas_texture_res)
    cfg.res = int(cfg.res)
    cfg.cam_res = int(cfg.cam_res)

    mesh = kal.io.obj.import_mesh(str(args.gt_mesh), with_materials=True)
    raw_vertices = mesh.vertices.to(device).float()
    faces = mesh.faces.to(device).long()
    xyz_np, rgb_np = read_ply_xyzrgb(args.pc)
    coords = torch.tensor(xyz_np, device=device).float()
    colors = torch.tensor(rgb_np, device=device).float()
    if colors.max() > 1.0:
        colors = colors / 255.0
    coords, vertices = normalize_by_mesh(coords, raw_vertices)
    _dummy, vertices = normalize_by_mesh(raw_vertices, raw_vertices)
    f_normals = kal.ops.mesh.face_normals(face_vertices=vertices[faces].unsqueeze(0), unit=True)[0]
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

    native_dir = out_dir / "native_gt_mesh_render"
    render_textured_mesh(
        str(args.gt_mesh),
        cams,
        device,
        str(native_dir),
        glctx,
        save=True,
        vertices=vertices.clone(),
        normalize_mesh=False,
        texture_flip_v=False,
    )
    native_metrics = metric_render_dir(native_dir, Path(args.eval_views), cfg.view_num)

    xatlas_cache = out_dir / f"xatlas_gtgeom_{cfg.xatlas_texture_res}.pth"
    if xatlas_cache.exists():
        xatlas = torch.load(xatlas_cache, map_location=device)
        for key, value in list(xatlas.items()):
            if torch.is_tensor(value):
                xatlas[key] = value.to(device)
    else:
        uvs, mesh_tex_idx, gb_pos, mask, per_face = xatlas_uvmap_w_face_id(glctx, vertices, faces, cfg.xatlas_texture_res)
        xatlas = {
            "uvs": uvs,
            "mesh_tex_idx": mesh_tex_idx,
            "gb_pos": gb_pos,
            "mask": mask,
            "per_atlas_pixel_face_id": per_face,
        }
        torch.save(xatlas, xatlas_cache)

    fixed = (cfg, coords, colors, vertices, faces, f_normals, xatlas, camera_info)
    proj = compute_atlas_projection(cfg, coords, vertices, faces, xatlas, cams, glctx, device, args.depth_offset)
    images = load_target_stack(Path(args.eval_views), cfg.view_num, cfg.res, device)

    rows = []
    comparison_rows = [
        {"label": "native GT mesh", "render_dir": str(native_dir), **native_metrics},
    ]
    for flip_source in [True, False]:
        variant_root = out_dir / ("single_view_oracle_flip" if flip_source else "single_view_oracle_noflip")
        variant_root.mkdir(parents=True, exist_ok=True)
        same_rows = []
        for view_idx in range(cfg.view_num):
            variant_dir = bake_single_view_oracle(view_idx, flip_source, images, fixed, proj, variant_root, device)
            render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
            row = metric_same_view(
                variant_dir / "rendered_albedo" / f"albedo_{view_idx + 1:03d}.png",
                Path(args.eval_views),
                view_idx,
            )
            row["dir"] = str(variant_dir)
            same_rows.append(row)
            print({"flip_source": flip_source, **row}, flush=True)
        csv_path = variant_root / "single_view_oracle_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(same_rows[0].keys()))
            writer.writeheader()
            writer.writerows(same_rows)
        best_view = min(same_rows, key=lambda r: r["same_view_unknown"])
        avg_unknown = float(np.mean([r["same_view_unknown"] for r in same_rows]))
        rows.append(
            {
                "variant": "gtgeom_single_view_flip" if flip_source else "gtgeom_single_view_noflip",
                "avg_same_view_unknown": avg_unknown,
                "best_same_view_unknown": best_view["same_view_unknown"],
                "best_view": best_view["view"],
                "metrics_csv": str(csv_path),
            }
        )
        # Add a representative all-view render set from the best variant.
        comparison_rows.append(
            {
                "label": "xatlas flip" if flip_source else "xatlas noflip",
                "render_dir": str(Path(best_view["dir"]) / "rendered_albedo"),
                "render_target_mae_obj": 0.0,
                "render_target_mae_unknownmask": avg_unknown,
                "per_view": [],
            }
        )

    summary_rows = [
        {
            "variant": "native_gt_mesh_render",
            "render_target_mae_obj": native_metrics["render_target_mae_obj"],
            "render_target_mae_unknownmask": native_metrics["render_target_mae_unknownmask"],
            "avg_same_view_unknown": "",
            "best_same_view_unknown": "",
            "best_view": "",
            "metrics_csv": "",
            "dir": str(native_dir),
        }
    ] + rows
    with (out_dir / "gt_geometry_oracle_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "variant",
            "render_target_mae_obj",
            "render_target_mae_unknownmask",
            "avg_same_view_unknown",
            "best_same_view_unknown",
            "best_view",
            "metrics_csv",
            "dir",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    make_comparison(out_dir, Path(args.eval_views), comparison_rows, cfg.view_num)
    (out_dir / "experiment_summary.md").write_text(
        "# GT Geometry Texture Oracle\n\n"
        "This experiment tests whether the failed target oracle in 72 was caused by the POCO reconstructed geometry. "
        "It uses the original GSO textured mesh geometry and compares native GT rendering against xatlas target-view baking.\n\n"
        f"- GT mesh: `{args.gt_mesh}`\n"
        f"- eval target views: `{args.eval_views}`\n"
        f"- xatlas resolution: `{cfg.xatlas_texture_res}`\n\n"
        "Results:\n\n"
        f"- native GT mesh render: obj `{native_metrics['render_target_mae_obj']:.6f}`, "
        f"unknown `{native_metrics['render_target_mae_unknownmask']:.6f}`\n"
        + "\n".join(
            f"- `{r['variant']}`: avg same-view unknown `{r['avg_same_view_unknown']:.6f}`, "
            f"best view `{r['best_view']}` unknown `{r['best_same_view_unknown']:.6f}`"
            for r in rows
        )
        + "\n\n"
        "Interpretation:\n\n"
        "If native GT mesh render is close to zero, camera/target alignment is fine. "
        "If xatlas target-bake is still high, the remaining bottleneck is the bake/unproject/UV texture representation, "
        "not the generated SCN views. If GT geometry sharply improves xatlas target-bake relative to 72, then POCO geometry was the main ceiling.\n\n"
        "Artifacts:\n\n"
        "- `gt_geometry_oracle_comparison.png`\n"
        "- `gt_geometry_oracle_metrics.csv`\n"
        "- `single_view_oracle_flip/single_view_oracle_metrics.csv`\n"
        "- `single_view_oracle_noflip/single_view_oracle_metrics.csv`\n",
        encoding="utf-8",
    )
    print(json.dumps(summary_rows, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
