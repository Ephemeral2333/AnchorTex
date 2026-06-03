#!/usr/bin/env python3
"""Screen-pixel-to-UV splat texture baking diagnostics.

Experiment 73 showed that target-view baking through the existing atlas-texel
projection path fails even on GT geometry. This script tests the inverse route:
rasterize the mesh, read each visible screen pixel's xatlas UV, and splat the
screen color directly into the atlas. For same-view oracle this should be a much
stronger upper bound on whether xatlas can carry the texture at all.
"""

from __future__ import annotations

import argparse
import csv
import json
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
from scripts.benchmark_surface_fusion import load_cfg, load_fixed_inputs, render_mesh_views
from scripts.gt_geometry_texture_oracle import normalize_by_mesh
from utils.camera_utils import create_cameras
from utils.other_utils import read_ply_xyzrgb


OBJECT_NAME = "Tag_Dishtowel_Basket_Weave_Red_18_x_26"


def load_views(view_dir: Path, suffix: str, view_num: int, res: int, device: torch.device) -> torch.Tensor:
    images = []
    for i in range(view_num):
        image = Image.open(view_dir / f"{i}_{suffix}.png").convert("RGB").resize((res, res), Image.Resampling.BICUBIC)
        images.append(torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1))
    return torch.stack(images).to(device)


def nearest_fill(atlas: torch.Tensor, painted: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    atlas_np = atlas.detach().cpu().numpy()
    painted_np = painted.detach().cpu().numpy().astype(bool)
    valid_np = valid.detach().cpu().numpy().astype(bool)
    out = atlas_np.copy()
    if painted_np.any():
        _, idx = ndimage.distance_transform_edt(~painted_np, return_indices=True)
        nearest = atlas_np[idx[0], idx[1]]
        out[valid_np & ~painted_np] = nearest[valid_np & ~painted_np]
    return torch.from_numpy(out).to(atlas.device).float()


def make_uv_raster(vertices: torch.Tensor, faces: torch.Tensor, xatlas: dict, cams, res: int, glctx):
    device = vertices.device
    pos = torch.zeros((len(cams), vertices.shape[0], 4), device=device)
    for i, cam in enumerate(cams):
        pos[i] = F.pad(cam.transform(vertices.unsqueeze(0)), (0, 1), value=1.0).contiguous()
    rast = dr.rasterize(glctx, pos, faces.int(), resolution=[res, res], grad_db=False)[0]
    hard_mask = rast[..., -1] != 0
    uvs = F.pad(xatlas["uvs"].unsqueeze(0).to(device), (0, 0, 0, 1))
    face_uvs_idx = xatlas["mesh_tex_idx"].to(device).long().clone()
    face_uvs_idx[face_uvs_idx == -1] = uvs.shape[1] - 1
    uv_map = dr.interpolate(uvs, rast, face_uvs_idx.int())[0]
    return uv_map, hard_mask


def valid_atlas_mask(xatlas: dict) -> torch.Tensor:
    return xatlas["mask"][0, :, :, 0].bool()


def splat_one_view(
    view_idx: int,
    images: torch.Tensor,
    uv_map: torch.Tensor,
    hard_mask: torch.Tensor,
    xatlas: dict,
    tex_res: int,
    source_flip_y: bool,
    atlas_flip_v: bool,
    splat_radius: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = images.device
    source = torch.flip(images[view_idx], [1]) if source_flip_y else images[view_idx]
    colors_hwc = source.permute(1, 2, 0)
    mask = hard_mask[view_idx]
    uv = uv_map[view_idx][mask] % 1.0
    colors = colors_hwc[mask]
    x = (uv[:, 0] * (tex_res - 1)).round().long().clamp(0, tex_res - 1)
    if atlas_flip_v:
        y = ((1.0 - uv[:, 1]) * (tex_res - 1)).round().long().clamp(0, tex_res - 1)
    else:
        y = (uv[:, 1] * (tex_res - 1)).round().long().clamp(0, tex_res - 1)

    accum = torch.zeros((tex_res, tex_res, 3), device=device)
    counts = torch.zeros((tex_res, tex_res, 1), device=device)
    offsets = [(0, 0)]
    for d in range(1, splat_radius + 1):
        offsets.extend([(d, 0), (-d, 0), (0, d), (0, -d), (d, d), (d, -d), (-d, d), (-d, -d)])
    for dy, dx in offsets:
        yy = (y + dy).clamp(0, tex_res - 1)
        xx = (x + dx).clamp(0, tex_res - 1)
        accum.index_put_((yy, xx), colors, accumulate=True)
        counts.index_put_((yy, xx), torch.ones((colors.shape[0], 1), device=device), accumulate=True)
    painted = counts[..., 0] > 0
    atlas = accum / counts.clamp_min(1.0)
    atlas = nearest_fill(atlas, painted, valid_atlas_mask(xatlas))
    return atlas, painted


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


def metric_render_dir(render_dir: Path, eval_views: Path, view_num: int) -> dict:
    obj = []
    unk = []
    for i in range(view_num):
        row = metric_same_view(render_dir / f"albedo_{i + 1:03d}.png", eval_views, i)
        obj.append(row["same_view_obj"])
        unk.append(row["same_view_unknown"])
    return {"obj": float(np.mean(obj)), "unknown": float(np.mean(unk))}


def save_variant(atlas, vertices, faces, xatlas, out_dir: Path):
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "others").mkdir(parents=True, exist_ok=True)
    save_textured_mesh(
        vertices,
        xatlas["uvs"].to(vertices.device),
        faces,
        xatlas["mesh_tex_idx"].to(vertices.device),
        atlas,
        xatlas["mask"].to(vertices.device),
        str(out_dir),
    )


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
    canvas.save(out_dir / "screen_splat_comparison.png")


def load_gt_geometry(args, cfg, device, glctx):
    mesh = kal.io.obj.import_mesh(str(args.gt_mesh), with_materials=True)
    raw_vertices = mesh.vertices.to(device).float()
    faces = mesh.faces.to(device).long()
    xyz_np, rgb_np = read_ply_xyzrgb(args.pc)
    coords = torch.tensor(xyz_np, device=device).float()
    colors = torch.tensor(rgb_np, device=device).float()
    if colors.max() > 1:
        colors = colors / 255.0
    coords, vertices = normalize_by_mesh(coords, raw_vertices)
    _tmp, vertices = normalize_by_mesh(raw_vertices, raw_vertices)
    f_normals = kal.ops.mesh.face_normals(face_vertices=vertices[faces].unsqueeze(0), unit=True)[0]
    cache = Path(args.out) / f"xatlas_gtgeom_{cfg.xatlas_texture_res}.pth"
    if cache.exists():
        xatlas = torch.load(cache, map_location=device)
        for k, v in list(xatlas.items()):
            if torch.is_tensor(v):
                xatlas[k] = v.to(device)
    else:
        uvs, mesh_tex_idx, gb_pos, mask, per_face = xatlas_uvmap_w_face_id(glctx, vertices, faces, cfg.xatlas_texture_res)
        xatlas = {"uvs": uvs, "mesh_tex_idx": mesh_tex_idx, "gb_pos": gb_pos, "mask": mask, "per_atlas_pixel_face_id": per_face}
        torch.save(xatlas, cache)
    return coords, colors, vertices, faces, f_normals, xatlas


def main() -> int:
    parser = argparse.ArgumentParser(description="Screen-to-atlas splat baking diagnostic.")
    parser.add_argument(
        "--source-config",
        default="output/10_大狠劲视觉补图/53_纹理重建_SurfaceControlNet45_faceBestBilinearK5_TagDishtowelBasket/"
        "Tag_Dishtowel_Basket_Weave_Red_18_x_26_surface_controlnet45_texture_recon_facebest_bilinear_k5/config.yaml",
    )
    parser.add_argument(
        "--poco-source-run",
        default="output/10_大狠劲视觉补图/53_纹理重建_SurfaceControlNet45_faceBestBilinearK5_TagDishtowelBasket/"
        "Tag_Dishtowel_Basket_Weave_Red_18_x_26_surface_controlnet45_texture_recon_facebest_bilinear_k5",
    )
    parser.add_argument("--gt-mesh", default=f"datasets/google_scanned_objects/meshes/google_scanned_objects/{OBJECT_NAME}/meshes/model.obj")
    parser.add_argument("--pc", default=f"datasets/google_scanned_objects/pc_ply/{OBJECT_NAME}.ply")
    parser.add_argument("--eval-views", default="output/10_大狠劲视觉补图/47_SurfaceControlNet45_directX0_TagDishtowelBasket_t80/views")
    parser.add_argument("--out", default="output/10_大狠劲视觉补图/74_ScreenSplatTextureBake_TagDishtowelBasket")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--geometry", choices=["gt", "poco"], default="gt")
    parser.add_argument("--source-suffix", choices=["target", "inpainted"], default="target")
    parser.add_argument("--splat-radius", type=int, default=1)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for nvdiffrast.")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    glctx = dr.RasterizeCudaContext(device=device)
    cfg = load_cfg(Path(args.source_config))
    cams, base_dirs, eye_positions, up_dirs = create_cameras(cfg.view_num, 1.6, cfg.cam_res, cfg.camera_distribution, device)
    images = load_views(Path(args.eval_views), args.source_suffix, cfg.view_num, cfg.res, device)

    if args.geometry == "gt":
        _coords, _colors, vertices, faces, _f_normals, xatlas = load_gt_geometry(args, cfg, device, glctx)
    else:
        fixed = load_fixed_inputs(Path(args.poco_source_run), device)
        _cfg, _coords, _colors, vertices, faces, _f_normals, xatlas, _camera_info = fixed

    uv_map, hard_mask = make_uv_raster(vertices, faces, xatlas, cams, cfg.res, glctx)
    rows = []
    variants = [
        ("srcFlip_atlasV", True, False),
        ("srcFlip_atlasInvV", True, True),
        ("srcNoFlip_atlasV", False, False),
        ("srcNoFlip_atlasInvV", False, True),
    ]
    for name, source_flip_y, atlas_flip_v in variants:
        root = out_dir / f"{args.geometry}_{args.source_suffix}_{name}"
        root.mkdir(parents=True, exist_ok=True)
        same_rows = []
        for view_idx in range(cfg.view_num):
            atlas, painted = splat_one_view(
                view_idx,
                images,
                uv_map,
                hard_mask,
                xatlas,
                cfg.xatlas_texture_res,
                source_flip_y,
                atlas_flip_v,
                args.splat_radius,
            )
            variant_dir = root / f"single_view_{view_idx:02d}"
            save_variant(atlas, vertices, faces, xatlas, variant_dir)
            render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
            row = metric_same_view(variant_dir / "rendered_albedo" / f"albedo_{view_idx + 1:03d}.png", Path(args.eval_views), view_idx)
            row["painted_ratio"] = float(painted.float().mean().item())
            row["dir"] = str(variant_dir)
            same_rows.append(row)
            print({"variant": name, **row}, flush=True)
        csv_path = root / "single_view_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(same_rows[0].keys()))
            writer.writeheader()
            writer.writerows(same_rows)
        avg_unknown = float(np.mean([r["same_view_unknown"] for r in same_rows]))
        avg_obj = float(np.mean([r["same_view_obj"] for r in same_rows]))
        best = min(same_rows, key=lambda r: r["same_view_unknown"])
        rows.append(
            {
                "variant": f"{args.geometry}_{args.source_suffix}_{name}",
                "avg_same_view_obj": avg_obj,
                "avg_same_view_unknown": avg_unknown,
                "best_view": best["view"],
                "best_same_view_unknown": best["same_view_unknown"],
                "metrics_csv": str(csv_path),
                "best_render_dir": str(Path(best["dir"]) / "rendered_albedo"),
            }
        )

    rows_sorted = sorted(rows, key=lambda r: r["avg_same_view_unknown"])
    with (out_dir / "screen_splat_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_sorted[0].keys()))
        writer.writeheader()
        writer.writerows(rows_sorted)
    make_comparison(
        out_dir,
        Path(args.eval_views),
        [{"label": r["variant"], "render_dir": r["best_render_dir"]} for r in rows_sorted[:4]],
        cfg.view_num,
    )
    (out_dir / "experiment_summary.md").write_text(
        "# Screen Splat Texture Bake\n\n"
        "This tests direct screen-pixel-to-UV splatting as an alternative to atlas-texel projection. "
        "For each source view, visible raster pixels are splatted to xatlas texels through the rasterized UV map, "
        "then the result is rendered from the same camera.\n\n"
        f"- geometry: `{args.geometry}`\n"
        f"- source suffix: `{args.source_suffix}`\n"
        f"- splat radius: `{args.splat_radius}`\n\n"
        "Average same-view metrics:\n\n"
        + "\n".join(
            f"- `{r['variant']}`: obj `{r['avg_same_view_obj']:.6f}`, unknown `{r['avg_same_view_unknown']:.6f}`, "
            f"best view `{r['best_view']}` unknown `{r['best_same_view_unknown']:.6f}`"
            for r in rows_sorted
        )
        + "\n\nArtifacts:\n\n- `screen_splat_comparison.png`\n- `screen_splat_metrics.csv`\n",
        encoding="utf-8",
    )
    print(json.dumps(rows_sorted, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
