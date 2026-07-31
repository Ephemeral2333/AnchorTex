#!/usr/bin/env python3
"""Bake vertex-colored OBJs (e.g. 182 eval meshes) into UV-textured meshes for viewing.

The official 182 eval root stores vertex colors only (no UVs). Paper figures are
albedo renders of those meshes. This script UV-unwraps each mesh with xatlas and
bakes the per-vertex RGB into a texture atlas so CloudCompare / MeshLab can open
obj+mtl+png that matches the figure appearance (same colors, texture form).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import PIL.Image
import torch
import nvdiffrast.torch as dr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointdreamer.pc_aligned_fusion_data import read_colored_obj  # noqa: E402
from pointdreamer.screen_splat_surface import nearest_fill  # noqa: E402
from models.get3d.get3d_utils.utils_3d import savemeshtes2  # noqa: E402


def bake_one(
    src_obj: Path,
    out_dir: Path,
    glctx,
    device: torch.device,
    tex_res: int,
) -> None:
    import xatlas

    vertices_np, colors_np, faces_np = read_colored_obj(src_obj)
    vertices = torch.from_numpy(vertices_np).float().to(device)
    colors = torch.from_numpy(colors_np).float().to(device)
    faces = torch.from_numpy(faces_np).long().to(device)

    vmapping, indices, uvs_np = xatlas.parametrize(vertices_np, faces_np)
    # UV-space vertices carry colors from the original vertices they map to.
    colors_uv = colors[torch.from_numpy(vmapping.astype(np.int64)).to(device)]
    uvs = torch.from_numpy(uvs_np.astype(np.float32)).to(device)
    mesh_tex_idx = torch.from_numpy(indices.astype(np.int64)).to(device)

    uv_clip = uvs[None] * 2.0 - 1.0
    uv_clip4 = torch.cat(
        (uv_clip, torch.zeros_like(uv_clip[..., :1]), torch.ones_like(uv_clip[..., :1])),
        dim=-1,
    )
    rast, _ = dr.rasterize(glctx, uv_clip4, mesh_tex_idx.int(), (tex_res, tex_res))
    atlas, _ = dr.interpolate(colors_uv[None, ...], rast, mesh_tex_idx.int())
    atlas = atlas[0].clamp(0, 1)
    valid = rast[0, ..., 3] > 0
    atlas = nearest_fill(atlas, valid, valid)

    out_models = out_dir / "models"
    out_models.mkdir(parents=True, exist_ok=True)
    savemeshtes2(
        vertices_np,
        uvs_np.astype(np.float32),
        faces_np,
        indices.astype(np.int64),
        str(out_models / "model_normalized.obj"),
    )
    img = (atlas.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    # CloudCompare-friendly orientation (same as PointDreamer models/).
    PIL.Image.fromarray(np.ascontiguousarray(img[::-1, :, :]), "RGB").save(
        out_models / "model_normalized.png"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src-root",
        default=(
            "output/10_大狠劲视觉补图/182_SyncRouterLocalRefineFull54/"
            "full54_auto_local_refine_v1/meshes"
        ),
    )
    parser.add_argument(
        "--out-root",
        default=(
            "output/10_大狠劲视觉补图/182_SyncRouterLocalRefineFull54/"
            "viewer_textured_from_182"
        ),
    )
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--tex-res", type=int, default=1024)
    parser.add_argument(
        "--objects",
        nargs="*",
        default=[
            "Crosley_Alarm_Clock_Vintage_Metal",
            "Tag_Dishtowel_18_x_26",
            "Threshold_Porcelain_Teapot_White",
        ],
    )
    parser.add_argument("--all", action="store_true", help="Bake every object under src-root.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    src_cls = Path(args.src_root) / args.cls_id
    out_root = Path(args.out_root)
    if args.all:
        objects = sorted(p.name for p in src_cls.iterdir() if p.is_dir())
    else:
        objects = list(args.objects)

    device = torch.device(args.device)
    try:
        glctx = dr.RasterizeCudaContext(device=device)
    except Exception:
        glctx = dr.RasterizeGLContext(False, device=device)

    for i, name in enumerate(objects):
        src = src_cls / name / "models" / "model_normalized.obj"
        if not src.is_file():
            print(f"[skip] missing {src}", flush=True)
            continue
        dst = out_root / args.cls_id / name
        print(f"[{i+1}/{len(objects)}] bake {name} -> {dst}", flush=True)
        bake_one(src, dst, glctx, device, args.tex_res)

    print(f"[done] textured viewer meshes under {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
