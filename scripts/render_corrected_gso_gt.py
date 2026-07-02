#!/usr/bin/env python3
"""Render GSO GT images with an explicit texture V convention."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nvdiffrast
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.camera_utils import create_cameras, render_textured_mesh


def is_complete(obj_dir: Path, view_num: int) -> bool:
    return all((obj_dir / f"albedo_{idx:03d}.png").exists() for idx in range(1, view_num + 1))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-root", default="datasets/google_scanned_objects/meshes/google_scanned_objects")
    parser.add_argument("--out-root", default="datasets/google_scanned_objects/rendered_imgs_vflip_false")
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--objects", nargs="+", default=None)
    parser.add_argument("--view-num", type=int, default=20)
    parser.add_argument("--res", type=int, default=1024)
    parser.add_argument("--distance", type=float, default=1.6)
    parser.add_argument("--texture-flip-v", action="store_true", help="Use legacy flipped-V texture sampling. Default is corrected no-flip.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    mesh_root = Path(args.mesh_root)
    out_root = Path(args.out_root) / args.cls_id
    names = sorted(args.objects) if args.objects else sorted(p.name for p in mesh_root.iterdir() if p.is_dir())

    device = torch.device("cuda")
    try:
        glctx = nvdiffrast.torch.RasterizeGLContext(False, device=device)
    except Exception:
        glctx = nvdiffrast.torch.RasterizeCudaContext(device=device)

    cameras, _, _, _ = create_cameras(
        num_views=args.view_num,
        distance=args.distance,
        res=args.res,
        device=device,
        distribution="self_defined",
    )

    out_root.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(names):
        mesh_file = mesh_root / name / "meshes" / "model.obj"
        save_dir = out_root / name
        if not mesh_file.exists():
            print(f"[skip] missing mesh: {mesh_file}")
            continue
        if save_dir.exists() and is_complete(save_dir, args.view_num) and not args.overwrite:
            print(f"[skip] complete {index + 1}/{len(names)} {name}")
            continue
        print(
            f"[render] {index + 1}/{len(names)} {name} "
            f"texture_flip_v={args.texture_flip_v} -> {save_dir}"
        )
        render_textured_mesh(
            str(mesh_file),
            cameras,
            device,
            str(save_dir),
            save=True,
            glctx=glctx,
            texture_flip_v=args.texture_flip_v,
        )
    print(f"[done] rendered root: {out_root.parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
