#!/usr/bin/env python3
"""Sample denser colored point clouds for the input-density scaling study.

The benchmark input budget is 30k points per object. This script re-samples the same
GT meshes at higher budgets so we can show whether residual texture blur comes from our
fusion or from the input sampling rate. Outputs are `.ply` files laid out like
`datasets/google_scanned_objects/pc_ply` so they drop straight into the recon pipeline.

Analysis only — never use these denser inputs for benchmark numbers.

Colors are looked up here rather than via `SamplePointsTransform`, whose `uvs[:, 1] =
-uvs[:, 1]` flip does not match this GSO export: with the flip a third of the points land
in unused black atlas regions and colors disagree with the shipped 30k clouds by 0.20 mean
absolute error, without it by 0.016 (bilinear noise).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kaolin as kal  # noqa: E402
import nvdiffrast.torch  # noqa: E402
import torch  # noqa: E402

import data.sample_colored_pc_from_mesh as S  # noqa: E402


def sample_colored(mesh_data, num_samples: int):
    d = S.preprocessing_transform(mesh_data, None)
    coords, face_idx, face_uvs = kal.ops.mesh.sample_points(
        d["vertices"], d["faces"], num_samples=num_samples,
        areas=d["face_areas"], face_features=d["face_uvs"],
    )
    coords = coords.squeeze(0)
    uvs = face_uvs.squeeze(0) % 1
    material_idx = d["face_material_idx"][face_idx.squeeze(0)]

    colors = torch.zeros((coords.shape[0], 3))
    grid = uvs * 2 - 1
    for i, material in enumerate(d["materials"]):
        mask = material_idx == i
        if not bool(mask.any()):
            continue
        sampled = torch.nn.functional.grid_sample(
            material, grid[mask].reshape(1, 1, -1, 2),
            mode="bilinear", align_corners=False, padding_mode="border",
        )
        colors[mask] = sampled[0, :, 0, :].permute(1, 0)
    return coords, colors, d


def keep_visible(coords: torch.Tensor, mesh, device) -> torch.Tensor:
    """Drop points hidden from every camera, mirroring the benchmark's 30k clouds."""
    glctx = S.glctx
    cameras = S.cameras
    vertices = mesh["vertices"].to(device)
    if vertices.dim() == 3:
        vertices = vertices.squeeze(0)
    faces = mesh["faces"].to(device)

    pos = torch.zeros((len(cameras), vertices.shape[0], 4), device=device)
    transformed = torch.zeros((len(cameras), coords.shape[0], 3), device=device)
    for i, cam in enumerate(cameras):
        transformed[i] = cam.transform(coords.to(device))
        pos[i] = torch.nn.functional.pad(
            cam.transform(vertices), (0, 1), mode="constant", value=1.0,
        ).contiguous().squeeze(0).float()

    res = cameras[0].height
    rast = nvdiffrast.torch.rasterize(glctx, pos, faces.int(), (res, res), grad_db=False)
    depth = rast[0][..., 2]

    px = (transformed[..., :2] * res / 2 + res / 2).long()
    px = torch.stack((px[..., 1], px[..., 0]), dim=-1).clip(0, res - 1)
    reference = depth[torch.arange(len(cameras), device=device).view(-1, 1), px[..., 0], px[..., 1]]
    return (transformed[..., 2] <= reference).float().max(0)[0].bool()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", nargs="+", required=True)
    parser.add_argument("--point-nums", nargs="+", type=int, default=[500000])
    parser.add_argument("--root-path", default="datasets/google_scanned_objects")
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--out-root", default="datasets/google_scanned_objects/pc_ply_density_fixed")
    parser.add_argument("--oversample", type=float, default=3.0)
    args = parser.parse_args()

    device = S.device
    out_root = Path(args.out_root)
    for name in args.objects:
        mesh_data = S.get_other_mesh_data(args.root_path, name, cls_id=args.cls_id)
        for point_num in args.point_nums:
            coords, colors, d = sample_colored(mesh_data, int(point_num * args.oversample))
            visible = keep_visible(coords, d, device).cpu()
            coords, colors = coords[visible], colors[visible]
            if coords.shape[0] < point_num:
                print(f"{name} @ {point_num}: only {coords.shape[0]} visible points, keeping all")
            else:
                sel = torch.randperm(coords.shape[0])[:point_num]
                coords, colors = coords[sel], colors[sel]

            pc = o3d.geometry.PointCloud()
            pc.points = o3d.utility.Vector3dVector(coords.numpy().astype(np.float64))
            pc.colors = o3d.utility.Vector3dVector(colors.clamp(0, 1).numpy().astype(np.float64))
            dst = out_root / f"pc{point_num}"
            dst.mkdir(parents=True, exist_ok=True)
            o3d.io.write_point_cloud(str(dst / f"{name}.ply"), pc)
            print(
                f"{name} @ {point_num}: {coords.shape[0]} points, "
                f"black={float((colors.max(1).values == 0).float().mean()):.4f}, "
                f"mean color={float(colors.mean()):.3f} -> {dst / f'{name}.ply'}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
