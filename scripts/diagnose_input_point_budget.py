#!/usr/bin/env python3
"""Quantify how much dial-level detail the input point cloud can possibly carry.

Renders the raw colored point cloud into the pipeline's own cameras at several
resolutions and reports, per view, how many input points land inside the object
mask. The ratio of points to covered pixels is the effective sampling limit:
no fusion or sharpening step can recover structure finer than that.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.camera_utils import create_cameras


def render_sparse(coords: torch.Tensor, colors: torch.Tensor, cam, res: int, point_size: int):
    """Scatter points into one view at the given resolution."""
    uv = cam.transform(coords)
    depth = uv[..., 2]
    uv = (uv[..., :2] + 1.0) / 2.0
    px = (uv * res).long()
    px = torch.stack((px[..., 1], px[..., 0]), dim=-1).clip(0, res - 1)

    img = torch.zeros((res, res, 3), device=coords.device)
    hit = torch.zeros((res, res), dtype=torch.bool, device=coords.device)
    order = torch.argsort(depth, descending=True)
    p, c = px[order], colors[order]
    for dy in range(-point_size, point_size + 1):
        for dx in range(-point_size, point_size + 1):
            y = (p[:, 0] + dy).clip(0, res - 1)
            x = (p[:, 1] + dx).clip(0, res - 1)
            img[y, x] = c
            hit[y, x] = True
    return img, hit, px


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pc-file", required=True)
    parser.add_argument("--views", nargs="+", type=int, default=[7])
    parser.add_argument("--resolutions", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--out", default="docs/diagnostics/input_point_budget.png")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    pc = o3d.io.read_point_cloud(args.pc_file)
    coords = torch.tensor(np.asarray(pc.points), device=device).float()
    colors = torch.tensor(np.asarray(pc.colors), device=device).float()
    center = (coords.max(0).values + coords.min(0).values) / 2
    coords = coords - center
    coords = coords / coords.abs().max()

    cams, _, _, _ = create_cameras(
        num_views=args.view_num, distribution="fibonacci_sphere",
        distance=1.6, res=max(args.resolutions), device=device,
    )

    tiles = []
    print(f"points: {coords.shape[0]}")
    for view in args.views:
        for res in args.resolutions:
            img, hit, _ = render_sparse(coords, colors, cams[view], res, point_size=1)
            covered = int(hit.sum())
            print(
                f"view {view:02d} res {res:4d}: covered_px={covered:7d} "
                f"points={coords.shape[0]} pts_per_covered_px={coords.shape[0] / max(covered, 1):.3f}"
            )
            arr = (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            tiles.append((f"v{view:02d} {res}px", Image.fromarray(arr)))

    S = 512
    pad = 8
    out = Image.new("RGB", (len(tiles) * (S + pad) + pad, S + pad * 2), (255, 255, 255))
    for i, (_, im) in enumerate(tiles):
        out.paste(im.resize((S, S), Image.Resampling.NEAREST), (pad + i * (S + pad), pad))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
