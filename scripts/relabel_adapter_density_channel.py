#!/usr/bin/env python3
"""T3: rewrite the redundant surface_confidence channel in adapter NPZ buffers.

Old channel was a copy of visibility. New channel is local known-pixel density
estimated from ``known_mask`` (soft disk count), which approximates input-point
density without needing the original point cloud.

Usage:
  python scripts/relabel_adapter_density_channel.py \\
      --roots datasets/surface_texture_adapter --ball-radius 3 --inplace
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np


def known_density(known_mask: np.ndarray, ball_radius: float = 3.0) -> np.ndarray:
    """known_mask: [V,1,H,W] or [V,H,W] float/bool → density [V,1,H,W] in [0,1]."""
    if known_mask.ndim == 3:
        known_mask = known_mask[:, None]
    v, _, h, w = known_mask.shape
    known = (known_mask > 0.5).astype(np.float32)
    radius = max(int(math.ceil(ball_radius)), 1)
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    disk = (yy ** 2 + xx ** 2) <= ball_radius ** 2
    kernel = np.exp(-(yy[disk] ** 2 + xx[disk] ** 2) / (2.0 * max(ball_radius, 1.0) ** 2)).astype(np.float32)
    # Separable-ish splat via scipy if available; else conv2d-like loop.
    out = np.zeros_like(known)
    ys = yy[disk]
    xs = xx[disk]
    for vi in range(v):
        canvas = np.zeros((h, w), dtype=np.float32)
        rows, cols = np.where(known[vi, 0] > 0.5)
        for dy, dx, kw in zip(ys, xs, kernel):
            rr = np.clip(rows + int(dy), 0, h - 1)
            cc = np.clip(cols + int(dx), 0, w - 1)
            np.add.at(canvas, (rr, cc), kw)
        scale = np.quantile(canvas, 0.95) if canvas.max() > 0 else 1.0
        scale = max(float(scale), 1e-4)
        out[vi, 0] = np.clip(canvas / scale, 0, 1)
    return out


def process(path: Path, ball_radius: float, inplace: bool) -> None:
    data = dict(np.load(path))
    if "known_mask" not in data:
        raise KeyError(f"{path} missing known_mask")
    dens = known_density(data["known_mask"], ball_radius=ball_radius)
    data["surface_confidence"] = dens.astype(np.float32)
    data["surface_confidence_is_density"] = np.array([1], dtype=np.int32)
    out = path if inplace else path.with_name(path.stem + "_density.npz")
    np.savez_compressed(out, **data)
    print(f"wrote {out}  density mean={dens.mean():.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--ball-radius", type=float, default=3.0)
    ap.add_argument("--inplace", action="store_true")
    args = ap.parse_args()
    paths = []
    for root in args.roots:
        p = Path(root)
        if p.is_file():
            paths.append(p)
        else:
            paths.extend(sorted(p.glob("**/adapter_training_buffers.npz")))
    if not paths:
        raise SystemExit("no adapter_training_buffers.npz found")
    for path in paths:
        process(path, args.ball_radius, args.inplace)


if __name__ == "__main__":
    main()
