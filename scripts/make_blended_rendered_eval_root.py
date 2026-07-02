#!/usr/bin/env python3
"""Blend two rendered_imgs roots for fast no-target alpha screening."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def blend_image(base_path: Path, update_path: Path, out_path: Path, alpha: float) -> None:
    base_rgba = np.asarray(Image.open(base_path).convert("RGBA"), dtype=np.float32)
    update_rgba = np.asarray(Image.open(update_path).convert("RGBA"), dtype=np.float32)
    base = base_rgba[..., :3]
    update = update_rgba[..., :3]
    if base.shape != update.shape:
        raise ValueError(f"shape mismatch for {base_path}: {base.shape} vs {update.shape}")
    mixed = np.clip(base * (1.0 - alpha) + update * alpha, 0.0, 255.0)
    rgba = np.concatenate([mixed, base_rgba[..., 3:4]], axis=-1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgba + 0.5).astype(np.uint8)).save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-rendered-root", required=True)
    parser.add_argument("--update-rendered-root", required=True)
    parser.add_argument("--out-rendered-root", required=True)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--alpha-json", default=None, help="predictions.json with name/pred_alpha rows.")
    args = parser.parse_args()

    if (args.alpha is None) == (args.alpha_json is None):
        raise ValueError("Exactly one of --alpha or --alpha-json is required")
    alpha = None
    alpha_map = None
    if args.alpha_json:
        data = json.loads(Path(args.alpha_json).read_text(encoding="utf-8"))
        alpha_map = {row["name"]: float(row["pred_alpha"]) for row in data["predictions"]}
    else:
        alpha = float(args.alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("--alpha must be in [0, 1]")

    base_root = Path(args.base_rendered_root)
    update_root = Path(args.update_rendered_root)
    out_root = Path(args.out_rendered_root)
    if out_root.exists():
        shutil.rmtree(out_root)

    count = 0
    for base_path in sorted(base_root.rglob("*.png")):
        rel = base_path.relative_to(base_root)
        update_path = update_root / rel
        if not update_path.exists():
            raise FileNotFoundError(update_path)
        if alpha_map is not None:
            if len(rel.parts) < 3:
                raise ValueError(f"Cannot infer object name from {rel}")
            object_name = rel.parts[1]
            alpha_here = alpha_map[object_name]
        else:
            alpha_here = alpha
        blend_image(base_path, update_path, out_root / rel, alpha_here)
        count += 1
    label = f"alpha_json={args.alpha_json}" if alpha_map is not None else f"alpha={alpha}"
    print(f"{out_root} {label} images={count}")


if __name__ == "__main__":
    main()
