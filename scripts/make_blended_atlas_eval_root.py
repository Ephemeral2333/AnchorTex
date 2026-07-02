#!/usr/bin/env python3
"""Create an official eval root by blending update atlases into a baseline root."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


CLS_ID = "google_scanned_objects"


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(path)


def blend_atlas(base_path: Path, update_path: Path, out_path: Path, alpha: float) -> None:
    base = load_rgb(base_path)
    update = load_rgb(update_path)
    if base.shape != update.shape:
        raise ValueError(f"atlas shape mismatch for {base_path}: {base.shape} vs {update.shape}")
    save_rgb(out_path, base * (1.0 - alpha) + update * alpha)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", required=True, help="Official eval root used for geometry and baseline atlas.")
    parser.add_argument("--update-root", required=True, help="Official eval root providing update atlases.")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--alpha-json", default=None, help="predictions.json with name/pred_alpha rows.")
    args = parser.parse_args()

    if (args.alpha is None) == (args.alpha_json is None):
        raise ValueError("Exactly one of --alpha or --alpha-json is required")
    alpha_map = None
    if args.alpha_json:
        data = json.loads(Path(args.alpha_json).read_text(encoding="utf-8"))
        alpha_map = {row["name"]: float(row["pred_alpha"]) for row in data["predictions"]}
    else:
        alpha = float(args.alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("--alpha must be in [0, 1]")

    baseline_root = Path(args.baseline_root)
    update_root = Path(args.update_root)
    out_root = Path(args.out_root)
    if out_root.exists():
        shutil.rmtree(out_root)

    rows = []
    baseline_meshes = baseline_root / "meshes" / CLS_ID
    update_meshes = update_root / "meshes" / CLS_ID
    for obj_dir in sorted(p for p in baseline_meshes.iterdir() if p.is_dir()):
        name = obj_dir.name
        src_models = obj_dir / "models"
        update_models = update_meshes / name / "models"
        dst_models = out_root / "meshes" / CLS_ID / name / "models"
        dst_models.mkdir(parents=True, exist_ok=True)
        for file_name in ["model_normalized.obj", "model_normalized.mtl"]:
            shutil.copy2(src_models / file_name, dst_models / file_name)
        alpha_here = alpha_map[name] if alpha_map is not None else alpha
        blend_atlas(
            src_models / "model_normalized.png",
            update_models / "model_normalized.png",
            dst_models / "model_normalized.png",
            alpha_here,
        )
        rows.append({"object": name, "alpha": alpha_here})

    manifest = {
        "baseline_root": str(baseline_root),
        "update_root": str(update_root),
        "alpha": None if alpha_map is not None else alpha,
        "alpha_json": args.alpha_json,
        "objects": rows,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "blended_atlas_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"out_root": str(out_root), "alpha_json": args.alpha_json, "objects": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
