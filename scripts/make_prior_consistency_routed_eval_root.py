#!/usr/bin/env python3
"""Build an official eval root with no-target prior-consistency routing."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0 > 0.5


def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return 0.0
    return float(values[mask].mean())


def prior_delta(view_dir: Path, view_num: int) -> float:
    vals = []
    for idx in range(view_num):
        base = load_rgb(view_dir / f"{idx}_base.png")
        update = load_rgb(view_dir / f"{idx}_inpainted.png")
        c_prior = load_rgb(view_dir / f"{idx}_c_prior.png")
        mask = load_mask(view_dir / f"{idx}_mask.png")
        base_dist = np.abs(base - c_prior).mean(axis=-1)
        update_dist = np.abs(update - c_prior).mean(axis=-1)
        vals.append(masked_mean(update_dist - base_dist, mask))
    return float(np.mean(vals))


def copy_models(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["model_normalized.obj", "model_normalized.mtl", "model_normalized.png"]:
        shutil.copy2(src / name, dst / name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entries-csv", required=True, help="CSV with object_name,views,baseline_models,update_models.")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--view-num", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)
    rows = []
    with Path(args.entries_csv).open() as f:
        for row in csv.DictReader(f):
            name = row["object_name"]
            delta = prior_delta(Path(row["views"]), args.view_num)
            accept = delta <= args.threshold
            src = Path(row["update_models"] if accept else row["baseline_models"])
            dst = out_root / "meshes" / "google_scanned_objects" / name / "models"
            copy_models(src, dst)
            rows.append(
                {
                    "object_name": name,
                    "prior_delta": delta,
                    "threshold": args.threshold,
                    "decision": "update" if accept else "baseline",
                    "selected_models": str(src),
                }
            )
    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / "prior_consistency_routing.json").open("w") as f:
        json.dump(rows, f, indent=2)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
