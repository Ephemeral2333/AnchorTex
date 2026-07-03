#!/usr/bin/env python3
"""Apply learned per-vertex alpha predictions to build the final fused mesh root.

final_color(v) = alpha(v) * screen_splat_color(v) + (1 - alpha(v)) * pc_nearest_color(v)

Reads the per-vertex feature .npz (for vertices/faces/screen/pc colors) and the
k-fold predicted-alpha .npz (from scripts/train_vertex_fusion_gate.py) for each
object, and writes a standard vertex-colored OBJ eval root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def write_obj_with_vertex_colors(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for v, c in zip(vertices, colors):
            f.write(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f} {c[0]:.7f} {c[1]:.7f} {c[2]:.7f}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", required=True, help="Per-vertex feature .npz root (export_per_vertex_fusion_features.py output).")
    parser.add_argument("--alpha-root", required=True, help="predicted_alpha/ dir from train_vertex_fusion_gate.py.")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--constant-alpha", type=float, default=None, help="Debug/ablation: ignore learned alpha, use a fixed scalar for every vertex.")
    args = parser.parse_args()

    features_root = Path(args.features_root)
    alpha_root = Path(args.alpha_root)
    out_root = Path(args.out_root)

    npz_files = sorted(features_root.glob("*.npz"))
    if args.objects:
        keep = set(args.objects)
        npz_files = [p for p in npz_files if p.stem in keep]

    logs = []
    for feat_path in npz_files:
        name = feat_path.stem
        alpha_path = alpha_root / f"{name}.npz"
        if not alpha_path.exists():
            print(f"[skip] no alpha prediction for {name}")
            continue
        d = np.load(feat_path)
        vertices, faces = d["vertices"], d["faces"]
        screen_color, pc_color = d["screen_splat_color"], d["pc_nearest_color"]
        if args.constant_alpha is not None:
            alpha = np.full((vertices.shape[0],), args.constant_alpha, dtype=np.float32)
        else:
            alpha = np.load(alpha_path)["alpha"]
        colors = alpha[:, None] * screen_color + (1 - alpha[:, None]) * pc_color
        colors = np.clip(colors, 0.0, 1.0)

        out_obj = out_root / "meshes" / args.cls_id / name / "models" / "model_normalized.obj"
        write_obj_with_vertex_colors(vertices, faces, colors, out_obj)
        row = {"object": name, "vertices": int(vertices.shape[0]), "mean_alpha": float(alpha.mean())}
        logs.append(row)
        print(row, flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "vertex_fusion_gate_root_summary.json").write_text(json.dumps({"args": vars(args), "objects": logs}, indent=2), encoding="utf-8")
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
