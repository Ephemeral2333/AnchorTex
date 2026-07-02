#!/usr/bin/env python3
"""Add filtered atlas-bake color residuals onto the crack-free PC vertex-color mesh."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def list_objects(root: Path, names: list[str] | None) -> list[str]:
    cls_root = root / "meshes" / "google_scanned_objects"
    objects = sorted(p.name for p in cls_root.iterdir() if p.is_dir())
    if names:
        keep = set(names)
        objects = [o for o in objects if o in keep]
    return objects


def read_colored_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    colors: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                vertices.append([float(x) for x in parts[1:4]])
                if len(parts) >= 7:
                    colors.append([float(x) for x in parts[4:7]])
                else:
                    colors.append([0.5, 0.5, 0.5])
            elif line.startswith("f "):
                tri = []
                for token in line.split()[1:4]:
                    tri.append(int(token.split("/")[0]) - 1)
                faces.append(tri)
    return (
        np.asarray(vertices, dtype=np.float32),
        np.asarray(colors, dtype=np.float32),
        np.asarray(faces, dtype=np.int64),
    )


def write_colored_obj(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for v, c in zip(vertices, colors):
            f.write(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f} {c[0]:.7f} {c[1]:.7f} {c[2]:.7f}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


def luminance(colors: np.ndarray) -> np.ndarray:
    return 0.2126 * colors[:, 0] + 0.7152 * colors[:, 1] + 0.0722 * colors[:, 2]


def safe_residual_mask(
    pc_colors: np.ndarray,
    atlas_colors: np.ndarray,
    nn_dist: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    pc_lum = luminance(pc_colors)
    atlas_lum = luminance(atlas_colors)
    diff = np.mean(np.abs(atlas_colors - pc_colors), axis=1)
    max_channel_drop = np.max(pc_colors - atlas_colors, axis=1)

    mask = np.ones(pc_colors.shape[0], dtype=bool)
    mask &= nn_dist <= args.max_nn_dist
    mask &= diff <= args.max_mean_abs_diff
    mask &= max_channel_drop <= args.max_channel_drop

    # The common black-crack failure mode is a dark atlas sample landing on an otherwise light PC surface.
    dark_on_light = (atlas_lum < args.dark_atlas_lum) & (pc_lum > args.light_pc_lum)
    mask &= ~dark_on_light
    return mask


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pc-root", required=True)
    parser.add_argument("--atlas-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--max-nn-dist", type=float, default=0.010)
    parser.add_argument("--max-mean-abs-diff", type=float, default=0.18)
    parser.add_argument("--max-channel-drop", type=float, default=0.35)
    parser.add_argument("--dark-atlas-lum", type=float, default=0.18)
    parser.add_argument("--light-pc-lum", type=float, default=0.45)
    args = parser.parse_args()

    pc_root = Path(args.pc_root)
    atlas_root = Path(args.atlas_root)
    out_root = Path(args.out_root)
    rows = []
    for object_name in list_objects(pc_root, args.objects):
        pc_path = pc_root / "meshes" / "google_scanned_objects" / object_name / "models" / "model_normalized.obj"
        atlas_path = atlas_root / "meshes" / "google_scanned_objects" / object_name / "models" / "model_normalized.obj"
        pc_vertices, pc_colors, pc_faces = read_colored_obj(pc_path)
        atlas_vertices, atlas_colors, _ = read_colored_obj(atlas_path)

        dist, idx = cKDTree(atlas_vertices).query(pc_vertices, k=1, workers=-1)
        transferred_atlas = atlas_colors[idx]
        mask = safe_residual_mask(pc_colors, transferred_atlas, dist, args)
        blended = pc_colors.copy()
        blended[mask] = pc_colors[mask] + args.alpha * (transferred_atlas[mask] - pc_colors[mask])
        blended = np.clip(blended, 0.0, 1.0)

        out_obj = out_root / "meshes" / "google_scanned_objects" / object_name / "models" / "model_normalized.obj"
        write_colored_obj(pc_vertices, pc_faces, blended, out_obj)

        per_vertex_diff = np.mean(np.abs(transferred_atlas - pc_colors), axis=1)
        row = {
            "object": object_name,
            "vertices": int(pc_vertices.shape[0]),
            "accepted_ratio": float(mask.mean()),
            "mean_nn_dist": float(np.mean(dist)),
            "p95_nn_dist": float(np.quantile(dist, 0.95)),
            "mean_pc_atlas_diff": float(per_vertex_diff.mean()),
            "accepted_mean_diff": float(per_vertex_diff[mask].mean()) if np.any(mask) else 0.0,
            "rejected_dark_on_light_ratio": float(
                (((luminance(transferred_atlas) < args.dark_atlas_lum) & (luminance(pc_colors) > args.light_pc_lum))).mean()
            ),
        }
        rows.append(row)
        print(row, flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    summary = {"args": vars(args), "objects": rows}
    (out_root / "pc_atlas_residual_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_root / "pc_atlas_residual_stats.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "object",
            "vertices",
            "accepted_ratio",
            "mean_nn_dist",
            "p95_nn_dist",
            "mean_pc_atlas_diff",
            "accepted_mean_diff",
            "rejected_dark_on_light_ratio",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
