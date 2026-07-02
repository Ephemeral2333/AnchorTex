#!/usr/bin/env python3
"""Route atlas-bake vs point-cloud vertex-color experts using no-GT statistics."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.other_utils import read_ply_xyzrgb  # noqa: E402


def find_run(batch_root: Path, object_name: str) -> Path | None:
    matches = [p for p in batch_root.iterdir() if p.is_dir() and p.name.startswith(f"{object_name}_")]
    if not matches:
        return None
    matches.sort(key=lambda p: len(p.name))
    return matches[0]


def list_objects(mesh_root: Path, names: list[str] | None) -> list[str]:
    cls_root = mesh_root / "meshes" / "google_scanned_objects"
    objects = sorted(p.name for p in cls_root.iterdir() if p.is_dir())
    if names:
        keep = set(names)
        objects = [o for o in objects if o in keep]
    return objects


def read_obj_vertices_and_colors(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    colors: list[list[float]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("v "):
                continue
            parts = line.split()
            vertices.append([float(x) for x in parts[1:4]])
            if len(parts) >= 7:
                colors.append([float(x) for x in parts[4:7]])
            else:
                colors.append([0.5, 0.5, 0.5])
    return np.asarray(vertices, dtype=np.float32), np.asarray(colors, dtype=np.float32)


def compute_object_stats(atlas_root: Path, batch_root: Path, object_name: str) -> dict[str, float]:
    obj_path = atlas_root / "meshes" / "google_scanned_objects" / object_name / "models" / "model_normalized.obj"
    vertices, atlas_colors = read_obj_vertices_and_colors(obj_path)
    run = find_run(batch_root, object_name)
    if run is None:
        raise FileNotFoundError(f"Cannot find input point cloud for {object_name} in {batch_root}")
    points, pc_colors = read_ply_xyzrgb(str(run / "input_pc.ply"))
    points = points.astype(np.float32)
    pc_colors = pc_colors.astype(np.float32)
    if pc_colors.max() > 1.0:
        pc_colors = pc_colors / 255.0
    dist, idx = cKDTree(points).query(vertices, k=1, workers=-1)
    nearest_pc = pc_colors[idx]
    per_vertex_diff = np.mean(np.abs(atlas_colors - nearest_pc), axis=1)
    pc_std = float(pc_colors.std(axis=0).mean())
    atlas_std = float(atlas_colors.std(axis=0).mean())
    return {
        "mean_diff": float(per_vertex_diff.mean()),
        "p50_diff": float(np.quantile(per_vertex_diff, 0.50)),
        "p90_diff": float(np.quantile(per_vertex_diff, 0.90)),
        "pc_std": pc_std,
        "atlas_std": atlas_std,
        "std_gap": atlas_std - pc_std,
        "mean_nn_dist": float(np.mean(dist)),
    }


def choose_pc(stats: dict[str, float], args: argparse.Namespace) -> bool:
    if stats["pc_std"] < args.pc_std_min or stats["pc_std"] > args.pc_std_max:
        return False
    if stats["atlas_std"] < args.atlas_std_min or stats["atlas_std"] > args.atlas_std_max:
        return False
    if stats["std_gap"] < args.min_std_gap:
        return False
    if stats["mean_diff"] > args.max_mean_diff:
        return False
    if stats["p50_diff"] > args.max_p50_diff:
        return False
    if stats["mean_nn_dist"] > args.max_mean_nn_dist:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", required=True, help="No-target atlas-bake vertex-color root.")
    parser.add_argument("--pc-root", required=True, help="Point-cloud nearest-color vertex-color expert root.")
    parser.add_argument("--batch-root", default="output/10_大狠劲视觉补图/163_SurfaceWriteGateFull54Official/screen_splat_full54_288_writegate_s1200_size256_dual_bce100")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--pc-std-min", type=float, default=0.04)
    parser.add_argument("--pc-std-max", type=float, default=0.09)
    parser.add_argument("--atlas-std-min", type=float, default=0.08)
    parser.add_argument("--atlas-std-max", type=float, default=0.16)
    parser.add_argument("--min-std-gap", type=float, default=0.035)
    parser.add_argument("--max-mean-diff", type=float, default=0.085)
    parser.add_argument("--max-p50-diff", type=float, default=0.025)
    parser.add_argument("--max-mean-nn-dist", type=float, default=0.0053)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    atlas_root = Path(args.atlas_root)
    pc_root = Path(args.pc_root)
    batch_root = Path(args.batch_root)
    out_root = Path(args.out_root)

    rows = []
    for object_name in list_objects(atlas_root, args.objects):
        stats = compute_object_stats(atlas_root, batch_root, object_name)
        selected_label = "pcNearest_sub2_a100" if choose_pc(stats, args) else "atlasBake_sub2_a000"
        row = {"object": object_name, "selected_label": selected_label, **stats}
        rows.append(row)
        print(row, flush=True)

    if not args.dry_run:
        out_cls_root = out_root / "meshes" / "google_scanned_objects"
        if out_cls_root.exists():
            shutil.rmtree(out_cls_root)
        out_cls_root.mkdir(parents=True, exist_ok=True)
        for row in rows:
            src_root = pc_root if row["selected_label"] == "pcNearest_sub2_a100" else atlas_root
            src = src_root / "meshes" / "google_scanned_objects" / str(row["object"])
            dst = out_cls_root / str(row["object"])
            shutil.copytree(src, dst)

    out_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "args": vars(args),
        "counts": {
            "atlasBake_sub2_a000": sum(r["selected_label"] == "atlasBake_sub2_a000" for r in rows),
            "pcNearest_sub2_a100": sum(r["selected_label"] == "pcNearest_sub2_a100" for r in rows),
        },
        "objects": rows,
    }
    (out_root / "no_gt_vertex_color_router_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_root / "no_gt_vertex_color_router_stats.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "object",
            "selected_label",
            "mean_diff",
            "p50_diff",
            "p90_diff",
            "pc_std",
            "atlas_std",
            "std_gap",
            "mean_nn_dist",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
