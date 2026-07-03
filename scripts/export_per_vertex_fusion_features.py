#!/usr/bin/env python3
"""Export per-vertex local features + oracle fusion-alpha labels for the
Learned Per-Vertex Confidence Blending module.

For every object this produces one .npz with, per wedge-subdivided vertex:
  - screen_splat_color   (from the Screen-Splat atlas, sampled at vertex UV)
  - pc_nearest_color     (nearest input point-cloud color)
  - gt_color             (baked from the native GSO textured mesh; train-only)
  - oracle_alpha         (closed-form optimal blend coefficient; train-only)
  - local_nn_dist, local_atlas_pc_diff, local_pc_color_std,
    local_point_density, local_high_freq_score   (inference-time features)

GT color / oracle alpha are only ever used for building training labels;
the no-GT features are what a trained gate would see at inference time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointdreamer.vertex_fusion_features import (  # noqa: E402
    bake_gt_vertex_colors,
    compute_point_cloud_vertex_features,
    load_wedge_subdivided_mesh,
    oracle_alpha_from_colors,
    sample_atlas_colors,
    sample_atlas_high_freq_score,
)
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-mesh-root", required=True, help="Textured Screen-Splat mesh root (meshes/google_scanned_objects/*/models/model_normalized.obj).")
    parser.add_argument("--batch-root", required=True, help="Batch recon root with <object>_<suffix>/input_pc.ply.")
    parser.add_argument("--gt-mesh-root", default="datasets/google_scanned_objects/meshes/google_scanned_objects")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--subdivide-midpoint", type=int, default=2)
    parser.add_argument("--k-neighbors", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-gt", action="store_true", help="Skip GT baking/oracle alpha (inference-only feature export).")
    args = parser.parse_args()

    screen_mesh_root = Path(args.screen_mesh_root)
    batch_root = Path(args.batch_root)
    gt_mesh_root = Path(args.gt_mesh_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    manifest = []
    objects = list_objects(screen_mesh_root, args.objects)
    for oi, name in enumerate(objects):
        mesh_path = screen_mesh_root / "meshes" / "google_scanned_objects" / name / "models" / "model_normalized.obj"
        wedge = load_wedge_subdivided_mesh(mesh_path, args.subdivide_midpoint)
        vertices, uvs, mat_idx, materials = wedge["vertices"], wedge["uvs"], wedge["mat_idx"], wedge["materials"]

        screen_color = sample_atlas_colors(materials, uvs, mat_idx, device, texture_flip_v=True)
        high_freq = sample_atlas_high_freq_score(materials, uvs, mat_idx, device, texture_flip_v=True)

        run = find_run(batch_root, name)
        if run is None:
            raise FileNotFoundError(f"No batch run for {name} under {batch_root}")
        points, pc_colors = read_ply_xyzrgb(str(run / "input_pc.ply"))
        points = points.astype(np.float32)
        pc_colors = pc_colors.astype(np.float32)
        if pc_colors.max() > 1.0:
            pc_colors = pc_colors / 255.0
        pc_feats = compute_point_cloud_vertex_features(vertices, points, pc_colors, k_neighbors=args.k_neighbors)
        pc_color = pc_feats["nearest_pc_color"]
        local_atlas_pc_diff = np.mean(np.abs(screen_color - pc_color), axis=-1).astype(np.float32)

        data = {
            "vertices": vertices,
            "faces": wedge["faces"],
            "screen_splat_color": screen_color.astype(np.float32),
            "pc_nearest_color": pc_color.astype(np.float32),
            "local_nn_dist": pc_feats["local_nn_dist"],
            "local_pc_color_std": pc_feats["local_pc_color_std"],
            "local_point_density": pc_feats["local_point_density"],
            "local_high_freq_score": high_freq.astype(np.float32),
            "local_atlas_pc_diff": local_atlas_pc_diff,
        }

        gt_ok = False
        if not args.skip_gt:
            gt_mesh_path = gt_mesh_root / name / "meshes" / "model.obj"
            if gt_mesh_path.exists():
                gt_color = bake_gt_vertex_colors(vertices, gt_mesh_path)
                oracle_alpha = oracle_alpha_from_colors(screen_color, pc_color, gt_color)
                data["gt_color"] = gt_color.astype(np.float32)
                data["oracle_alpha"] = oracle_alpha
                gt_ok = True
            else:
                print(f"[warn] missing GT mesh for {name}: {gt_mesh_path}")

        out_path = out_root / f"{name}.npz"
        np.savez_compressed(out_path, **data)
        row = {
            "object": name,
            "num_vertices": int(vertices.shape[0]),
            "gt_baked": gt_ok,
            "mean_local_atlas_pc_diff": float(local_atlas_pc_diff.mean()),
            "mean_oracle_alpha": float(data["oracle_alpha"].mean()) if gt_ok else None,
        }
        manifest.append(row)
        print(f"[{oi + 1}/{len(objects)}] {row}", flush=True)

    (out_root / "export_manifest.json").write_text(json.dumps({"args": vars(args), "objects": manifest}, indent=2), encoding="utf-8")
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
