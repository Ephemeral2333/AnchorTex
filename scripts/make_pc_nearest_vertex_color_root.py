#!/usr/bin/env python3
"""Color existing meshes with nearest colored input point cloud samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import kaolin as kal
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.other_utils import read_ply_xyzrgb  # noqa: E402


def write_obj_with_vertex_colors(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for v, c in zip(vertices, colors):
            f.write(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f} {c[0]:.7f} {c[1]:.7f} {c[2]:.7f}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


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
    parser.add_argument("--mesh-root", required=True, help="Root with meshes/google_scanned_objects/<object>/models/model_normalized.obj")
    parser.add_argument("--batch-root", default="output/10_大狠劲视觉补图/163_SurfaceWriteGateFull54Official/screen_splat_full54_288_writegate_s1200_size256_dual_bce100")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--subdivide-midpoint", type=int, default=0)
    parser.add_argument("--blend-texture-vertex-color", type=float, default=0.0, help="Reserved; nearest point color is used when 0.")
    args = parser.parse_args()

    mesh_root = Path(args.mesh_root)
    batch_root = Path(args.batch_root)
    out_root = Path(args.out_root)
    logs = []
    for name in list_objects(mesh_root, args.objects):
        run = find_run(batch_root, name)
        if run is None:
            raise FileNotFoundError(name)
        mesh_path = mesh_root / "meshes" / "google_scanned_objects" / name / "models" / "model_normalized.obj"
        mesh = kal.io.obj.import_mesh(str(mesh_path), with_materials=False)
        vertices = mesh.vertices.detach().cpu().numpy().astype(np.float32)
        faces = mesh.faces.detach().cpu().numpy().astype(np.int64)
        if args.subdivide_midpoint > 0:
            o3d_mesh = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(vertices.astype(np.float64)),
                o3d.utility.Vector3iVector(faces.astype(np.int32)),
            )
            o3d_mesh = o3d_mesh.subdivide_midpoint(number_of_iterations=args.subdivide_midpoint)
            vertices = np.asarray(o3d_mesh.vertices).astype(np.float32)
            faces = np.asarray(o3d_mesh.triangles).astype(np.int64)
        points, colors = read_ply_xyzrgb(str(run / "input_pc.ply"))
        points = points.astype(np.float32)
        colors = colors.astype(np.float32)
        if colors.max() > 1.0:
            colors = colors / 255.0
        tree = cKDTree(points)
        dist, idx = tree.query(vertices, k=1, workers=-1)
        vertex_colors = colors[idx]
        out_obj = out_root / "meshes" / "google_scanned_objects" / name / "models" / "model_normalized.obj"
        write_obj_with_vertex_colors(vertices, faces, vertex_colors, out_obj)
        row = {"object": name, "vertices": int(vertices.shape[0]), "faces": int(faces.shape[0]), "mean_nn_dist": float(np.mean(dist))}
        logs.append(row)
        print(row, flush=True)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "pc_nearest_vertex_color_summary.json").write_text(json.dumps({"args": vars(args), "objects": logs}, indent=2), encoding="utf-8")
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
