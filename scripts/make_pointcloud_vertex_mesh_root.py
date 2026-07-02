#!/usr/bin/env python3
"""Build official-eval roots from colored input point clouds."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def find_run(batch_root: Path, object_name: str) -> Path | None:
    matches = [p for p in batch_root.iterdir() if p.is_dir() and p.name.startswith(f"{object_name}_")]
    if not matches:
        return None
    matches.sort(key=lambda p: len(p.name))
    return matches[0]


def list_objects(batch_root: Path, names: list[str] | None) -> list[str]:
    objects = []
    requested = set(names) if names else None
    for run in sorted(batch_root.iterdir()):
        if not run.is_dir() or not (run / "input_pc.ply").exists():
            continue
        name = run.name
        for suffix in [
            "_screen_splat_full54_288_writegate_s1200_size256_dual_bce100",
            "_screen_splat_full54_1024",
        ]:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        if requested is None or name in requested:
            objects.append(name)
    return sorted(set(objects))


def clean_mesh(mesh: o3d.geometry.TriangleMesh, pcd: o3d.geometry.PointCloud) -> o3d.geometry.TriangleMesh:
    bbox = pcd.get_axis_aligned_bounding_box()
    extent = bbox.get_extent()
    bbox = o3d.geometry.AxisAlignedBoundingBox(bbox.min_bound - extent * 0.03, bbox.max_bound + extent * 0.03)
    mesh = mesh.crop(bbox)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()
    return mesh


def make_mesh(pcd: o3d.geometry.PointCloud, args: argparse.Namespace) -> o3d.geometry.TriangleMesh:
    pcd = pcd.voxel_down_sample(args.voxel_size) if args.voxel_size > 0 else pcd
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=args.normal_radius, max_nn=args.normal_max_nn))
    if args.orient_normals:
        pcd.orient_normals_consistent_tangent_plane(args.orient_k)
    if args.method == "poisson":
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=args.poisson_depth, width=0, scale=args.poisson_scale)
        if args.density_quantile > 0:
            densities_np = np.asarray(densities)
            keep = densities_np >= np.quantile(densities_np, args.density_quantile)
            mesh.remove_vertices_by_mask(~keep)
        mesh = clean_mesh(mesh, pcd)
    elif args.method == "ball_pivot":
        distances = np.asarray(pcd.compute_nearest_neighbor_distance())
        radius = float(np.median(distances) * args.ball_radius_scale)
        radii = o3d.utility.DoubleVector([radius, radius * 2.0, radius * 4.0])
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, radii)
        mesh = clean_mesh(mesh, pcd)
    else:
        raise ValueError(args.method)
    if args.simplify_target > 0 and len(mesh.triangles) > args.simplify_target:
        mesh = mesh.simplify_quadric_decimation(args.simplify_target)
        mesh.compute_vertex_normals()
    return mesh


def write_obj_with_vertex_colors(mesh: o3d.geometry.TriangleMesh, path: Path) -> None:
    vertices = np.asarray(mesh.vertices)
    colors = np.asarray(mesh.vertex_colors)
    triangles = np.asarray(mesh.triangles)
    if colors.shape[0] != vertices.shape[0]:
        colors = np.full_like(vertices, 0.5)
    with path.open("w", encoding="utf-8") as f:
        for v, c in zip(vertices, colors):
            f.write(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f} {c[0]:.7f} {c[1]:.7f} {c[2]:.7f}\n")
        for tri in triangles:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", default="output/10_大狠劲视觉补图/163_SurfaceWriteGateFull54Official/screen_splat_full54_288_writegate_s1200_size256_dual_bce100")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--method", choices=["poisson", "ball_pivot"], default="poisson")
    parser.add_argument("--voxel-size", type=float, default=0.0)
    parser.add_argument("--normal-radius", type=float, default=0.08)
    parser.add_argument("--normal-max-nn", type=int, default=48)
    parser.add_argument("--orient-normals", action="store_true")
    parser.add_argument("--orient-k", type=int, default=32)
    parser.add_argument("--poisson-depth", type=int, default=8)
    parser.add_argument("--poisson-scale", type=float, default=1.05)
    parser.add_argument("--density-quantile", type=float, default=0.02)
    parser.add_argument("--ball-radius-scale", type=float, default=2.0)
    parser.add_argument("--simplify-target", type=int, default=180000)
    args = parser.parse_args()

    batch_root = Path(args.batch_root)
    out_root = Path(args.out_root)
    names = list_objects(batch_root, args.objects)
    logs = []
    for name in names:
        run = find_run(batch_root, name)
        if run is None:
            raise FileNotFoundError(name)
        pcd = o3d.io.read_point_cloud(str(run / "input_pc.ply"))
        mesh = make_mesh(pcd, args)
        dst = out_root / "meshes" / "google_scanned_objects" / name / "models"
        dst.mkdir(parents=True, exist_ok=True)
        write_obj_with_vertex_colors(mesh, dst / "model_normalized.obj")
        shutil.copy2(run / "input_pc.ply", out_root / "meshes" / "google_scanned_objects" / name / "input_pc.ply")
        row = {"object": name, "vertices": len(mesh.vertices), "faces": len(mesh.triangles), "method": args.method}
        logs.append(row)
        print(row, flush=True)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "pointcloud_vertex_mesh_summary.json").write_text(json.dumps({"args": vars(args), "objects": logs}, indent=2), encoding="utf-8")
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
