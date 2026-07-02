#!/usr/bin/env python3
"""Bake textured meshes and point-cloud colors into per-vertex-color OBJ roots."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import kaolin as kal
import numpy as np
import torch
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


def material_images(mesh) -> list[np.ndarray]:
    mats: list[np.ndarray] = []
    for material in mesh.materials:
        if "map_Kd" in material:
            arr = material["map_Kd"]
            if torch.is_tensor(arr):
                arr = arr.detach().cpu().numpy()
            arr = np.asarray(arr, dtype=np.float32)
            if arr.max() > 1.0:
                arr = arr / 255.0
        else:
            kd = material.get("Kd", torch.ones(3))
            if torch.is_tensor(kd):
                kd = kd.detach().cpu().numpy()
            arr = np.asarray(kd, dtype=np.float32).reshape(1, 1, 3)
        mats.append(np.clip(arr[..., :3], 0.0, 1.0))
    if not mats:
        mats.append(np.ones((1, 1, 3), dtype=np.float32))
    return mats


def face_material_indices(mesh, face_count: int) -> np.ndarray:
    if hasattr(mesh, "material_assignments"):
        return mesh.material_assignments.detach().cpu().numpy().astype(np.int64)
    if hasattr(mesh, "materials_order") and mesh.materials_order is not None:
        order = mesh.materials_order.detach().cpu().numpy().astype(np.int64)
        out = np.zeros(face_count, dtype=np.int64)
        for row_i, (mat_i, start_i) in enumerate(order):
            end_i = int(order[row_i + 1, 1]) if row_i + 1 < len(order) else face_count
            out[int(start_i) : end_i] = int(mat_i)
        return out
    return np.zeros(face_count, dtype=np.int64)


def build_wedge_mesh(mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vertices = mesh.vertices.detach().cpu().numpy().astype(np.float32)
    faces = mesh.faces.detach().cpu().numpy().astype(np.int64)
    uvs = mesh.uvs.detach().cpu().numpy().astype(np.float32) if hasattr(mesh, "uvs") and mesh.uvs is not None else None
    if uvs is None or uvs.size == 0:
        uvs = np.zeros((1, 2), dtype=np.float32)
    face_uvs = mesh.face_uvs_idx.detach().cpu().numpy().astype(np.int64)
    face_mats = face_material_indices(mesh, faces.shape[0])

    wedge_index: dict[tuple[int, int, int], int] = {}
    wedge_vertices: list[np.ndarray] = []
    wedge_uvs: list[np.ndarray] = []
    wedge_mats: list[int] = []
    wedge_faces: list[list[int]] = []
    for face_i, (tri, uv_tri) in enumerate(zip(faces, face_uvs)):
        mat_i = int(face_mats[face_i])
        out_tri: list[int] = []
        for vi, uvi in zip(tri, uv_tri):
            vi_i = int(vi)
            uvi_i = int(uvi) if int(uvi) >= 0 else 0
            key = (vi_i, uvi_i, mat_i)
            if key not in wedge_index:
                wedge_index[key] = len(wedge_vertices)
                wedge_vertices.append(vertices[vi_i])
                wedge_uvs.append(uvs[uvi_i])
                wedge_mats.append(mat_i)
            out_tri.append(wedge_index[key])
        wedge_faces.append(out_tri)
    return (
        np.asarray(wedge_vertices, dtype=np.float32),
        np.asarray(wedge_faces, dtype=np.int64),
        np.asarray(wedge_uvs, dtype=np.float32),
        np.asarray(wedge_mats, dtype=np.int64),
    )


def subdivide_midpoint(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    mat_idx: np.ndarray,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    for _ in range(iterations):
        vertex_list = [v for v in vertices]
        uv_list = [uv for uv in uvs]
        mat_list = [int(m) for m in mat_idx]
        edge_cache: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in edge_cache:
                return edge_cache[key]
            if mat_list[a] != mat_list[b]:
                key = (a, b)
                if key in edge_cache:
                    return edge_cache[key]
            idx = len(vertex_list)
            vertex_list.append((vertices[a] + vertices[b]) * 0.5)
            uv_list.append((uvs[a] + uvs[b]) * 0.5)
            mat_list.append(mat_list[a])
            edge_cache[key] = idx
            return idx

        new_faces: list[list[int]] = []
        for a, b, c in faces:
            ab = midpoint(int(a), int(b))
            bc = midpoint(int(b), int(c))
            ca = midpoint(int(c), int(a))
            new_faces.extend([[int(a), ab, ca], [ab, int(b), bc], [ca, bc, int(c)], [ab, bc, ca]])
        vertices = np.asarray(vertex_list, dtype=np.float32)
        uvs = np.asarray(uv_list, dtype=np.float32)
        mat_idx = np.asarray(mat_list, dtype=np.int64)
        faces = np.asarray(new_faces, dtype=np.int64)
    return vertices, faces, uvs, mat_idx


def sample_atlas_colors(
    materials: list[np.ndarray],
    uvs: np.ndarray,
    mat_idx: np.ndarray,
    device: torch.device,
    texture_flip_v: bool,
) -> np.ndarray:
    colors = np.zeros((uvs.shape[0], 3), dtype=np.float32)
    for material_i, material in enumerate(materials):
        mask = mat_idx == material_i
        if not np.any(mask):
            continue
        tex = torch.from_numpy(material).float().permute(2, 0, 1).unsqueeze(0).to(device)
        grid_np = (np.mod(uvs[mask], 1.0) * 2.0 - 1.0).astype(np.float32)
        if texture_flip_v:
            grid_np[:, 1] *= -1.0
        grid = torch.from_numpy(grid_np).to(device).view(1, 1, -1, 2)
        with torch.no_grad():
            sampled = torch.nn.functional.grid_sample(
                tex,
                grid,
                mode="bilinear",
                align_corners=False,
                padding_mode="border",
            )[0, :, 0].permute(1, 0)
        colors[mask] = sampled.detach().cpu().numpy()
    return np.clip(colors, 0.0, 1.0)


def load_alpha_map(path: Path | None, default_alpha: float) -> dict[str, float]:
    if path is None:
        return {}
    out: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("object_name") or row.get("object") or row.get("name")
            alpha = row.get("alpha") or row.get("pc_alpha")
            if name is not None and alpha is not None:
                out[name] = float(alpha)
    return out


def pc_path_for_object(object_name: str, batch_root: Path, dataset_pc_root: Path, source: str) -> Path:
    if source == "dataset_pc":
        return dataset_pc_root / f"{object_name}.ply"
    run = find_run(batch_root, object_name)
    if run is None:
        raise FileNotFoundError(f"Cannot find batch run for {object_name} in {batch_root}")
    return run / "input_pc.ply"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-root", required=True, help="Textured mesh root with meshes/google_scanned_objects/*/models/model_normalized.obj")
    parser.add_argument("--batch-root", default="output/10_大狠劲视觉补图/163_SurfaceWriteGateFull54Official/screen_splat_full54_288_writegate_s1200_size256_dual_bce100")
    parser.add_argument("--dataset-pc-root", default="datasets/google_scanned_objects/pc_ply")
    parser.add_argument("--pc-source", choices=["batch_input", "dataset_pc"], default="batch_input")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--subdivide-midpoint", type=int, default=2)
    parser.add_argument("--pc-alpha", type=float, default=0.0, help="0 means atlas-only; 1 means nearest input point-cloud color.")
    parser.add_argument("--alpha-map-csv", default=None, help="Optional CSV with object_name/object/name and alpha columns.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-texture-flip-v", action="store_true")
    args = parser.parse_args()

    mesh_root = Path(args.mesh_root)
    out_root = Path(args.out_root)
    batch_root = Path(args.batch_root)
    dataset_pc_root = Path(args.dataset_pc_root)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    alpha_map = load_alpha_map(Path(args.alpha_map_csv) if args.alpha_map_csv else None, args.pc_alpha)

    logs = []
    for name in list_objects(mesh_root, args.objects):
        alpha = float(alpha_map.get(name, args.pc_alpha))
        mesh_path = mesh_root / "meshes" / "google_scanned_objects" / name / "models" / "model_normalized.obj"
        mesh = kal.io.obj.import_mesh(str(mesh_path), with_materials=True)
        materials = material_images(mesh)
        vertices, faces, uvs, mat_idx = build_wedge_mesh(mesh)
        vertices, faces, uvs, mat_idx = subdivide_midpoint(vertices, faces, uvs, mat_idx, args.subdivide_midpoint)
        atlas_colors = sample_atlas_colors(materials, uvs, mat_idx, device, texture_flip_v=not args.no_texture_flip_v)

        mean_nn_dist = None
        if alpha > 0.0:
            pc_path = pc_path_for_object(name, batch_root, dataset_pc_root, args.pc_source)
            points, pc_colors = read_ply_xyzrgb(str(pc_path))
            points = points.astype(np.float32)
            pc_colors = pc_colors.astype(np.float32)
            if pc_colors.max() > 1.0:
                pc_colors = pc_colors / 255.0
            dist, idx = cKDTree(points).query(vertices, k=1, workers=-1)
            pc_vertex_colors = pc_colors[idx]
            colors = (1.0 - alpha) * atlas_colors + alpha * pc_vertex_colors
            mean_nn_dist = float(np.mean(dist))
        else:
            colors = atlas_colors

        out_obj = out_root / "meshes" / "google_scanned_objects" / name / "models" / "model_normalized.obj"
        write_obj_with_vertex_colors(vertices, faces, np.clip(colors, 0.0, 1.0), out_obj)
        row = {
            "object": name,
            "alpha": alpha,
            "vertices": int(vertices.shape[0]),
            "faces": int(faces.shape[0]),
            "mean_nn_dist": mean_nn_dist,
        }
        logs.append(row)
        print(row, flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "vertex_color_fusion_summary.json").write_text(
        json.dumps({"args": vars(args), "objects": logs}, indent=2),
        encoding="utf-8",
    )
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
