"""Shared utilities for the Learned Per-Vertex Confidence Blending module.

This module sits on top of the existing atlas-vs-point-cloud vertex-color
infrastructure (`scripts/make_vertex_color_fusion_root.py`,
`scripts/make_no_gt_vertex_color_router_root.py`) but sinks the existing
*per-object* aggregate statistics down to genuine *per-vertex* local features,
and adds a few new local features (color std, point density, high-frequency
atlas gradient).

Design notes:
- We operate on the *wedge* mesh (position, uv, material) produced by
  `build_wedge_mesh` + `subdivide_midpoint`, i.e. the same vertex set used by
  the 167 atlasBake root. This keeps UV correspondence so we can sample the
  Screen-Splat atlas color *and* an atlas-space gradient map per vertex.
- `pc_nearest_color` and all point-cloud-derived features are computed by
  nearest-neighbor lookup against the raw input point cloud, exactly as in
  `make_no_gt_vertex_color_router_root.compute_object_stats`, but kept at
  full per-vertex resolution instead of being aggregated into object-level
  means/quantiles.
- GT oracle colors are baked from the *native* GSO textured mesh (not from
  the sparse input point cloud) via nearest-point-on-surface + barycentric UV
  interpolation, so the training label is an independent, denser color
  estimate than the PC-nearest candidate itself.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

try:
    import kaolin as kal
except ImportError:  # pragma: no cover - kaolin is required at runtime
    kal = None


# ---------------------------------------------------------------------------
# Wedge mesh construction (position, uv, material) with seam-preserving
# subdivision. Mirrors scripts/make_vertex_color_fusion_root.py so vertex
# ordering/semantics stay compatible with the existing 167/168 pipeline.
# ---------------------------------------------------------------------------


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


def load_wedge_subdivided_mesh(mesh_path: Path, subdivide: int) -> dict:
    mesh = kal.io.obj.import_mesh(str(mesh_path), with_materials=True)
    materials = material_images(mesh)
    vertices, faces, uvs, mat_idx = build_wedge_mesh(mesh)
    vertices, faces, uvs, mat_idx = subdivide_midpoint(vertices, faces, uvs, mat_idx, subdivide)
    return {"vertices": vertices, "faces": faces, "uvs": uvs, "mat_idx": mat_idx, "materials": materials}


# ---------------------------------------------------------------------------
# Atlas-space color / gradient sampling
# ---------------------------------------------------------------------------


def _grid_sample_per_material(
    images: list[np.ndarray],
    uvs: np.ndarray,
    mat_idx: np.ndarray,
    device: torch.device,
    texture_flip_v: bool,
    mode: str = "bilinear",
) -> np.ndarray:
    channels = images[0].shape[-1]
    out = np.zeros((uvs.shape[0], channels), dtype=np.float32)
    for material_i, image in enumerate(images):
        mask = mat_idx == material_i
        if not np.any(mask):
            continue
        tex = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0).to(device)
        grid_np = (np.mod(uvs[mask], 1.0) * 2.0 - 1.0).astype(np.float32)
        if texture_flip_v:
            grid_np[:, 1] *= -1.0
        grid = torch.from_numpy(grid_np).to(device).view(1, 1, -1, 2)
        with torch.no_grad():
            sampled = F.grid_sample(tex, grid, mode=mode, align_corners=False, padding_mode="border")[0, :, 0].permute(1, 0)
        out[mask] = sampled.detach().cpu().numpy()
    return out


def sample_atlas_colors(
    materials: list[np.ndarray],
    uvs: np.ndarray,
    mat_idx: np.ndarray,
    device: torch.device,
    texture_flip_v: bool = True,
) -> np.ndarray:
    colors = _grid_sample_per_material(materials, uvs, mat_idx, device, texture_flip_v, mode="bilinear")
    return np.clip(colors, 0.0, 1.0)


def _sobel_gradient_magnitude(image: np.ndarray) -> np.ndarray:
    """Per-pixel local high-frequency score of an HxWx3 image in [0, 1]."""
    gray = image.mean(axis=-1)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = kx.T
    t = torch.from_numpy(gray).float()[None, None]
    kx_t = torch.from_numpy(kx)[None, None]
    ky_t = torch.from_numpy(ky)[None, None]
    gx = F.conv2d(t, kx_t, padding=1)
    gy = F.conv2d(t, ky_t, padding=1)
    mag = torch.sqrt(gx**2 + gy**2 + 1e-12)[0, 0].numpy()
    return mag.astype(np.float32)[..., None]


def sample_atlas_high_freq_score(
    materials: list[np.ndarray],
    uvs: np.ndarray,
    mat_idx: np.ndarray,
    device: torch.device,
    texture_flip_v: bool = True,
) -> np.ndarray:
    grad_maps = [_sobel_gradient_magnitude(m) for m in materials]
    scores = _grid_sample_per_material(grad_maps, uvs, mat_idx, device, texture_flip_v, mode="bilinear")
    return scores[:, 0]


# ---------------------------------------------------------------------------
# Point-cloud-derived per-vertex local features
# ---------------------------------------------------------------------------


def compute_point_cloud_vertex_features(
    vertices: np.ndarray,
    points: np.ndarray,
    pc_colors: np.ndarray,
    k_neighbors: int = 12,
    density_radius: float | None = None,
) -> dict[str, np.ndarray]:
    tree = cKDTree(points)
    dist1, idx1 = tree.query(vertices, k=1, workers=-1)
    nearest_pc_color = pc_colors[idx1]

    k = min(k_neighbors, points.shape[0])
    dist_k, idx_k = tree.query(vertices, k=k, workers=-1)
    if k == 1:
        dist_k = dist_k[:, None]
        idx_k = idx_k[:, None]
    neighbor_colors = pc_colors[idx_k]
    local_pc_color_std = neighbor_colors.std(axis=1).mean(axis=-1)

    if density_radius is None:
        bbox_diag = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        density_radius = max(bbox_diag * 0.02, 1e-4)
    counts = tree.query_ball_point(vertices, r=density_radius, workers=-1, return_length=True)
    local_point_density = np.asarray(counts, dtype=np.float32)

    return {
        "local_nn_dist": dist1.astype(np.float32),
        "nearest_pc_color": nearest_pc_color.astype(np.float32),
        "local_pc_color_std": local_pc_color_std.astype(np.float32),
        "local_point_density": local_point_density,
        "density_radius": np.float32(density_radius),
    }


# ---------------------------------------------------------------------------
# GT oracle color baking via nearest-point-on-surface + barycentric UV
# ---------------------------------------------------------------------------


def _dense_gt_surface_samples(gt_mesh_path: Path, num_samples: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Densely sample colored points directly from the native GT textured mesh.

    Uses `trimesh.sample.sample_surface`, which only needs per-face area
    weights + random barycentric coordinates (no spatial index / rtree), so
    it avoids the pathological memory blow-up of `mesh.nearest.on_surface`
    on high-poly meshes.
    """
    import trimesh

    scene_or_mesh = trimesh.load(str(gt_mesh_path), process=False, force="mesh")
    if isinstance(scene_or_mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(scene_or_mesh.geometry.values()))
    else:
        mesh = scene_or_mesh

    uv = mesh.visual.uv
    if uv is None:
        raise ValueError(f"GT mesh has no UV coordinates: {gt_mesh_path}")

    rng = np.random.default_rng(seed)
    points, face_index = trimesh.sample.sample_surface(mesh, num_samples, seed=rng)
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[face_index], points)
    face_uv = uv[mesh.faces[face_index]]
    query_uv = np.einsum("ij,ijk->ik", bary, face_uv).astype(np.float32)

    image = mesh.visual.material.image
    tex = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tex_t = torch.from_numpy(tex).permute(2, 0, 1).unsqueeze(0)
    grid_np = (np.mod(query_uv, 1.0) * 2.0 - 1.0).astype(np.float32)
    grid_np[:, 1] *= -1.0
    grid = torch.from_numpy(grid_np).view(1, 1, -1, 2)
    with torch.no_grad():
        sampled = F.grid_sample(tex_t, grid, mode="bilinear", align_corners=False, padding_mode="border")[0, :, 0].permute(1, 0)
    colors = np.clip(sampled.numpy(), 0.0, 1.0)
    return np.asarray(points, dtype=np.float32), colors


def bake_gt_vertex_colors(vertices: np.ndarray, gt_mesh_path: Path, num_samples: int = 200_000) -> np.ndarray:
    """Bake native GSO textured-mesh colors onto arbitrary 3D query points.

    Densely (and independently of the sparse input point cloud) samples the
    GT mesh surface + texture, then assigns each query vertex the color of
    its nearest dense GT sample. This is independent of the input point
    cloud used elsewhere as a fusion candidate, so it is a fair oracle label
    source (no leakage from the PC-nearest branch into the training target).
    """
    gt_points, gt_colors = _dense_gt_surface_samples(gt_mesh_path, num_samples)
    _, idx = cKDTree(gt_points).query(vertices, k=1, workers=-1)
    return gt_colors[idx].astype(np.float32)


# ---------------------------------------------------------------------------
# Oracle alpha construction
# ---------------------------------------------------------------------------


def oracle_alpha_from_colors(
    screen_color: np.ndarray,
    pc_color: np.ndarray,
    gt_color: np.ndarray,
) -> np.ndarray:
    """Closed-form optimal per-vertex interpolation coefficient.

    final = alpha * screen + (1 - alpha) * pc; minimizes ||final - gt||^2
    per vertex (averaged over RGB channels), clipped to [0, 1].
    """
    diff_sp = screen_color - pc_color
    diff_gp = gt_color - pc_color
    denom = np.sum(diff_sp * diff_sp, axis=-1)
    numer = np.sum(diff_gp * diff_sp, axis=-1)
    alpha = np.where(denom > 1e-8, numer / np.clip(denom, 1e-8, None), 0.0)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)
