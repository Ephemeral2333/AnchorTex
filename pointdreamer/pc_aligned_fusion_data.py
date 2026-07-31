#!/usr/bin/env python3
"""Transfer 176 feature-mesh fields onto 166 PC-geometry vertices via NN."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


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


def load_router_base_labels(stats_csv: Path) -> dict[str, str]:
    rows = list(csv.DictReader(stats_csv.open(encoding="utf-8")))
    return {r["object"]: r["selected_label"] for r in rows}


def link_or_copy_tree(src: Path, dst: Path) -> None:
    import os
    import shutil

    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.relpath(src.resolve(), dst.parent.resolve()), dst)


def pc_obj_path(pc_root: Path, name: str, cls_id: str = "google_scanned_objects") -> Path:
    return pc_root / "meshes" / cls_id / name / "models" / "model_normalized.obj"


def transfer_features_to_pc(
    features_root: Path,
    pc_root: Path,
    name: str,
    cache_root: Path | None = None,
    cls_id: str = "google_scanned_objects",
) -> dict[str, np.ndarray]:
    """Return PC-aligned arrays; optionally cache as NPZ."""
    if cache_root is not None:
        cache_path = cache_root / f"{name}.npz"
        if cache_path.is_file():
            d = np.load(cache_path)
            return {k: d[k] for k in d.files}

    feat = np.load(features_root / f"{name}.npz")
    pc_vertices, pc_colors, pc_faces = read_colored_obj(pc_obj_path(pc_root, name, cls_id))
    dist, idx = cKDTree(feat["vertices"]).query(pc_vertices, k=1, workers=-1)
    idx = idx.astype(np.int64)
    out = {
        "vertices": pc_vertices,
        "faces": pc_faces,
        "pc_nearest_color": pc_colors.astype(np.float32),
        "screen_splat_color": feat["screen_splat_color"][idx].astype(np.float32),
        "gt_color": feat["gt_color"][idx].astype(np.float32),
        "local_high_freq_score": feat["local_high_freq_score"][idx].astype(np.float32),
        "local_atlas_pc_diff": feat["local_atlas_pc_diff"][idx].astype(np.float32),
        "local_nn_dist": feat["local_nn_dist"][idx].astype(np.float32),
        "local_pc_color_std": feat["local_pc_color_std"][idx].astype(np.float32),
        "local_point_density": feat["local_point_density"][idx].astype(np.float32),
        "feat_nn_dist": dist.astype(np.float32),
        "feat_nn_index": idx,
    }
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_root / f"{name}.npz", **out)
    return out


def build_vertex_adjacency(faces: np.ndarray, n_vertices: int) -> list[list[int]]:
    adj: list[set[int]] = [set() for _ in range(n_vertices)]
    for a, b, c in faces:
        adj[a].add(int(b))
        adj[a].add(int(c))
        adj[b].add(int(a))
        adj[b].add(int(c))
        adj[c].add(int(a))
        adj[c].add(int(b))
    return [sorted(s) for s in adj]


def connected_components_on_mask(mask: np.ndarray, adj: list[list[int]]) -> list[np.ndarray]:
    """Return list of vertex-index arrays for each CC inside mask."""
    n = mask.shape[0]
    visited = np.zeros(n, dtype=bool)
    comps: list[np.ndarray] = []
    for seed in np.flatnonzero(mask):
        if visited[seed]:
            continue
        stack = [int(seed)]
        visited[seed] = True
        members = [int(seed)]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if mask[v] and not visited[v]:
                    visited[v] = True
                    stack.append(v)
                    members.append(v)
        comps.append(np.asarray(members, dtype=np.int64))
    return comps


def assemble_172_style_root(
    out_root: Path,
    base_labels: dict[str, str],
    objects: list[str],
    pc_root: Path,
    router_root: Path,
    write_mesh_fn,
    cls_id: str = "google_scanned_objects",
) -> list[dict]:
    """For screen288: symlink meshes+renders from router_root; else write via callback."""
    logs = []
    for name in objects:
        label = base_labels.get(name, "pcExpert")
        mesh_dst = out_root / "meshes" / cls_id / name
        render_dst = out_root / "rendered_imgs" / cls_id / name
        if label == "screen288":
            link_or_copy_tree(router_root / "meshes" / cls_id / name, mesh_dst)
            src_r = router_root / "rendered_imgs" / cls_id / name
            if src_r.exists():
                link_or_copy_tree(src_r, render_dst)
            logs.append({"object": name, "base": "screen288", "action": "symlink_172"})
        else:
            row = write_mesh_fn(name)
            row = dict(row)
            row["object"] = name
            row["base"] = "pcExpert"
            row.setdefault("action", "write_blend")
            logs.append(row)
            # drop stale renders so caller re-renders, unless writer already linked 172 renders
            if row.get("action") in {"symlink_172_pc", "keep_renders"}:
                continue
            if render_dst.exists() or render_dst.is_symlink():
                if render_dst.is_symlink():
                    render_dst.unlink()
                elif render_dst.is_dir():
                    import shutil

                    shutil.rmtree(render_dst)
    return logs


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
