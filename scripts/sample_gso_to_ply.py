#!/usr/bin/env python3
"""
Sample colored point clouds from downloaded Google Scanned Objects meshes.

This is a lightweight alternative to data/sample_colored_pc_from_mesh.py for
newer Kaolin versions where OBJ material metadata changed. It reads OBJ UVs
with trimesh, samples points on the mesh surface, samples the texture image,
and writes PointDreamer-ready PLY files with x/y/z/red/green/blue fields.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from plyfile import PlyData, PlyElement


DEFAULT_ROOT = "datasets/google_scanned_objects/meshes/google_scanned_objects"
DEFAULT_OUT = "datasets/google_scanned_objects/pc_ply"


def find_mesh_file(model_dir: Path) -> Path | None:
    candidates = [
        model_dir / "models" / "model_normalized.obj",
        model_dir / "models" / f"{model_dir.name}.obj",
        model_dir / "meshes" / "model.obj",
        model_dir / "Scan" / "Scan.obj",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    objs = sorted(model_dir.glob("**/*.obj"))
    return objs[0] if objs else None


def sample_barycentric(count: int, rng: np.random.Generator) -> np.ndarray:
    r1 = rng.random(count)
    r2 = rng.random(count)
    sqrt_r1 = np.sqrt(r1)
    return np.column_stack((1.0 - sqrt_r1, sqrt_r1 * (1.0 - r2), sqrt_r1 * r2))


def bilinear_texture_sample(image: Image.Image, uv: np.ndarray) -> np.ndarray:
    tex = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width = tex.shape[:2]

    uv = uv % 1.0
    x = uv[:, 0] * (width - 1)
    y = (1.0 - uv[:, 1]) * (height - 1)

    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)

    wx = (x - x0)[:, None]
    wy = (y - y0)[:, None]

    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]

    colors = (
        c00 * (1.0 - wx) * (1.0 - wy)
        + c10 * wx * (1.0 - wy)
        + c01 * (1.0 - wx) * wy
        + c11 * wx * wy
    )
    return np.clip(np.rint(colors), 0, 255).astype(np.uint8)


def save_colored_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.empty(
        points.shape[0],
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertices["x"] = points[:, 0].astype("f4")
    vertices["y"] = points[:, 1].astype("f4")
    vertices["z"] = points[:, 2].astype("f4")
    vertices["red"] = colors[:, 0]
    vertices["green"] = colors[:, 1]
    vertices["blue"] = colors[:, 2]
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(path)


def sample_one(mesh_file: Path, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.load(mesh_file, force="mesh", process=False)
    if mesh.faces is None or len(mesh.faces) == 0:
        raise ValueError(f"mesh has no faces: {mesh_file}")
    if not hasattr(mesh.visual, "uv") or mesh.visual.uv is None:
        raise ValueError(f"mesh has no UVs: {mesh_file}")
    if not hasattr(mesh.visual, "material") or getattr(mesh.visual.material, "image", None) is None:
        raise ValueError(f"mesh has no texture image: {mesh_file}")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    face_vertices = vertices[faces]
    face_uvs = np.asarray(mesh.visual.uv, dtype=np.float64)[faces]

    areas = trimesh.triangles.area(face_vertices)
    valid = areas > 0
    if not np.any(valid):
        raise ValueError(f"mesh has no non-degenerate faces: {mesh_file}")

    face_vertices = face_vertices[valid]
    face_uvs = face_uvs[valid]
    weights = areas[valid] / areas[valid].sum()

    face_ids = rng.choice(len(face_vertices), size=count, replace=True, p=weights)
    bary = sample_barycentric(count, rng)

    points = (face_vertices[face_ids] * bary[:, :, None]).sum(axis=1)
    uvs = (face_uvs[face_ids] * bary[:, :, None]).sum(axis=1)
    colors = bilinear_texture_sample(mesh.visual.material.image, uvs)
    return points.astype(np.float32), colors


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample GSO meshes to PointDreamer-ready colored PLY files.")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--points", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", action="append", default=[], help="Only process this model name. Can be repeated.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    rng = np.random.default_rng(args.seed)

    model_dirs = [root / name for name in args.name] if args.name else sorted(p for p in root.iterdir() if p.is_dir())
    model_dirs = [p for p in model_dirs if not p.name.startswith(".")]

    ok = 0
    for idx, model_dir in enumerate(model_dirs, 1):
        ply_path = out / f"{model_dir.name}.ply"
        if ply_path.exists() and not args.force:
            print(f"[{idx}/{len(model_dirs)}] skip existing {ply_path}")
            ok += 1
            continue

        mesh_file = find_mesh_file(model_dir)
        if mesh_file is None:
            print(f"[{idx}/{len(model_dirs)}] missing OBJ: {model_dir}")
            continue

        print(f"[{idx}/{len(model_dirs)}] sampling {mesh_file}")
        try:
            points, colors = sample_one(mesh_file, args.points, rng)
            save_colored_ply(ply_path, points, colors)
            print(f"  saved {ply_path}")
            ok += 1
        except Exception as exc:
            print(f"  failed: {exc}")

    print(f"done: {ok}/{len(model_dirs)} PLY files ready in {out}")
    return 0 if ok == len(model_dirs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
