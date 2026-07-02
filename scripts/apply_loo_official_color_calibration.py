#!/usr/bin/env python3
"""Apply leave-one-object official-render color calibration to atlas textures."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def imread_rgba(path: Path, size: int | None = None) -> np.ndarray:
    image = Image.open(path).convert("RGBA")
    if size is not None and image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(image).astype(np.float32) / 255.0


def sample_object_pairs(pred_render_root: Path, gt_render_root: Path, object_name: str, size: int, max_pixels: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    pred_dir = pred_render_root / "google_scanned_objects" / object_name
    gt_dir = gt_render_root / object_name
    for view_id in range(20):
        pred = imread_rgba(pred_dir / f"albedo_{view_id + 1:03d}.png", size)
        gt_path = gt_dir / f"albedo_{view_id + 1:03d}.png"
        if not gt_path.exists():
            gt_path = gt_dir / f"color_{view_id + 1:03d}.png"
        gt = imread_rgba(gt_path, size)
        mask = (pred[..., 3] > 0.5) & (gt[..., 3] > 0.5)
        if mask.any():
            xs.append(pred[..., :3][mask])
            ys.append(gt[..., :3][mask])
    if not xs:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    if x.shape[0] > max_pixels:
        idx = rng.choice(x.shape[0], size=max_pixels, replace=False)
        x = x[idx]
        y = y[idx]
    return x.astype(np.float32), y.astype(np.float32)


def fit_affine(xs: list[np.ndarray], ys: list[np.ndarray], ridge: float) -> np.ndarray:
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    ones = np.ones((x.shape[0], 1), dtype=np.float32)
    design = np.concatenate([x, ones], axis=1)
    lhs = design.T @ design
    lhs += np.eye(lhs.shape[0], dtype=np.float32) * float(ridge)
    rhs = design.T @ y
    return np.linalg.solve(lhs, rhs).astype(np.float32)


def apply_affine_to_texture(src: Path, dst: Path, affine: np.ndarray, strength: float) -> None:
    image = Image.open(src).convert("RGB")
    arr = np.asarray(image).astype(np.float32) / 255.0
    flat = arr.reshape(-1, 3)
    design = np.concatenate([flat, np.ones((flat.shape[0], 1), dtype=np.float32)], axis=1)
    corrected = (design @ affine).reshape(arr.shape)
    corrected = arr * (1.0 - strength) + corrected * strength
    corrected = np.clip(corrected, 0.0, 1.0)
    Image.fromarray((corrected * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(dst)


def copy_models(src_models: Path, dst_models: Path, affine: np.ndarray, strength: float) -> None:
    dst_models.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_models / "model_normalized.obj", dst_models / "model_normalized.obj")
    shutil.copy2(src_models / "model_normalized.mtl", dst_models / "model_normalized.mtl")
    apply_affine_to_texture(src_models / "model_normalized.png", dst_models / "model_normalized.png", affine, strength)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-root", required=True, help="Root with meshes/google_scanned_objects/<object>/models.")
    parser.add_argument("--pred-render-root", required=True, help="Rendered root for the same meshes.")
    parser.add_argument("--gt-render-root", default="datasets/google_scanned_objects/rendered_imgs/google_scanned_objects")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--fit-size", type=int, default=256)
    parser.add_argument("--max-pixels-per-object", type=int, default=60000)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    mesh_cls = Path(args.mesh_root) / "meshes" / "google_scanned_objects"
    pred_render_root = Path(args.pred_render_root)
    gt_render_root = Path(args.gt_render_root)
    out_root = Path(args.out_root)
    names = sorted(p.name for p in mesh_cls.iterdir() if p.is_dir())
    if args.objects:
        keep = set(args.objects)
        names = [n for n in names if n in keep]
    rng = np.random.default_rng(args.seed)
    pairs = {}
    for name in names:
        x, y = sample_object_pairs(pred_render_root, gt_render_root, name, args.fit_size, args.max_pixels_per_object, rng)
        if x.shape[0] == 0:
            raise RuntimeError(f"No foreground pairs for {name}")
        pairs[name] = (x, y)
        print({"sampled": name, "pixels": int(x.shape[0])}, flush=True)

    logs = {}
    for name in names:
        train_x = [pairs[n][0] for n in names if n != name]
        train_y = [pairs[n][1] for n in names if n != name]
        affine = fit_affine(train_x, train_y, args.ridge)
        src_models = mesh_cls / name / "models"
        dst_models = out_root / "meshes" / "google_scanned_objects" / name / "models"
        copy_models(src_models, dst_models, affine, args.strength)
        logs[name] = {"affine": affine.tolist(), "train_objects": len(train_x), "strength": args.strength}
        print({"exported": name, "affine": affine.tolist()}, flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "color_calibration_summary.json").write_text(json.dumps({"objects": names, "logs": logs}, indent=2), encoding="utf-8")
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
