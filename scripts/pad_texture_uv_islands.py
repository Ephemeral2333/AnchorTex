#!/usr/bin/env python3
"""Pad texture colors outside UV islands to avoid black bilinear bleed."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(np.uint8)


def save_rgb(path: Path, image: np.ndarray) -> None:
    Image.fromarray(np.ascontiguousarray(image.astype(np.uint8)), "RGB").save(path)


def choose_alpha_for_texture(texture: np.ndarray, atlas_rgba: np.ndarray) -> np.ndarray:
    atlas_rgb = atlas_rgba[..., :3]
    alpha = atlas_rgba[..., 3] > 0
    same = np.mean(np.abs(texture.astype(np.float32) - atlas_rgb.astype(np.float32)))
    flipped_rgb = np.flipud(atlas_rgb)
    flipped = np.mean(np.abs(texture.astype(np.float32) - flipped_rgb.astype(np.float32)))
    return alpha if same <= flipped else np.flipud(alpha)


def pad_texture(texture: np.ndarray, valid: np.ndarray, radius: int = 0) -> np.ndarray:
    if not valid.any():
        return texture
    dist, nearest = ndimage.distance_transform_edt(~valid, return_indices=True)
    padded = texture.copy()
    nearest_rgb = texture[nearest[0], nearest[1]]
    if radius > 0:
        fill = (~valid) & (dist <= radius)
    else:
        fill = ~valid
    padded[fill] = nearest_rgb[fill]
    return padded


def backup_once(path: Path, suffix: str) -> None:
    backup = path.with_name(path.stem + suffix + path.suffix)
    if not backup.exists():
        backup.write_bytes(path.read_bytes())


def restore_backup(texture_path: Path, suffix: str) -> bool:
    backup = texture_path.with_name(texture_path.stem + suffix + texture_path.suffix)
    if backup.exists():
        shutil.copy2(backup, texture_path)
        return True
    return False


def repair_texture(
    texture_path: Path,
    atlas_rgba: np.ndarray,
    backup_suffix: str,
    radius: int,
    restore: bool,
) -> bool:
    if not texture_path.exists():
        return False
    if restore:
        restore_backup(texture_path, backup_suffix)
    texture = load_rgb(texture_path)
    valid = choose_alpha_for_texture(texture, atlas_rgba)
    repaired = pad_texture(texture, valid, radius=radius)
    backup_once(texture_path, backup_suffix)
    save_rgb(texture_path, repaired)
    return True


def repair_run(run_dir: Path, backup_suffix: str, radius: int = 0, restore: bool = False) -> dict[str, int | str]:
    atlas_path = run_dir / "others" / "atlas_wo_background.png"
    if not atlas_path.exists():
        return {"run": run_dir.name, "repaired": 0, "reason": "missing atlas_wo_background.png"}
    if restore:
        restore_backup(atlas_path, backup_suffix)
    atlas_rgba = np.asarray(Image.open(atlas_path).convert("RGBA")).astype(np.uint8)

    repaired = 0
    for subdir in ["models", "models_viewerCompat", "models_internalRenderer"]:
        if repair_texture(run_dir / subdir / "model_normalized.png", atlas_rgba, backup_suffix, radius, restore):
            repaired += 1

    atlas_rgb = atlas_rgba[..., :3]
    atlas_alpha = atlas_rgba[..., 3] > 0
    padded_atlas_rgb = pad_texture(atlas_rgb, atlas_alpha, radius=radius)
    backup_once(atlas_path, backup_suffix)
    Image.fromarray(
        np.dstack([padded_atlas_rgb, atlas_rgba[..., 3]]).astype(np.uint8),
        "RGBA",
    ).save(atlas_path)

    return {"run": run_dir.name, "repaired": repaired}


def main() -> int:
    parser = argparse.ArgumentParser(description="Pad black texture background around UV islands.")
    parser.add_argument("--root", required=True, help="Experiment root containing per-object run dirs.")
    parser.add_argument("--suffix", default="_version01", help="Only repair dirs ending with this suffix.")
    parser.add_argument("--backup-suffix", default="_before_uv_padding")
    parser.add_argument("--padding-radius", type=int, default=0, help="Pixels to pad outside UV islands. 0 means full background fill.")
    parser.add_argument("--restore-backup", action="store_true", help="Restore textures from backup before applying padding.")
    args = parser.parse_args()

    root = Path(args.root)
    runs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.endswith(args.suffix))
    total = 0
    missing = 0
    for run in runs:
        result = repair_run(run, args.backup_suffix, radius=args.padding_radius, restore=args.restore_backup)
        if result.get("repaired", 0):
            total += 1
        else:
            missing += 1
        print(result)
    print({"root": str(root), "runs": len(runs), "repaired_runs": total, "missing_or_skipped": missing})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
