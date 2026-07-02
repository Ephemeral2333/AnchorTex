#!/usr/bin/env python3
"""Build an official eval root with resized texture atlases."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image


DEFAULT_OBJECTS = [
    "Sushi_Mat",
    "Target_Basket_Medium",
    "Threshold_Textured_Damask_Bath_Towel_Pink",
]

RESAMPLE_MODES = {
    "nearest": Image.Resampling.NEAREST,
    "box": Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR,
    "hamming": Image.Resampling.HAMMING,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


def copy_resized_models(src_models: Path, dst_models: Path, resolution: int, resample: Image.Resampling) -> None:
    dst_models.mkdir(parents=True, exist_ok=True)
    for name in ["model_normalized.obj", "model_normalized.mtl"]:
        shutil.copy2(src_models / name, dst_models / name)
    image = Image.open(src_models / "model_normalized.png").convert("RGB")
    image.resize((resolution, resolution), resample).save(dst_models / "model_normalized.png")


def build_from_official_root(source_root: Path, out_root: Path, objects: list[str], resolution: int, resample: Image.Resampling) -> None:
    for name in objects:
        src = source_root / "meshes" / "google_scanned_objects" / name / "models"
        if not src.exists():
            raise FileNotFoundError(f"Missing source models for {name}: {src}")
        dst = out_root / "meshes" / "google_scanned_objects" / name / "models"
        copy_resized_models(src, dst, resolution, resample)


def build_from_advanced_summary(summary_path: Path, out_root: Path, objects: list[str], resolution: int, resample: Image.Resampling) -> None:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    by_name = {row["object"]: row for row in data["per_object"]}
    for name in objects:
        if name not in by_name:
            raise KeyError(f"{name} not found in {summary_path}")
        src = Path(by_name[name]["best_dir"]) / "models"
        dst = out_root / "meshes" / "google_scanned_objects" / name / "models"
        copy_resized_models(src, dst, resolution, resample)


def build_from_version_root(version_root: Path, out_root: Path, objects: list[str] | None, resolution: int, resample: Image.Resampling) -> None:
    dirs = sorted(p for p in version_root.iterdir() if p.is_dir() and p.name.endswith("_version01"))
    if objects:
        keep = set(objects)
        dirs = [p for p in dirs if p.name[: -len("_version01")] in keep]
    if not dirs:
        raise FileNotFoundError(f"No *_version01 directories found under {version_root}")
    for directory in dirs:
        name = directory.name[: -len("_version01")]
        src = directory / "models"
        if not (src / "model_normalized.obj").exists():
            raise FileNotFoundError(f"Missing model_normalized.obj for {name}: {src}")
        dst = out_root / "meshes" / "google_scanned_objects" / name / "models"
        copy_resized_models(src, dst, resolution, resample)


def build_from_batch_root(batch_root: Path, out_root: Path, suffix: str, objects: list[str] | None, resolution: int, resample: Image.Resampling) -> None:
    marker = f"_{suffix}"
    dirs = sorted(p for p in batch_root.iterdir() if p.is_dir() and p.name.endswith(marker))
    if objects:
        keep = set(objects)
        dirs = [p for p in dirs if p.name[: -len(marker)] in keep]
    if not dirs:
        raise FileNotFoundError(f"No *{marker} directories found under {batch_root}")
    for directory in dirs:
        name = directory.name[: -len(marker)]
        src = directory / "models"
        if not (src / "model_normalized.obj").exists():
            raise FileNotFoundError(f"Missing model_normalized.obj for {name}: {src}")
        dst = out_root / "meshes" / "google_scanned_objects" / name / "models"
        copy_resized_models(src, dst, resolution, resample)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--resample", choices=sorted(RESAMPLE_MODES), default="bicubic")
    parser.add_argument("--objects", nargs="*", default=None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source-root", help="Existing official eval root with meshes/google_scanned_objects/*/models.")
    group.add_argument("--advanced-summary", help="advanced_splat_summary.json; uses each object's best_dir as source.")
    group.add_argument("--version-root", help="Directory with <object>_version01/models/model_normalized.* outputs.")
    group.add_argument("--batch-root", help="Batch output root with <object>_<batch-suffix>/models/model_normalized.* outputs.")
    parser.add_argument("--batch-suffix", default="", help="Suffix used by --batch-root, for example screen_splat_full54_1024.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)
    resample = RESAMPLE_MODES[args.resample]
    objects = args.objects if args.objects is not None else DEFAULT_OBJECTS
    if args.source_root:
        build_from_official_root(Path(args.source_root), out_root, objects, args.resolution, resample)
    elif args.advanced_summary:
        build_from_advanced_summary(Path(args.advanced_summary), out_root, objects, args.resolution, resample)
    elif args.version_root:
        build_from_version_root(Path(args.version_root), out_root, args.objects, args.resolution, resample)
    else:
        if not args.batch_suffix:
            raise ValueError("--batch-suffix is required with --batch-root")
        build_from_batch_root(Path(args.batch_root), out_root, args.batch_suffix, args.objects, args.resolution, resample)
    print(out_root)


if __name__ == "__main__":
    main()
