#!/usr/bin/env python3
"""Merge source views and learned confidence maps into an external-views root."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views-root", required=True)
    parser.add_argument("--confidence-root", required=True, nargs="+")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--objects", nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    views_root = Path(args.views_root)
    confidence_roots = [Path(p) for p in args.confidence_root]
    out_root = Path(args.out_root)
    object_dirs = sorted(p for p in views_root.iterdir() if (p / "views").exists())
    if args.objects:
        keep = set(args.objects)
        object_dirs = [p for p in object_dirs if p.name in keep]
    if not object_dirs:
        raise FileNotFoundError(f"No object views found under {views_root}")

    for obj_dir in object_dirs:
        name = obj_dir.name
        src_views = obj_dir / "views"
        src_conf = next((root / name for root in confidence_roots if (root / name).exists()), None)
        if src_conf is None:
            roots = ", ".join(str(root / name) for root in confidence_roots)
            raise FileNotFoundError(f"Missing confidence dir for {name}; checked: {roots}")
        dst = out_root / name / "views"
        dst.mkdir(parents=True, exist_ok=True)
        for idx in range(args.view_num):
            inpainted = src_views / f"{idx}_inpainted.png"
            confidence = src_conf / f"{idx}_confidence.png"
            if not inpainted.exists():
                raise FileNotFoundError(f"Missing inpainted view: {inpainted}")
            if not confidence.exists():
                raise FileNotFoundError(f"Missing confidence view: {confidence}")
            shutil.copy2(inpainted, dst / f"{idx}_inpainted.png")
            shutil.copy2(confidence, dst / f"{idx}_confidence.png")
            for suffix in ["c_prior", "mask", "target"]:
                optional = src_views / f"{idx}_{suffix}.png"
                if optional.exists():
                    shutil.copy2(optional, dst / f"{idx}_{suffix}.png")
    print(out_root)


if __name__ == "__main__":
    main()
