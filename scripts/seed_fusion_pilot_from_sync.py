#!/usr/bin/env python3
"""Seed fusion-only pilot runs with geo + Sync-DDNM inpainted views from 180."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

DEFAULT_SRC = "output/10_大狠劲视觉补图/180_SyncDDNMFull54/sync_ddnm_full54"
DEFAULT_OBJECTS = [
    "Crosley_Alarm_Clock_Vintage_Metal",
    "Threshold_Porcelain_Teapot_White",
    "Tag_Dishtowel_18_x_26",
]


def seed_one(src_run: Path, dst_run: Path, name: str, exp_name: str, force: bool) -> str:
    if dst_run.exists() and not force:
        if (dst_run / "models" / "model_normalized.png").exists():
            return "complete"
        # Incomplete — refresh seed material.
    dst_run.mkdir(parents=True, exist_ok=True)

    # geo (+ xatlas cache)
    src_geo = src_run / "geo"
    if not src_geo.is_dir():
        return "missing-src-geo"
    dst_geo = dst_run / "geo"
    if dst_geo.exists():
        shutil.rmtree(dst_geo)
    shutil.copytree(src_geo, dst_geo)
    for child in list(dst_geo.iterdir()):
        if child.is_dir() and child.name.endswith("_untextured"):
            target = dst_geo / f"{name}_{exp_name}_untextured"
            if child.resolve() != target.resolve():
                if target.exists():
                    shutil.rmtree(target)
                child.rename(target)

    # inpainted views
    src_others = src_run / "others"
    dst_others = dst_run / "others"
    dst_others.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src_img in sorted(src_others.glob("*_inpainted.png")):
        shutil.copy2(src_img, dst_others / src_img.name)
        copied += 1
    if copied == 0:
        return "missing-inpainted"
    return f"seeded-views={copied}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-root", default=DEFAULT_SRC)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--exp-name", required=True, help="Must match config stem / run suffix")
    parser.add_argument("--objects", nargs="+", default=DEFAULT_OBJECTS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    stats: dict[str, int] = {}
    for name in args.objects:
        # 180 run naming: {name}_sync_ddnm_full54
        candidates = list(src_root.glob(f"{name}_*"))
        if not candidates:
            print(f"{name}: missing-src")
            stats["missing-src"] = stats.get("missing-src", 0) + 1
            continue
        src_run = candidates[0]
        dst_run = out_root / f"{name}_{args.exp_name}"
        result = seed_one(src_run, dst_run, name, args.exp_name, args.force)
        key = result.split("=")[0]
        stats[key] = stats.get(key, 0) + 1
        print(f"{name}: {result}")
    print(f"\nsummary: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
