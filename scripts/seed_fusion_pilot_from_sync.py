#!/usr/bin/env python3
"""Seed fusion-only pilot runs with geo + Sync-DDNM inpainted views from 180."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from scripts.run_identity import SYNC_RUN_SUFFIX, assert_run_identity, resolve_object_run

DEFAULT_SRC = "output/10_大狠劲视觉补图/180_SyncDDNMFull54/sync_ddnm_full54"
DEFAULT_OBJECTS = [
    "Crosley_Alarm_Clock_Vintage_Metal",
    "Threshold_Porcelain_Teapot_White",
    "Tag_Dishtowel_18_x_26",
]


def seed_one(src_run: Path, dst_run: Path, name: str, exp_name: str, force: bool, *, source_exp_name: str = SYNC_RUN_SUFFIX) -> str:
    # Protect direct callers that still perform legacy prefix discovery.
    assert_run_identity(src_run, name, source_exp_name)
    assert_run_identity(dst_run, name, exp_name)
    if dst_run.exists() and not force:
        if (dst_run / "models" / "model_normalized.png").exists():
            return "complete"
        # Incomplete — refresh seed material.
    # geo (+ xatlas cache)
    src_geo = src_run / "geo"
    if not src_geo.is_dir():
        return "missing-src-geo"
    untextured = [path for path in src_geo.iterdir() if path.is_dir() and path.name.endswith("_untextured")]
    expected_mesh_dir = src_geo / f"{src_run.name}_untextured"
    if len(untextured) != 1 or untextured[0] != expected_mesh_dir:
        raise ValueError(f"Ambiguous or mismatched source geometry directories in {src_geo}: {untextured}")
    if not (expected_mesh_dir / "models/model_normalized.obj").is_file():
        return "missing-src-geometry-mesh"
    src_images = sorted((src_run / "others").glob("*_inpainted.png"))
    if not src_images:
        return "missing-inpainted"
    # Finish source identity checks before refreshing destination data.
    dst_run.mkdir(parents=True, exist_ok=True)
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
    dst_others = dst_run / "others"
    dst_others.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src_img in src_images:
        shutil.copy2(src_img, dst_others / src_img.name)
        copied += 1
    if copied == 0:
        return "missing-inpainted"
    return f"seeded-views={copied}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-root", default=DEFAULT_SRC)
    parser.add_argument("--src-exp-name", default=SYNC_RUN_SUFFIX, help="Exact known source run suffix")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--exp-name", required=True, help="Must match config stem / run suffix")
    parser.add_argument("--objects", nargs="+", default=DEFAULT_OBJECTS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    stats: dict[str, int] = {}
    for name in args.objects:
        try:
            src_run = resolve_object_run(src_root, name, args.src_exp_name)
        except (FileNotFoundError, ValueError) as error:
            print(f"{name}: source identity error: {error}")
            stats["missing-src"] = stats.get("missing-src", 0) + 1
            continue
        dst_run = out_root / f"{name}_{args.exp_name}"
        result = seed_one(src_run, dst_run, name, args.exp_name, args.force, source_exp_name=args.src_exp_name)
        key = result.split("=")[0]
        stats[key] = stats.get(key, 0) + 1
        print(f"{name}: {result}")
    print(f"\nsummary: {stats}")
    return 1 if any(key.startswith("missing") for key in stats) else 0


if __name__ == "__main__":
    raise SystemExit(main())
