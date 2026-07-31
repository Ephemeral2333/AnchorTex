#!/usr/bin/env python3
"""Seed surface_gather runs whose inpainted views include the keep-hires SD refine.

Starts from the 180 Sync-DDNM seed (same as 185), then replaces the single refined
view of each object with `full_view_refined.png` produced by run_auto_local_refine
--keep-hires. Other views stay at their native 256; demo.py upsamples them to
`surface_gather.view_upsample_res` at load time.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_fusion_pilot_from_sync import seed_one

DEFAULT_SRC = "output/10_大狠劲视觉补图/180_SyncDDNMFull54/sync_ddnm_full54"


def refined_views(refines_root: Path) -> dict[str, list[tuple[int, Path]]]:
    out: dict[str, list[tuple[int, Path]]] = {}
    for obj_dir in sorted(p for p in refines_root.iterdir() if p.is_dir()):
        views = []
        for view_dir in sorted(obj_dir.glob("view_*")):
            img = view_dir / "full_view_refined.png"
            if img.exists():
                views.append((int(view_dir.name.split("_")[1]), img))
        if views:
            out[obj_dir.name] = views
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-root", default=DEFAULT_SRC)
    parser.add_argument("--refines-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    per_object = refined_views(Path(args.refines_root))
    if not per_object:
        print("no refined views found")
        return 1

    for name, views in per_object.items():
        candidates = list(src_root.glob(f"{name}_*"))
        if not candidates:
            print(f"{name}: missing-src")
            continue
        dst_run = out_root / f"{name}_{args.exp_name}"
        status = seed_one(candidates[0], dst_run, name, args.exp_name, args.force)
        if status.startswith("missing"):
            print(f"{name}: {status}")
            continue
        for view_idx, img in views:
            dst = dst_run / "others" / f"{view_idx}_inpainted.png"
            shutil.copy2(img, dst)
        print(f"{name}: {status} refined_views={[v for v, _ in views]}")

    print(f"\nseeded {len(per_object)} objects into {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
