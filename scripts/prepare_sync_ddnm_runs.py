#!/usr/bin/env python3
"""Seed 180 sync-DDNM run dirs with POCO geometry (+xatlas cache) from the 175 runs.

Copies only `geo/` (renamed to `{name}_{exp_name}_untextured`) so that
geometry and UV unwrapping are identical to the 161/172/175 experiment family,
while inpainted views are regenerated from scratch by the synchronized DDNM
sampler. `others/` and `models/` are intentionally NOT copied.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

DEFAULT_PD_RUNS = (
    "output/10_大狠劲视觉补图/175_PDFullBaselineFull54Corrected/"
    "pointdreamer_full_full54_runs"
)


def seed_geo(src_run: Path, dst_run: Path, name: str, exp_name: str, force: bool) -> str:
    src_geo = src_run / "geo"
    if not src_geo.is_dir():
        return "missing-src-geo"
    dst_geo = dst_run / "geo"
    if dst_geo.exists():
        if not force:
            return "exists"
        shutil.rmtree(dst_geo)
    dst_run.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_geo, dst_geo)
    # demo.py looks for geo/{run_name}_untextured/...; rename copied geo folder.
    for child in list(dst_geo.iterdir()):
        if child.is_dir() and child.name.endswith("_untextured"):
            target = dst_geo / f"{name}_{exp_name}_untextured"
            if child.resolve() != target.resolve():
                if target.exists():
                    shutil.rmtree(target)
                child.rename(target)
    return "seeded"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pd-runs-root", default=DEFAULT_PD_RUNS)
    parser.add_argument(
        "--out-root",
        default="output/10_大狠劲视觉补图/180_SyncDDNMFull54/sync_ddnm_full54",
    )
    parser.add_argument("--exp-name", default="sync_ddnm_full54")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    pd_runs_root = Path(args.pd_runs_root)
    out_root = Path(args.out_root)
    src_runs = sorted(pd_runs_root.glob("*_pointdreamer_full_full54"))
    if args.only:
        wanted = set(args.only)
        src_runs = [p for p in src_runs if p.name.removesuffix("_pointdreamer_full_full54") in wanted]

    stats: dict[str, int] = {}
    for src_run in src_runs:
        name = src_run.name.removesuffix("_pointdreamer_full_full54")
        dst_run = out_root / f"{name}_{args.exp_name}"
        result = seed_geo(src_run, dst_run, name, args.exp_name, args.force)
        stats[result] = stats.get(result, 0) + 1
        print(f"{name}: {result}")

    print(f"\nsummary: {stats} (total {len(src_runs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
