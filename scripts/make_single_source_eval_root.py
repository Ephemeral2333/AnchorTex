#!/usr/bin/env python3
"""Build a PointDreamer-official eval root (meshes/<cls_id>/<object>/models/...)
from a single batch-reconstruction source directory.

This is the generic "no routing, single method" counterpart to the various
`make_*_router_root.py` scripts: it just symlinks (or copies) every object's
`models/` folder into the standard `meshes/<cls_id>/<object>/models/` layout
so that `data/render_meshes.py` + `data/run_evaluation.py` can be run on it.

Example:
    conda run -n pointdreamer python scripts/make_single_source_eval_root.py \
      --recon-root output/10_大狠劲视觉补图/175_PDFullBaselineFull54Corrected/pointdreamer_full_full54_runs \
      --suffix pointdreamer_full_full54 \
      --out-root output/10_大狠劲视觉补图/175_PDFullBaselineFull54Corrected/full54_pointdreamer_full_eval_root \
      --cls-id google_scanned_objects
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copytree(src, dst)
    else:
        os.symlink(os.path.relpath(src, dst.parent), dst)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recon-root", required=True, help="Directory containing <object>_<suffix>/models/ run dirs.")
    parser.add_argument("--suffix", required=True, help="Run-dir suffix, e.g. pointdreamer_full_full54.")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--pc-root", default="datasets/google_scanned_objects/pc_ply", help="Used to enumerate expected object names.")
    parser.add_argument("--copy", action="store_true")
    args = parser.parse_args()

    recon_root = Path(args.recon_root)
    out_root = Path(args.out_root)
    objects = sorted(p.stem for p in Path(args.pc_root).glob("*.ply"))

    missing = []
    linked = 0
    for obj in objects:
        run_dir = recon_root / f"{obj}_{args.suffix}"
        models_dir = run_dir / "models"
        if not models_dir.exists():
            missing.append(obj)
            continue
        dst = out_root / "meshes" / args.cls_id / obj / "models"
        link_or_copy(models_dir, dst, args.copy)
        linked += 1

    print(f"Linked {linked}/{len(objects)} objects into {out_root}")
    if missing:
        print(f"Missing {len(missing)} objects: {missing}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
