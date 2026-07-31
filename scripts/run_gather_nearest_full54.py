#!/usr/bin/env python3
"""Run Surface-Gather + nearest hole-fill over full54 with geometry seeded from 185.

Why: `191` compared a no-diffusion Gather run against the 185 UV headline on 3 objects, but
that comparison changed view resolution, atlas resolution and hole-fill method at once and
produced no FID. Here the same stack runs over all 54 benchmark objects so its UV-protocol
FID can be read against 190b (40.90), which already showed the high-resolution path alone is
metric-neutral. Geometry is copied from the 185 POCO meshes, so texture generation is the only
moving part.

The run is resumable: objects whose textured mesh already exists are skipped.

Steps
-----
1. `--stage recon`  reconstruct all objects
2. `--stage evalroot`  assemble `<out>/official_eval/meshes/<cls>/<obj>/models`
3. then run the official protocol manually:
     python data/render_meshes.py --rootpath <out>/official_eval --by kaolin
     python data/run_evaluation.py --pred_root_path <out>/official_eval/rendered_imgs \
       --dataset_name google_scanned_objects \
       --gt_root_path datasets/google_scanned_objects/rendered_imgs_vflip_false
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/192_gather_nearest_full54.yaml"
CONFIG_STEM = CONFIG.stem
GEO_ROOT = REPO / "output/10_大狠劲视觉补图/185_SurfaceGatherFull54/recon"
GEO_SUFFIX = "surface_gather_full54"
OUT_ROOT = REPO / "output/10_大狠劲视觉补图/192_GatherNearestFull54"
RECON_ROOT = OUT_ROOT / "recon"
PC_ROOT = REPO / "datasets/google_scanned_objects/pc_ply"
CLS_ID = "google_scanned_objects"


def object_names() -> list[str]:
    """Benchmark objects, taken from the 185 run so the sets match exactly."""
    names = []
    for path in sorted(GEO_ROOT.iterdir()):
        if path.is_dir() and path.name.endswith(f"_{GEO_SUFFIX}"):
            names.append(path.name[: -len(f"_{GEO_SUFFIX}")])
    return names


def geo_source(object_name: str) -> Path:
    stem = f"{object_name}_{GEO_SUFFIX}"
    return GEO_ROOT / stem / "geo" / f"{stem}_untextured" / "models" / "model_normalized.obj"


def run_dir(object_name: str) -> Path:
    return RECON_ROOT / f"{object_name}_{CONFIG_STEM}"


def recon(objects: list[str]) -> int:
    failures = []
    for i, name in enumerate(objects, 1):
        dst = run_dir(name)
        if (dst / "models" / "model_normalized.obj").exists():
            print(f"[{i}/{len(objects)}] {name}: already done, skipping")
            continue
        geo = geo_source(name)
        if not geo.exists():
            print(f"[{i}/{len(objects)}] {name}: missing 185 geometry at {geo}")
            failures.append(name)
            continue
        pc = PC_ROOT / f"{name}.ply"
        if not pc.exists():
            print(f"[{i}/{len(objects)}] {name}: missing point cloud at {pc}")
            failures.append(name)
            continue

        seed = dst / "geo" / f"{dst.name}_untextured" / "models"
        seed.mkdir(parents=True, exist_ok=True)
        shutil.copy2(geo, seed / "model_normalized.obj")

        started = time.time()
        proc = subprocess.run(
            [sys.executable, "-u", "demo.py", "--config", str(CONFIG), "--pc_file", str(pc)],
            cwd=REPO, capture_output=True, text=True,
        )
        elapsed = time.time() - started
        ok = proc.returncode == 0 and (dst / "models" / "model_normalized.obj").exists()
        print(f"[{i}/{len(objects)}] {name}: {'ok' if ok else 'FAILED'} ({elapsed:.1f}s)")
        if not ok:
            failures.append(name)
            print(proc.stdout[-1500:])
            print(proc.stderr[-1500:])

    if failures:
        print(f"\n{len(failures)} failures: {failures}")
        return 1
    print(f"\nall {len(objects)} objects reconstructed")
    return 0


def evalroot(objects: list[str]) -> int:
    dst_root = OUT_ROOT / "official_eval" / "meshes" / CLS_ID
    missing = []
    for name in objects:
        src = run_dir(name) / "models"
        if not (src / "model_normalized.obj").exists():
            missing.append(name)
            continue
        dst = dst_root / name / "models"
        dst.mkdir(parents=True, exist_ok=True)
        for suffix in (".obj", ".mtl", ".png"):
            f = src / f"model_normalized{suffix}"
            if f.exists():
                shutil.copy2(f, dst / f.name)
    if missing:
        print(f"missing textured meshes for {len(missing)} objects: {missing}")
        return 1
    print(f"eval root ready with {len(objects)} objects: {dst_root}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["recon", "evalroot"], default="recon")
    parser.add_argument("--objects", nargs="+", default=None, help="subset override")
    args = parser.parse_args()

    objects = args.objects or object_names()
    if not objects:
        print(f"no objects found under {GEO_ROOT}")
        return 1
    print(f"{len(objects)} objects, stage={args.stage}")
    return recon(objects) if args.stage == "recon" else evalroot(objects)


if __name__ == "__main__":
    raise SystemExit(main())
