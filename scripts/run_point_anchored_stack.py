#!/usr/bin/env python3
"""Runner for Point-Anchored Surface Texturing experiments (194–199).

Seeds Sync-DDNM views from 180 (except adaptive-view runs), reconstructs with
the given config, and optionally builds an official eval root.

Examples
--------
  python scripts/run_point_anchored_stack.py --config configs/194a_gather_signal_wiring.yaml --stage recon
  python scripts/run_point_anchored_stack.py --config configs/195_pa_gather_density.yaml \\
      --objects Alarm_Clock --stage recon
  python scripts/run_point_anchored_stack.py --config configs/195_pa_gather_density.yaml --stage evalroot
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.seed_fusion_pilot_from_sync import seed_one  # noqa: E402
from scripts.run_identity import SYNC_RUN_SUFFIX, object_from_run_name, resolve_object_run  # noqa: E402

SYNC_ROOT = REPO / "output/10_大狠劲视觉补图/180_SyncDDNMFull54/sync_ddnm_full54"
PC_ROOT = REPO / "datasets/google_scanned_objects/pc_ply"
CLS_ID = "google_scanned_objects"


def object_names_from_sync() -> list[str]:
    names = []
    if not SYNC_ROOT.exists():
        return names
    for path in sorted(SYNC_ROOT.iterdir()):
        if path.is_dir() and path.name.endswith("_" + SYNC_RUN_SUFFIX):
            names.append(object_from_run_name(path.name, SYNC_RUN_SUFFIX))
    return names


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def needs_seed(cfg: dict) -> bool:
    method = cfg.get("texture_gen_method", "nearest")
    adaptive = (cfg.get("adaptive_views") or {}).get("enabled", False)
    if adaptive:
        return False
    return method in {"nearest", "None", None}


def run_name(object_name: str, cfg_path: Path) -> str:
    return f"{object_name}_{cfg_path.stem}"


def run_recon(cfg_path: Path, objects: list[str], seed: bool) -> int:
    cfg = load_cfg(cfg_path)
    out = REPO / cfg["output_path"]
    out.mkdir(parents=True, exist_ok=True)
    failures = []
    for i, name in enumerate(objects, 1):
        run = out / run_name(name, cfg_path)
        if (run / "models" / "model_normalized.obj").exists():
            print(f"[{i}/{len(objects)}] {name}: already done", flush=True)
            continue
        pc = PC_ROOT / f"{name}.ply"
        if not pc.exists():
            alts = list(PC_ROOT.rglob(f"{name}.ply"))
            if not alts:
                print(f"[{i}/{len(objects)}] {name}: missing pc", flush=True)
                failures.append(name)
                continue
            pc = alts[0]
        if seed and needs_seed(cfg):
            try:
                source_run = resolve_object_run(SYNC_ROOT, name, SYNC_RUN_SUFFIX)
            except (FileNotFoundError, ValueError) as error:
                print(f"[{i}/{len(objects)}] {name}: source identity error: {error}", flush=True)
                failures.append(name)
                continue
            status = seed_one(source_run, run, name, cfg_path.stem, force=False)
            if status.startswith("missing"):
                print(f"[{i}/{len(objects)}] {name}: seed failed ({status})", flush=True)
                failures.append(name)
                continue
        started = time.time()
        proc = subprocess.run(
            [sys.executable, "-u", "demo.py", "--config", str(cfg_path), "--pc_file", str(pc)],
            cwd=str(REPO),
            capture_output=True,
            text=True,
        )
        ok = proc.returncode == 0 and (run / "models" / "model_normalized.obj").exists()
        print(
            f"[{i}/{len(objects)}] {name}: {'ok' if ok else 'FAILED'} "
            f"({time.time() - started:.1f}s)",
            flush=True,
        )
        if not ok:
            failures.append(name)
            print(proc.stdout[-1500:], proc.stderr[-1500:], flush=True)
    if failures:
        print(f"{len(failures)} failures: {failures}", flush=True)
        return 1
    print(f"all {len(objects)} objects done", flush=True)
    return 0


def build_evalroot(cfg_path: Path, objects: list[str]) -> int:
    cfg = load_cfg(cfg_path)
    recon = REPO / cfg["output_path"]
    eval_root = recon.parent / "official_eval" / "meshes" / CLS_ID
    missing = []
    for name in objects:
        src = recon / run_name(name, cfg_path) / "models"
        if not (src / "model_normalized.obj").exists():
            missing.append(name)
            continue
        dst = eval_root / name / "models"
        dst.mkdir(parents=True, exist_ok=True)
        for suffix in (".obj", ".mtl", ".png"):
            f = src / f"model_normalized{suffix}"
            if f.exists():
                shutil.copy2(f, dst / f.name)
    if missing:
        print(f"missing textured meshes for {len(missing)}: {missing}", flush=True)
        return 1
    print(f"eval root ready: {eval_root}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--objects", nargs="*", default=None)
    ap.add_argument("--stage", choices=["recon", "evalroot", "all"], default="recon")
    ap.add_argument("--no-seed", action="store_true")
    ap.add_argument("--max-objects", type=int, default=0)
    args = ap.parse_args()

    objects = args.objects or object_names_from_sync()
    if args.max_objects and args.max_objects > 0:
        objects = objects[: args.max_objects]
    if not objects:
        print("No objects found. Pass --objects or ensure 180 Sync root exists.")
        return 1

    cfg_path = args.config if args.config.is_absolute() else REPO / args.config
    rc = 0
    if args.stage in {"recon", "all"}:
        rc = run_recon(cfg_path, objects, seed=not args.no_seed)
        if rc != 0:
            return rc
    if args.stage in {"evalroot", "all"}:
        rc = build_evalroot(cfg_path, objects)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
