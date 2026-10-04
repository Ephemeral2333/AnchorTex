#!/usr/bin/env python3
"""T6: input-density axis benchmark (10k / 30k / 100k / 300k).

Wraps the existing density-study tooling and writes a FID-vs-density table
skeleton. Dense PC sampling reuses scripts/sample_dense_pc_for_density_study.py
(with the V-flip fix). Geometry stays on a 30k subsample via geo_input_subsample.
Fusion recipe is 195 conflict_anchor (the only PA-Gather variant that beats 185).

Example:
  python scripts/run_density_axis_benchmark.py --densities 30000 100000 --objects Alarm_Clock
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs/195_pa_gather_conflict_anchor.yaml"
OUT = REPO / "output/10_大狠劲视觉补图/200_DensityAxis"
PC_ROOT = REPO / "datasets/google_scanned_objects/pc_ply"


def write_cfg(density: int, objects_tag: str) -> Path:
    cfg = yaml.safe_load(BASE.read_text())
    stem = f"200_density_{density}"
    cfg["exp_name"] = stem
    cfg["output_path"] = str((OUT / f"pc{density}" / "recon").relative_to(REPO))
    cfg["geo_input_subsample"] = 30000
    # Point to dense PC root when available; otherwise keep default and rely on
    # --pc_file overrides in the runner.
    path = REPO / "configs" / f"{stem}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--densities", nargs="+", type=int, default=[10000, 30000, 100000, 300000])
    ap.add_argument("--objects", nargs="+", default=["Alarm_Clock"])
    ap.add_argument("--stage", choices=["sample", "recon", "summary"], default="summary")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for density in args.densities:
        dense_root = OUT / "dense_pcs" / f"pc{density}"
        if args.stage == "sample":
            dense_root.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, str(REPO / "scripts/sample_dense_pc_for_density_study.py"),
                "--num-points", str(density),
                "--objects", *args.objects,
                "--out", str(dense_root),
            ]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=str(REPO), check=False)

        cfg_path = write_cfg(density, ",".join(args.objects))
        if args.stage == "recon":
            for name in args.objects:
                pc = dense_root / f"{name}.ply"
                if not pc.exists():
                    pc = PC_ROOT / f"{name}.ply"
                cmd = [
                    sys.executable, "-u", "demo.py",
                    "--config", str(cfg_path),
                    "--pc_file", str(pc),
                ]
                print(" ".join(cmd), flush=True)
                subprocess.run(cmd, cwd=str(REPO), check=False)

        rows.append({
            "density": density,
            "config": str(cfg_path),
            "recon": str(OUT / f"pc{density}" / "recon"),
            "note": "Fill FID/LPIPS after official eval protocol.",
        })

    summary = {
        "densities": args.densities,
        "objects": args.objects,
        "rows": rows,
        "protocol": "Report FID-vs-density; 30k row is the SOTA-comparable operating point.",
    }
    (OUT / "DENSITY_AXIS_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    md = [
        "# Input density axis (T6)",
        "",
        "| density | UV FID | Vertex FID | LPIPS | note |",
        "|---|---:|---:|---:|---|",
    ]
    for r in rows:
        md.append(f"| {r['density']} | TBD | TBD | TBD | run official eval |")
    md.append("")
    md.append("30k is the comparable operating point vs prior SOTA (182/189).")
    (OUT / "DENSITY_AXIS_SUMMARY.md").write_text("\n".join(md) + "\n")
    print(f"wrote {OUT / 'DENSITY_AXIS_SUMMARY.md'}")


if __name__ == "__main__":
    main()
