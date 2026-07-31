#!/usr/bin/env python3
"""Run the input-density scaling study with geometry held fixed (ANALYSIS ONLY).

Motivation: at the benchmark's 30k-point input budget the clock dial is not resolvable
from the input at all, so any sharp glyph in the output is invented by the diffusion
prior. This study feeds denser point clouds through the same Surface-Gather fusion with
NO generative model, so every detail in the output traces back to real input color.

Two confounders are removed:
  * geometry: all densities reuse one POCO mesh (default: 185 Surface-Gather untextured);
  * diffusion: `texture_gen_method: nearest` fills holes by interpolation.

demo.py derives its run name from the *config filename*, so one config per density is
written to disk and the seeded geometry path is built from that same name.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE_CONFIG = REPO / "configs/191_gather_density.yaml"
DEFAULT_GEO_ROOT = (
    REPO / "output/10_大狠劲视觉补图/185_SurfaceGatherFull54/recon"
)


def write_config(density: int, out_root: Path) -> tuple[Path, str]:
    text = BASE_CONFIG.read_text()
    text = text.replace(
        "output_path: 'output/10_大狠劲视觉补图/191_InputDensityStudy/recon'",
        f"output_path: '{out_root.as_posix()}/recon_pc{density}'",
    )
    text = text.replace("exp_name: '191_gather_density'", f"exp_name: '191_density_pc{density}'")
    if density > 30000:
        text += (
            "\n# POCO caps at 30k; geometry is seeded anyway, this only silences the guard.\n"
            "geo_input_subsample: 30000\n"
        )
    cfg_path = REPO / "configs" / f"191_density_pc{density}.yaml"
    cfg_path.write_text(text)
    return cfg_path, f"191_density_pc{density}"


def resolve_geo(object_name: str, geo_source: Path | None, geo_root: Path) -> Path | None:
    if geo_source is not None:
        return geo_source if geo_source.exists() else None
    # 185 layout: <obj>_surface_gather_full54/geo/<obj>_surface_gather_full54_untextured/models/...
    cand = (
        geo_root
        / f"{object_name}_surface_gather_full54"
        / "geo"
        / f"{object_name}_surface_gather_full54_untextured"
        / "models"
        / "model_normalized.obj"
    )
    return cand if cand.exists() else None


def run_one(object_name: str, density: int, out_root: Path, pc: Path, geo: Path) -> int:
    cfg_path, cfg_stem = write_config(density, out_root)
    name = f"{object_name}_{cfg_stem}"
    geo_dst = out_root / f"recon_pc{density}" / name / "geo" / f"{name}_untextured" / "models"
    geo_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(geo, geo_dst / "model_normalized.obj")

    print(f"=== {object_name} @ {density}: {pc.name} (geometry seeded) ===")
    proc = subprocess.run(
        [sys.executable, "-u", "demo.py", "--config", str(cfg_path), "--pc_file", str(pc)],
        cwd=REPO, capture_output=True, text=True,
    )
    for line in proc.stdout.splitlines():
        if any(k in line for k in ("Geometry time", "generate texture time", "total time", "Error", "Traceback")):
            print("   ", line)
    if proc.returncode != 0:
        print(proc.stdout[-2000:], proc.stderr[-2000:])
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--objects",
        nargs="+",
        default=["Crosley_Alarm_Clock_Vintage_Metal"],
    )
    parser.add_argument("--densities", nargs="+", type=int, default=[30000, 500000])
    parser.add_argument("--geo-source", default=None, help="single-object override (.obj)")
    parser.add_argument("--geo-root", default=str(DEFAULT_GEO_ROOT))
    parser.add_argument("--dense-root", default="datasets/google_scanned_objects/pc_ply_density_fixed")
    parser.add_argument("--bench-pc", default="datasets/google_scanned_objects/pc_ply")
    parser.add_argument("--out-root", default="output/10_大狠劲视觉补图/191_InputDensityStudy/multi")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    geo_root = Path(args.geo_root)
    geo_override = Path(args.geo_source) if args.geo_source else None

    for object_name in args.objects:
        geo = resolve_geo(object_name, geo_override, geo_root)
        if geo is None:
            print(f"{object_name}: missing geo seed under {geo_root}")
            return 1
        for density in args.densities:
            pc = (
                Path(args.bench_pc) / f"{object_name}.ply"
                if density == 30000
                else Path(args.dense_root) / f"pc{density}" / f"{object_name}.ply"
            )
            if not pc.exists():
                print(f"{object_name} @ {density}: point cloud missing at {pc}")
                return 1
            rc = run_one(object_name, density, out_root, pc, geo)
            if rc != 0:
                return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
