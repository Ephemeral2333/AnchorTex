#!/usr/bin/env python3
"""T6: export per-texel recoverability maps for already-reconstructed runs.

Reads gather_diagnostics/{density_map,footprint_map,recoverability}.png if
present; otherwise recomputes density from input_pc.ply + xatlas gb_pos.

Example:
  python scripts/export_recoverability_maps.py \\
      --recon-root output/10_大狠劲视觉补图/195_PAGather/density/recon \\
      --out output/10_大狠劲视觉补图/200_Recoverability
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
import sys

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pointdreamer.surface_gather import _query_pc_anchor
from utils.other_utils import read_ply_xyzrgb


def _save_map(arr: np.ndarray, path: Path) -> None:
    arr = np.clip(arr, 0, 1)
    img = (arr * 255).astype(np.uint8)
    Image.fromarray(img, "L").save(path)


def process_run(run_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    diag = run_dir / "others" / "gather_diagnostics"
    summary = {"run": str(run_dir), "source": None}
    if (diag / "recoverability.png").exists():
        summary["source"] = "cached"
        for name in ("recoverability", "density_map", "footprint_map"):
            src = diag / f"{name}.png"
            if src.exists():
                Image.open(src).save(out_dir / f"{name}.png")
        return summary

    pc_path = run_dir / "input_pc.ply"
    xatlas_candidates = list((run_dir / "geo").glob("xatlas_*.pth"))
    if not pc_path.exists() or not xatlas_candidates:
        summary["source"] = "missing"
        return summary

    xyz, rgb = read_ply_xyzrgb(str(pc_path))
    xyz_t = torch.from_numpy(xyz).float()
    rgb_t = torch.from_numpy(rgb).float() / 255.0
    xatlas = torch.load(xatlas_candidates[0], map_location="cpu")
    mask = xatlas["mask"][0, :, :, 0].bool()
    points = xatlas["gb_pos"][0][mask]
    anchor, nn_dist, density, color_std = _query_pc_anchor(points, xyz_t, rgb_t)
    tex = mask.shape[0]
    dens_map = torch.zeros((tex, tex))
    rec_map = torch.zeros((tex, tex))
    # Recoverability proxy: density * exp(-nn_dist/tau) * exp(-color_std/sig)
    a_d = torch.exp(-nn_dist / 0.02)
    a_sig = torch.exp(-color_std / 0.15)
    rec = (density * a_d * a_sig).clamp(0, 1)
    dens_map[mask] = density
    rec_map[mask] = rec
    _save_map(dens_map.numpy(), out_dir / "density_map.png")
    _save_map(rec_map.numpy(), out_dir / "recoverability.png")
    summary["source"] = "recomputed"
    summary["recoverability_mean"] = float(rec.mean())
    summary["density_mean"] = float(density.mean())
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recon-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for run in sorted(p for p in args.recon_root.iterdir() if p.is_dir()):
        if not (run / "models").exists():
            continue
        row = process_run(run, args.out / run.name)
        rows.append(row)
        print(row)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
