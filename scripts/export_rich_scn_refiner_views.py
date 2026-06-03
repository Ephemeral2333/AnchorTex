#!/usr/bin/env python3
"""Apply a saved rich SCN residual refiner to one or more objects."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_rich_scn_surface_refiner import (  # noqa: E402
    GatedResidualRefiner,
    RichSCNSurfaceDataset,
)
from scripts.train_scn_view_residual_refiner import masked_l1, tensor_to_pil  # noqa: E402


@torch.no_grad()
def export_object(model, view_dir: Path, buffer_root: Path, out_dir: Path, device: torch.device, view_num: int, size: int) -> dict:
    ds = RichSCNSurfaceDataset([view_dir], buffer_root, view_num, size)
    views_out = out_dir / view_dir.parent.name / "views"
    views_out.mkdir(parents=True, exist_ok=True)
    rows = []
    model.eval()
    for item in ds:
        view_idx = int(item["view_idx"])
        cond = item["cond"].unsqueeze(0).to(device)
        base = item["base"].unsqueeze(0).to(device)
        target = item["target"].unsqueeze(0).to(device)
        unknown = item["unknown"].unsqueeze(0).to(device)
        fg = item["fg"].unsqueeze(0).to(device)
        refined, residual, gate = model(cond, base, unknown)
        for suffix, tensor in [
            ("inpainted", refined[0]),
            ("base", item["base"]),
            ("target", item["target"]),
            ("c_prior", item["c_prior"]),
            ("residual", residual[0].abs().amax(dim=0, keepdim=True).repeat(3, 1, 1)),
            ("gate", gate[0].repeat(3, 1, 1)),
        ]:
            tensor_to_pil(tensor, size).save(views_out / f"{view_idx}_{suffix}.png")
        Image.fromarray((item["unknown"][0].numpy() * 255).astype(np.uint8), mode="L").save(views_out / f"{view_idx}_mask.png")
        rows.append(
            {
                "object_name": item["object_name"],
                "view_idx": view_idx,
                "mae_base_unknown": float(masked_l1(base, target, unknown).item()),
                "mae_refined_unknown": float(masked_l1(refined, target, unknown).item()),
                "mae_base_fg": float(masked_l1(base, target, fg).item()),
                "mae_refined_fg": float(masked_l1(refined, target, fg).item()),
            }
        )
    with (out_dir / view_dir.parent.name / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        key: float(np.mean([r[key] for r in rows]))
        for key in ["mae_base_unknown", "mae_refined_unknown", "mae_base_fg", "mae_refined_fg"]
    }
    summary["object_name"] = view_dir.parent.name
    summary["views"] = str(views_out)
    (out_dir / view_dir.parent.name / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scn-root", default="output/10_大狠劲视觉补图/98_SCN45DirectX0_Full54Views")
    parser.add_argument("--buffer-root", default="datasets/surface_texture_adapter/04_gso_full")
    parser.add_argument("--out", required=True)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--exclude-names", nargs="*", default=[])
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    state = torch.load(args.checkpoint, map_location=device)
    ckpt_args = state.get("args", {})
    model = GatedResidualRefiner(
        in_channels=21,
        width=int(ckpt_args.get("width", 96)),
        residual_scale=float(ckpt_args.get("residual_scale", 0.18)),
        gate_init=float(ckpt_args.get("gate_init", -2.0)),
        force_gate_one=bool(ckpt_args.get("force_gate_one", False)),
    ).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    scn_root = Path(args.scn_root)
    include = set(args.names) if args.names is not None else None
    exclude = set(args.exclude_names)
    view_dirs = []
    for path in sorted(scn_root.glob("*/views")):
        name = path.parent.name
        if include is not None and name not in include:
            continue
        if name in exclude:
            continue
        view_dirs.append(path)
    if not view_dirs:
        raise RuntimeError("No view dirs selected.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for view_dir in view_dirs:
        summary = export_object(model, view_dir, Path(args.buffer_root), out_dir, device, args.view_num, args.size)
        summaries.append(summary)
        print(summary, flush=True)
    aggregate = {
        "checkpoint": args.checkpoint,
        "count": len(summaries),
        "mean_base_unknown": float(np.mean([s["mae_base_unknown"] for s in summaries])),
        "mean_refined_unknown": float(np.mean([s["mae_refined_unknown"] for s in summaries])),
        "objects": summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
