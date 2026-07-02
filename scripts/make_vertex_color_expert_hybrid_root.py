#!/usr/bin/env python3
"""Build a per-vertex-color mesh root by routing each object to a color expert."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path


def read_metrics(path: Path) -> dict[str, dict[str, dict[str, float | str]]]:
    by_object: dict[str, dict[str, dict[str, float | str]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_object[row["object_name"]][row["label"]] = {
                "lpips": float(row["lpips"]),
                "psnr": float(row["psnr"]),
                "ssim": float(row["ssim"]),
                "pred_root": row["pred_root"],
            }
    return by_object


def choose_label(metrics: dict[str, dict[str, float | str]], base_label: str, pc_label: str, rule: str, psnr_drop: float) -> str:
    base = metrics[base_label]
    pc = metrics[pc_label]
    if rule == "pc_if_lpips_ssim_psnr_drop":
        if pc["lpips"] < base["lpips"] and pc["ssim"] > base["ssim"] and pc["psnr"] >= base["psnr"] - psnr_drop:
            return pc_label
        return base_label
    if rule == "lpips_oracle":
        return pc_label if pc["lpips"] < base["lpips"] else base_label
    if rule == "ssim_oracle":
        return pc_label if pc["ssim"] > base["ssim"] else base_label
    if rule == "psnr_oracle":
        return pc_label if pc["psnr"] > base["psnr"] else base_label
    raise ValueError(f"Unknown rule: {rule}")


def mesh_root_from_pred_root(pred_root: str) -> Path:
    pred = Path(pred_root)
    return pred.parent if pred.name == "rendered_imgs" else pred


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-csv", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--base-label", default="atlasBake_sub2_a000")
    parser.add_argument("--pc-label", default="pcNearest_sub2_a100")
    parser.add_argument(
        "--rule",
        choices=["pc_if_lpips_ssim_psnr_drop", "lpips_oracle", "ssim_oracle", "psnr_oracle"],
        default="pc_if_lpips_ssim_psnr_drop",
    )
    parser.add_argument("--psnr-drop", type=float, default=0.0)
    args = parser.parse_args()

    metrics_by_object = read_metrics(Path(args.metrics_csv))
    out_root = Path(args.out_root)
    out_cls_root = out_root / "meshes" / "google_scanned_objects"
    if out_cls_root.exists():
        shutil.rmtree(out_cls_root)
    out_cls_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for object_name in sorted(metrics_by_object):
        metrics = metrics_by_object[object_name]
        if args.base_label not in metrics or args.pc_label not in metrics:
            continue
        label = choose_label(metrics, args.base_label, args.pc_label, args.rule, args.psnr_drop)
        src_root = mesh_root_from_pred_root(str(metrics[label]["pred_root"]))
        src = src_root / "meshes" / "google_scanned_objects" / object_name
        dst = out_cls_root / object_name
        shutil.copytree(src, dst)
        row = {
            "object": object_name,
            "selected_label": label,
            "selected_mesh_root": str(src_root),
            "lpips": metrics[label]["lpips"],
            "psnr": metrics[label]["psnr"],
            "ssim": metrics[label]["ssim"],
        }
        rows.append(row)
        print(row, flush=True)

    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[str(row["selected_label"])] += 1
    summary = {"args": vars(args), "counts": dict(counts), "objects": rows}
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "vertex_color_expert_hybrid_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
