#!/usr/bin/env python3
"""Diagnose official rendered-image GT albedo/alpha statistics.

The official evaluator composites transparent pixels to green and compares RGB.
This script checks whether foreground RGB actually contains texture/color, or
whether a sample is effectively a black silhouette with alpha carrying most of
the information.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_rgba(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


def object_stats(obj_dir: Path, view_num: int) -> dict:
    fg_count = 0
    fg_sum = np.zeros(3, dtype=np.float64)
    fg_sumsq = np.zeros(3, dtype=np.float64)
    luma_sum = 0.0
    luma_sumsq = 0.0
    luma_hist = np.zeros(256, dtype=np.int64)
    rgb8_bins = np.zeros(32 * 32 * 32, dtype=bool)
    alpha_ratios = []
    nonzero_ratios = []
    dark_ratios = []
    for view_idx in range(view_num):
        path = obj_dir / f"albedo_{view_idx + 1:03d}.png"
        arr = read_rgba(path)
        alpha = arr[..., 3] > 0
        alpha_ratios.append(float(alpha.mean()))
        if alpha.any():
            fg = arr[..., :3][alpha].astype(np.float32)
            fg_count += int(fg.shape[0])
            fg_sum += fg.sum(axis=0, dtype=np.float64)
            fg_sumsq += (fg.astype(np.float64) ** 2).sum(axis=0)
            luma = fg.mean(axis=1)
            luma_sum += float(luma.sum(dtype=np.float64))
            luma_sumsq += float((luma.astype(np.float64) ** 2).sum())
            luma_hist += np.bincount(np.rint(luma).astype(np.uint8), minlength=256)
            bins = (fg // 8).astype(np.int32)
            packed = bins[:, 0] * 1024 + bins[:, 1] * 32 + bins[:, 2]
            rgb8_bins[np.unique(packed)] = True
            nonzero_ratios.append(float((fg.sum(axis=1) > 0).mean()))
            dark_ratios.append(float((fg.mean(axis=1) <= 5.0).mean()))
        else:
            nonzero_ratios.append(0.0)
            dark_ratios.append(1.0)

    if fg_count > 0:
        fg_mean_rgb = fg_sum / fg_count
        fg_std_rgb = np.sqrt(np.maximum(fg_sumsq / fg_count - fg_mean_rgb ** 2, 0.0))
        fg_luma_mean = float(luma_sum / fg_count)
        fg_luma_std = float(np.sqrt(max(luma_sumsq / fg_count - fg_luma_mean ** 2, 0.0)))
        p95_idx = int(np.searchsorted(np.cumsum(luma_hist), int(np.ceil(fg_count * 0.95)), side="left"))
        fg_luma_p95 = float(min(p95_idx, 255))
        fg_unique_rounded = int(rgb8_bins.sum())
    else:
        fg_mean_rgb = np.zeros(3, dtype=np.float32)
        fg_std_rgb = np.zeros(3, dtype=np.float32)
        fg_luma_mean = 0.0
        fg_luma_std = 0.0
        fg_luma_p95 = 0.0
        fg_unique_rounded = 0

    black_silhouette_like = (
        fg_luma_mean <= 5.0
        and fg_luma_p95 <= 5.0
        and float(np.mean(nonzero_ratios)) <= 0.01
        and float(np.mean(alpha_ratios)) > 0.02
    )
    low_texture_like = (
        fg_luma_std <= 8.0
        and fg_unique_rounded <= 8
        and float(np.mean(alpha_ratios)) > 0.02
    )
    return {
        "object": obj_dir.name,
        "fg_luma_mean": fg_luma_mean,
        "fg_luma_std": fg_luma_std,
        "fg_luma_p95": fg_luma_p95,
        "fg_mean_r": float(fg_mean_rgb[0]),
        "fg_mean_g": float(fg_mean_rgb[1]),
        "fg_mean_b": float(fg_mean_rgb[2]),
        "fg_std_r": float(fg_std_rgb[0]),
        "fg_std_g": float(fg_std_rgb[1]),
        "fg_std_b": float(fg_std_rgb[2]),
        "fg_nonzero_ratio": float(np.mean(nonzero_ratios)),
        "fg_dark_ratio": float(np.mean(dark_ratios)),
        "alpha_ratio": float(np.mean(alpha_ratios)),
        "fg_unique_rgb8_bins": fg_unique_rounded,
        "black_silhouette_like": int(black_silhouette_like),
        "low_texture_like": int(low_texture_like),
    }


def official_composite(path: Path, size: int) -> Image.Image:
    image = Image.open(path).convert("RGBA").resize((size, size), Image.Resampling.BICUBIC)
    bg = Image.new("RGBA", image.size, (0, 255, 0, 255))
    bg.alpha_composite(image)
    return bg.convert("RGB")


def make_dashboard(out_dir: Path, gt_root: Path, rows: list[dict], view_id: int, size: int) -> None:
    ranked = sorted(rows, key=lambda r: (r["black_silhouette_like"], -r["fg_dark_ratio"], -r["fg_luma_mean"]), reverse=True)
    show = ranked[:54]
    cols = 6
    label_h = 54
    pad = 10
    w = cols * (size + pad) + pad
    rows_n = int(np.ceil(len(show) / cols))
    h = rows_n * (size + label_h + pad) + pad
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for idx, row in enumerate(show):
        x = pad + (idx % cols) * (size + pad)
        y = pad + (idx // cols) * (size + label_h + pad)
        obj_dir = gt_root / row["object"]
        image = official_composite(obj_dir / f"albedo_{view_id:03d}.png", size)
        canvas.paste(image, (x, y + label_h))
        marker = "BLACK" if row["black_silhouette_like"] else ("LOWTXT" if row["low_texture_like"] else "COLOR")
        lines = [
            marker,
            row["object"][:28],
            f"mean {row['fg_luma_mean']:.1f} std {row['fg_luma_std']:.1f}",
        ]
        for li, text in enumerate(lines):
            draw.text((x + 4, y + 4 + li * 14), text, fill=(0, 0, 0), font=font)
    canvas.save(out_dir / "gt_albedo_sanity_dashboard.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-root", default="datasets/google_scanned_objects/rendered_imgs/google_scanned_objects")
    parser.add_argument("--out", default="output/10_大狠劲视觉补图/153_OfficialMetricSanity_FullGSO")
    parser.add_argument("--view-num", type=int, default=20)
    parser.add_argument("--dashboard-view", type=int, default=1)
    parser.add_argument("--dashboard-size", type=int, default=160)
    args = parser.parse_args()

    gt_root = Path(args.gt_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [object_stats(p, args.view_num) for p in sorted(gt_root.iterdir()) if p.is_dir()]
    rows = sorted(rows, key=lambda r: (r["black_silhouette_like"], r["fg_dark_ratio"], -r["fg_luma_mean"]), reverse=True)

    fieldnames = list(rows[0].keys())
    with (out_dir / "gt_albedo_sanity.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    make_dashboard(out_dir, gt_root, rows, args.dashboard_view, args.dashboard_size)

    summary = {
        "object_count": len(rows),
        "black_silhouette_like_count": int(sum(r["black_silhouette_like"] for r in rows)),
        "low_texture_like_count": int(sum(r["low_texture_like"] for r in rows)),
        "black_silhouette_like_objects": [r["object"] for r in rows if r["black_silhouette_like"]],
        "lowest_luma_objects": [
            {
                "object": r["object"],
                "fg_luma_mean": r["fg_luma_mean"],
                "fg_luma_std": r["fg_luma_std"],
                "fg_nonzero_ratio": r["fg_nonzero_ratio"],
                "alpha_ratio": r["alpha_ratio"],
            }
            for r in sorted(rows, key=lambda x: x["fg_luma_mean"])[:12]
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "experiment_summary.md").write_text(
        "# Official Metric Sanity Scan\n\n"
        "Scans official GSO rendered albedo PNGs to see whether foreground RGB contains real color/texture "
        "or whether alpha/silhouette dominates the official RGB metrics.\n\n"
        f"- objects: `{summary['object_count']}`\n"
        f"- black silhouette-like: `{summary['black_silhouette_like_count']}`\n"
        f"- low-texture-like: `{summary['low_texture_like_count']}`\n\n"
        "Black silhouette-like objects:\n\n"
        + "\n".join(f"- `{name}`" for name in summary["black_silhouette_like_objects"])
        + "\n\nArtifacts:\n\n"
        "- `gt_albedo_sanity.csv`\n"
        "- `gt_albedo_sanity_dashboard.png`\n"
        "- `summary.json`\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
