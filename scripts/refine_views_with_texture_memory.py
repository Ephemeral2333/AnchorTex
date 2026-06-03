#!/usr/bin/env python3
"""Refine generated views by transferring high-frequency texture memory.

This is a fast, non-training diagnostic: keep SCN/PointDreamer colors as the
low-frequency base, and inject only high-frequency residuals from the object's
own c_prior texture into unknown regions.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


def load_rgb(path: Path, size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)).astype(np.float32) / 255.0


def load_mask(path: Path, size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.Resampling.NEAREST)).astype(np.float32) / 255.0


def save_rgb(image: np.ndarray, path: Path) -> None:
    Image.fromarray((image.clip(0, 1) * 255).astype(np.uint8), mode="RGB").save(path)


def blur_rgb(image: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter(image, sigma=(sigma, sigma, 0.0))


def refine_one(c_prior: np.ndarray, inpainted: np.ndarray, unknown: np.ndarray, variant: dict) -> np.ndarray:
    mask = unknown[..., None]
    sigma = float(variant["sigma"])
    strength = float(variant["strength"])
    mode = variant["mode"]

    c_low = blur_rgb(c_prior, sigma)
    i_low = blur_rgb(inpainted, sigma)
    c_high = c_prior - c_low
    i_high = inpainted - i_low

    if mode == "vector_high":
        proposal = inpainted + strength * c_high
    elif mode == "luma_high":
        c_luma = c_high.mean(axis=2, keepdims=True)
        color_axis = c_prior - c_prior.mean(axis=2, keepdims=True)
        axis_norm = np.maximum(np.abs(color_axis).mean(axis=2, keepdims=True), 1e-4)
        proposal = inpainted + strength * c_luma * color_axis / axis_norm
    elif mode == "freq_swap":
        proposal = i_low + i_high * 0.25 + strength * c_high
    elif mode == "contrast_match":
        proposal = i_low + i_high * (1.0 + strength) + 0.35 * strength * c_high
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    # Keep known pixels untouched and softly gate the unknown boundary.
    return inpainted * (1.0 - mask) + proposal.clip(0, 1) * mask


def metrics_for_views(view_dir: Path, view_num: int, size: int) -> dict:
    unknown_errs = []
    fg_errs = []
    for i in range(view_num):
        pred = load_rgb(view_dir / f"{i}_inpainted.png", size)
        target = load_rgb(view_dir / f"{i}_target.png", size)
        unknown = load_mask(view_dir / f"{i}_mask.png", size) > 0.5
        fg = target.mean(axis=2) > 0.02
        err = np.abs(pred - target).mean(axis=2)
        unknown_errs.append(float(err[unknown].mean()))
        fg_errs.append(float(err[fg].mean()))
    return {
        "mae_unknown": float(np.mean(unknown_errs)),
        "mae_fg": float(np.mean(fg_errs)),
    }


def make_preview(out_dir: Path, variant_rows: list[dict], source_views: Path, view_num: int, size: int) -> None:
    rows_to_show = [variant_rows[0]] + sorted(variant_rows[1:], key=lambda r: r["mae_unknown"])[:6]
    font = ImageFont.load_default()
    cell = 170
    label_w = 75
    header_h = 28
    cols = ["SCN45", "c_prior", "target"] + [r["variant"] for r in rows_to_show]
    canvas = Image.new("RGB", (label_w + len(cols) * cell, header_h + view_num * (cell + 14)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(cols):
        draw.text((label_w + j * cell + 5, 8), label[:24], fill=(0, 0, 0), font=font)
    for i in range(view_num):
        y = header_h + i * (cell + 14)
        draw.text((8, y + cell // 2), f"view {i:02d}", fill=(0, 0, 0), font=font)
        paths = [
            source_views / f"{i}_inpainted.png",
            source_views / f"{i}_c_prior.png",
            source_views / f"{i}_target.png",
        ]
        paths += [Path(r["views_dir"]) / f"{i}_inpainted.png" for r in rows_to_show]
        for j, path in enumerate(paths):
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(image, (label_w + j * cell, y))
    canvas.save(out_dir / "texture_memory_view_refine_comparison.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="Refine inpainted views with high-frequency texture memory.")
    parser.add_argument("--views", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    source_views = Path(args.views)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = [{"variant": "baseline_scn45", "mode": "none", "sigma": 0.0, "strength": 0.0}]
    for mode in ["vector_high", "luma_high", "freq_swap", "contrast_match"]:
        for sigma in [2.0, 4.0, 7.0, 11.0]:
            for strength in [0.2, 0.35, 0.5, 0.75, 1.0]:
                variants.append({
                    "variant": f"{mode}_s{sigma:g}_k{strength:g}".replace(".", "p"),
                    "mode": mode,
                    "sigma": sigma,
                    "strength": strength,
                })

    rows = []
    for variant in variants:
        variant_dir = out_dir / variant["variant"] / "views"
        variant_dir.mkdir(parents=True, exist_ok=True)
        for i in range(args.view_num):
            for suffix in ["c_prior", "mask", "target"]:
                shutil.copy2(source_views / f"{i}_{suffix}.png", variant_dir / f"{i}_{suffix}.png")
            if variant["mode"] == "none":
                shutil.copy2(source_views / f"{i}_inpainted.png", variant_dir / f"{i}_inpainted.png")
                continue
            c_prior = load_rgb(source_views / f"{i}_c_prior.png", args.size)
            inpainted = load_rgb(source_views / f"{i}_inpainted.png", args.size)
            unknown = load_mask(source_views / f"{i}_mask.png", args.size)
            refined = refine_one(c_prior, inpainted, unknown, variant)
            save_rgb(refined, variant_dir / f"{i}_inpainted.png")

        row = dict(variant)
        row.update(metrics_for_views(variant_dir, args.view_num, args.size))
        row["views_dir"] = str(variant_dir)
        rows.append(row)
        print(row, flush=True)

    with (out_dir / "texture_memory_view_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    best = min(rows, key=lambda r: r["mae_unknown"])
    make_preview(out_dir, rows, source_views, args.view_num, args.size)
    (out_dir / "summary.json").write_text(json.dumps({"best": best, "rows": rows}, indent=2), encoding="utf-8")
    (out_dir / "experiment_summary.md").write_text(
        "# Texture Memory View Refinement\n\n"
        f"- source views: `{source_views}`\n"
        f"- best: `{best['variant']}` unknown `{best['mae_unknown']:.6f}`\n\n"
        "Artifacts:\n\n- `texture_memory_view_refine_comparison.png`\n- `texture_memory_view_metrics.csv`\n",
        encoding="utf-8",
    )
    print(json.dumps({"best": best}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
