#!/usr/bin/env python3
"""Export no-target hybrid views from SCN and residual-refined views.

The gate is computed from a shared surface-memory render rather than the target:

    hybrid = base_scn + gate * (residual_view - base_scn)

This is a fast test-time accept/reject gate for residual edits.  It is meant to
answer whether residual details can be kept only where they stay compatible with
the current surface texture memory.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_rgb(path: Path, size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(image).astype(np.float32) / 255.0


def load_mask(path: Path, size: int) -> np.ndarray:
    image = Image.open(path).convert("L").resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(image).astype(np.float32) / 255.0


def save_rgb(arr: np.ndarray, path: Path) -> None:
    Image.fromarray((arr.clip(0, 1) * 255).round().astype(np.uint8), "RGB").save(path)


def save_gray(arr: np.ndarray, path: Path) -> None:
    Image.fromarray((arr.clip(0, 1) * 255).round().astype(np.uint8), "L").save(path)


def sobel_mag(rgb: np.ndarray) -> np.ndarray:
    gray = rgb.mean(axis=2)
    gx = np.pad(np.abs(gray[:, 1:] - gray[:, :-1]), ((0, 0), (0, 1)))
    gy = np.pad(np.abs(gray[1:, :] - gray[:-1, :]), ((0, 1), (0, 0)))
    mag = gx + gy
    scale = max(float(np.quantile(mag, 0.90)), 1e-4)
    return np.clip(mag / scale, 0.0, 2.0) / 2.0


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def make_gate(
    base: np.ndarray,
    residual: np.ndarray,
    memory: np.ndarray,
    unknown: np.ndarray,
    *,
    color_sigma: float,
    color_margin: float,
    detail_strength: float,
    detail_margin: float,
    detail_sigma: float,
    min_gate: float,
    max_gate: float,
) -> tuple[np.ndarray, dict[str, float]]:
    base_mem = np.abs(base - memory).mean(axis=2)
    residual_mem = np.abs(residual - memory).mean(axis=2)
    residual_delta = np.abs(residual - base).mean(axis=2)

    closer_score = sigmoid((base_mem - residual_mem + color_margin) / max(color_sigma, 1e-6))
    color_guard = np.exp(-np.maximum(residual_mem - base_mem - color_margin, 0.0) / max(color_sigma, 1e-6))

    detail_gain = sobel_mag(residual) - sobel_mag(base)
    detail_score = sigmoid((detail_gain - detail_margin) / max(detail_sigma, 1e-6))

    gate_unknown = color_guard * np.maximum(closer_score, detail_strength * detail_score)
    gate_unknown = np.clip(gate_unknown, min_gate, max_gate)
    gate = unknown * gate_unknown

    return gate, {
        "gate_unknown_mean": float((gate * unknown).sum() / max(float(unknown.sum()), 1.0)),
        "closer_score_unknown_mean": float((closer_score * unknown).sum() / max(float(unknown.sum()), 1.0)),
        "color_guard_unknown_mean": float((color_guard * unknown).sum() / max(float(unknown.sum()), 1.0)),
        "detail_gain_unknown_mean": float((detail_gain * unknown).sum() / max(float(unknown.sum()), 1.0)),
        "residual_delta_unknown_mean": float((residual_delta * unknown).sum() / max(float(unknown.sum()), 1.0)),
    }


def make_preview(out_dir: Path, rows: list[dict], view_num: int, cell: int = 160) -> None:
    labels = ["base", "residual", "hybrid", "memory", "gate"]
    label_w = 72
    header_h = 26
    canvas = Image.new("RGB", (label_w + len(labels) * cell, header_h + view_num * cell), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for col, label in enumerate(labels):
        draw.text((label_w + col * cell + 5, 7), label, fill=(0, 0, 0), font=font)
    for view_idx in range(view_num):
        y = header_h + view_idx * cell
        draw.text((8, y + cell // 2), f"view {view_idx:02d}", fill=(0, 0, 0), font=font)
        paths = [
            out_dir / f"{view_idx}_base.png",
            out_dir / f"{view_idx}_residual_source.png",
            out_dir / f"{view_idx}_inpainted.png",
            out_dir / f"{view_idx}_memory.png",
            out_dir / f"{view_idx}_gate.png",
        ]
        for col, path in enumerate(paths):
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(image, (label_w + col * cell, y))
    canvas.save(out_dir.parent / "surface_memory_hybrid_preview.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-views", required=True)
    parser.add_argument("--residual-views", required=True)
    parser.add_argument("--memory-renders", required=True,
                        help="Directory containing albedo_001.png ... rendered from the current surface memory.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--color-sigma", type=float, default=0.03)
    parser.add_argument("--color-margin", type=float, default=0.015)
    parser.add_argument("--detail-strength", type=float, default=0.65)
    parser.add_argument("--detail-margin", type=float, default=0.02)
    parser.add_argument("--detail-sigma", type=float, default=0.08)
    parser.add_argument("--min-gate", type=float, default=0.0)
    parser.add_argument("--max-gate", type=float, default=1.0)
    args = parser.parse_args()

    base_dir = Path(args.base_views)
    residual_dir = Path(args.residual_views)
    memory_dir = Path(args.memory_renders)
    out_root = Path(args.out)
    views_out = out_root / "views"
    views_out.mkdir(parents=True, exist_ok=True)

    rows = []
    for view_idx in range(args.view_num):
        base = load_rgb(base_dir / f"{view_idx}_inpainted.png", args.size)
        residual = load_rgb(residual_dir / f"{view_idx}_inpainted.png", args.size)
        memory = load_rgb(memory_dir / f"albedo_{view_idx + 1:03d}.png", args.size)
        unknown = load_mask(base_dir / f"{view_idx}_mask.png", args.size)

        gate, stats = make_gate(
            base,
            residual,
            memory,
            unknown,
            color_sigma=args.color_sigma,
            color_margin=args.color_margin,
            detail_strength=args.detail_strength,
            detail_margin=args.detail_margin,
            detail_sigma=args.detail_sigma,
            min_gate=args.min_gate,
            max_gate=args.max_gate,
        )
        hybrid = np.clip(base + gate[..., None] * (residual - base), 0.0, 1.0)

        save_rgb(hybrid, views_out / f"{view_idx}_inpainted.png")
        save_rgb(base, views_out / f"{view_idx}_base.png")
        save_rgb(residual, views_out / f"{view_idx}_residual_source.png")
        save_rgb(memory, views_out / f"{view_idx}_memory.png")
        save_gray(gate, views_out / f"{view_idx}_gate.png")

        for suffix in ["target", "c_prior", "mask"]:
            src = base_dir / f"{view_idx}_{suffix}.png"
            if not src.exists():
                src = residual_dir / f"{view_idx}_{suffix}.png"
            shutil.copy2(src, views_out / f"{view_idx}_{suffix}.png")

        rows.append({"view_idx": view_idx, **stats})

    make_preview(views_out, rows, args.view_num)
    with (out_root / "gate_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "base_views": str(base_dir),
        "residual_views": str(residual_dir),
        "memory_renders": str(memory_dir),
        "views": str(views_out),
        "args": vars(args),
        "mean_gate_unknown": float(np.mean([r["gate_unknown_mean"] for r in rows])),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
