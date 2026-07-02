#!/usr/bin/env python3
"""Export no-target surface-memory rollback views.

This script keeps a candidate inpainted view only when it is compatible with a
shared surface-memory render.  Otherwise it rolls the view back to a fallback
image.  The decision never reads target images; targets are copied only so the
existing mesh-proxy evaluator can score the exported view pack.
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


def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    weight = mask.astype(np.float32)
    return float((values * weight).sum() / max(float(weight.sum()), 1.0))


def parse_view_list(text: str | None) -> set[int]:
    if not text:
        return set()
    views: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            views.update(range(int(start), int(end) + 1))
        else:
            views.add(int(part))
    return views


def view_image_path(view_dir: Path, view_idx: int, suffix: str) -> Path:
    return view_dir / f"{view_idx}_{suffix}.png"


def make_preview(out_root: Path, rows: list[dict], view_num: int, cell: int = 156) -> None:
    labels = ["candidate", "fallback", "chosen", "memory"]
    label_w = 86
    header_h = 26
    canvas = Image.new("RGB", (label_w + len(labels) * cell, header_h + view_num * cell), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for col, label in enumerate(labels):
        draw.text((label_w + col * cell + 5, 7), label, fill=(0, 0, 0), font=font)

    for row in rows:
        view_idx = int(row["view_idx"])
        y = header_h + view_idx * cell
        mode = "rollback" if row["rolled_back"] else "keep"
        draw.text((6, y + cell // 2 - 8), f"v{view_idx:02d}", fill=(0, 0, 0), font=font)
        draw.text((6, y + cell // 2 + 8), mode, fill=(0, 0, 0), font=font)
        paths = [
            out_root / "diagnostics" / f"{view_idx}_candidate.png",
            out_root / "diagnostics" / f"{view_idx}_fallback.png",
            out_root / "views" / f"{view_idx}_inpainted.png",
            out_root / "diagnostics" / f"{view_idx}_memory.png",
        ]
        for col, path in enumerate(paths):
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(image, (label_w + col * cell, y))

    canvas.save(out_root / "surface_memory_rollback_preview.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-views", required=True)
    parser.add_argument("--fallback-views", required=True)
    parser.add_argument("--memory-renders", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--candidate-suffix", default="inpainted")
    parser.add_argument("--fallback-suffix", default="base")
    parser.add_argument("--memory-prefix", default="albedo_")
    parser.add_argument("--min-candidate-advantage", type=float, default=0.0,
                        help="Keep candidate only if fallback_mae - candidate_mae is at least this value.")
    parser.add_argument("--manual-rollback-views", default="",
                        help="Comma/range list, e.g. '4,7' or '0-2'. These views always use fallback.")
    parser.add_argument("--copy-from", choices=["candidate", "fallback"], default="candidate",
                        help="Where to copy target/mask/c_prior metadata from.")
    args = parser.parse_args()

    candidate_dir = Path(args.candidate_views)
    fallback_dir = Path(args.fallback_views)
    memory_dir = Path(args.memory_renders)
    out_root = Path(args.out)
    views_out = out_root / "views"
    diagnostics_out = out_root / "diagnostics"
    views_out.mkdir(parents=True, exist_ok=True)
    diagnostics_out.mkdir(parents=True, exist_ok=True)

    manual_rollback = parse_view_list(args.manual_rollback_views)
    metadata_dir = candidate_dir if args.copy_from == "candidate" else fallback_dir

    rows = []
    for view_idx in range(args.view_num):
        candidate_path = view_image_path(candidate_dir, view_idx, args.candidate_suffix)
        fallback_path = view_image_path(fallback_dir, view_idx, args.fallback_suffix)
        memory_path = memory_dir / f"{args.memory_prefix}{view_idx + 1:03d}.png"
        mask_path = view_image_path(metadata_dir, view_idx, "mask")

        candidate = load_rgb(candidate_path, args.size)
        fallback = load_rgb(fallback_path, args.size)
        memory = load_rgb(memory_path, args.size)
        unknown = load_mask(mask_path, args.size)

        candidate_mem = np.abs(candidate - memory).mean(axis=2)
        fallback_mem = np.abs(fallback - memory).mean(axis=2)
        edit_delta = np.abs(candidate - fallback).mean(axis=2)

        candidate_mem_mae = masked_mean(candidate_mem, unknown)
        fallback_mem_mae = masked_mean(fallback_mem, unknown)
        candidate_advantage = fallback_mem_mae - candidate_mem_mae
        rolled_back = view_idx in manual_rollback or candidate_advantage < args.min_candidate_advantage
        chosen = fallback if rolled_back else candidate

        save_rgb(chosen, views_out / f"{view_idx}_inpainted.png")
        save_rgb(candidate, diagnostics_out / f"{view_idx}_candidate.png")
        save_rgb(fallback, diagnostics_out / f"{view_idx}_fallback.png")
        save_rgb(memory, diagnostics_out / f"{view_idx}_memory.png")
        shutil.copy2(candidate_path, views_out / f"{view_idx}_candidate.png")
        shutil.copy2(fallback_path, views_out / f"{view_idx}_fallback.png")

        for suffix in ["target", "c_prior", "mask"]:
            src = view_image_path(metadata_dir, view_idx, suffix)
            if not src.exists():
                src = view_image_path(candidate_dir, view_idx, suffix)
            if not src.exists():
                src = view_image_path(fallback_dir, view_idx, suffix)
            shutil.copy2(src, views_out / f"{view_idx}_{suffix}.png")

        rows.append(
            {
                "view_idx": view_idx,
                "candidate_mem_mae_unknown": candidate_mem_mae,
                "fallback_mem_mae_unknown": fallback_mem_mae,
                "candidate_advantage_unknown": candidate_advantage,
                "edit_delta_unknown": masked_mean(edit_delta, unknown),
                "unknown_pixels": int((unknown > 0.5).sum()),
                "rolled_back": bool(rolled_back),
                "manual_rollback": view_idx in manual_rollback,
            }
        )

    with (out_root / "rollback_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "candidate_views": str(candidate_dir),
        "fallback_views": str(fallback_dir),
        "memory_renders": str(memory_dir),
        "views": str(views_out),
        "args": vars(args),
        "rolled_back_views": [int(row["view_idx"]) for row in rows if row["rolled_back"]],
        "mean_candidate_advantage_unknown": float(np.mean([row["candidate_advantage_unknown"] for row in rows])),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    make_preview(out_root, rows, args.view_num)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
