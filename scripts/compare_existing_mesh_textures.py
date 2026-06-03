#!/usr/bin/env python3
"""Render existing textured meshes from identical cameras and make a montage."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import nvdiffrast.torch as dr
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_surface_fusion import render_mesh_views


def parse_entry(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("entries must be label=/path/to/models")
    label, path = value.split("=", 1)
    return label, Path(path)


def composite_on_black(path: Path, size: int) -> Image.Image:
    image = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
    bg.alpha_composite(image)
    return bg.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)


def make_montage(out_dir: Path, entries: list[tuple[str, Path]], view_num: int, cell: int) -> None:
    font = ImageFont.load_default()
    label_w = 70
    header_h = 28
    row_h = cell + 16
    canvas = Image.new("RGB", (label_w + len(entries) * cell, header_h + view_num * row_h), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (label, _) in enumerate(entries):
        draw.text((label_w + col * cell + 6, 8), label, fill=(0, 0, 0), font=font)
    for view_idx in range(view_num):
        y = header_h + view_idx * row_h
        draw.text((8, y + cell // 2), f"view {view_idx:02d}", fill=(0, 0, 0), font=font)
        for col, (label, _) in enumerate(entries):
            rendered = out_dir / label / "rendered_albedo" / f"albedo_{view_idx + 1:03d}.png"
            canvas.paste(composite_on_black(rendered, cell), (label_w + col * cell, y))
    canvas.save(out_dir / "mesh_texture_comparison.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--camera-distribution", default="fibonacci_sphere")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cell", type=int, default=176)
    parser.add_argument("entry", nargs="+", type=parse_entry, help="label=/path/to/models")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for nvdiffrast mesh rendering.")
    glctx = dr.RasterizeCudaContext(device=device)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, mesh_dir in args.entry:
        label_dir = out_dir / label
        render_dir = label_dir / "rendered_albedo"
        if render_dir.exists():
            shutil.rmtree(render_dir)
        render_mesh_views(mesh_dir, render_dir, args.view_num, args.camera_distribution, device, glctx)

    make_montage(out_dir, args.entry, args.view_num, args.cell)
    print(out_dir / "mesh_texture_comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
