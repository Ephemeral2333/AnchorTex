#!/usr/bin/env python3
"""Render existing textured meshes from identical cameras and make a montage."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import nvdiffrast.torch as dr
import numpy as np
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


def object_crop_box(images: list[Image.Image], pad: int) -> tuple[int, int, int, int]:
    boxes = []
    for image in images:
        arr = np.asarray(image.convert("RGB"))
        mask = arr.mean(axis=2) > 8
        ys, xs = np.where(mask)
        if len(xs) == 0:
            boxes.append((0, 0, image.width, image.height))
            continue
        boxes.append(
            (
                max(0, int(xs.min()) - pad),
                max(0, int(ys.min()) - pad),
                min(image.width, int(xs.max()) + pad),
                min(image.height, int(ys.max()) + pad),
            )
        )
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def make_zoom_montage(out_dir: Path, entries: list[tuple[str, Path]], zoom_views: list[int], cell: int, pad: int) -> None:
    if not zoom_views:
        return
    font = ImageFont.load_default()
    label_w = 70
    header_h = 28
    row_h = cell + 16
    canvas = Image.new("RGB", (label_w + len(entries) * cell, header_h + len(zoom_views) * row_h), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (label, _) in enumerate(entries):
        draw.text((label_w + col * cell + 6, 8), label, fill=(0, 0, 0), font=font)
    for row, view_idx in enumerate(zoom_views):
        y = header_h + row * row_h
        draw.text((8, y + cell // 2), f"view {view_idx:02d}", fill=(0, 0, 0), font=font)
        images = [
            composite_on_black(out_dir / label / "rendered_albedo" / f"albedo_{view_idx + 1:03d}.png", 512)
            for label, _ in entries
        ]
        box = object_crop_box(images, pad)
        for col, image in enumerate(images):
            crop = image.crop(box)
            crop.thumbnail((cell, cell), Image.Resampling.BICUBIC)
            tile = Image.new("RGB", (cell, cell), "black")
            tile.paste(crop, ((cell - crop.width) // 2, (cell - crop.height) // 2))
            canvas.paste(tile, (label_w + col * cell, y))
    canvas.save(out_dir / "mesh_texture_zoom_comparison.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--camera-distribution", default="fibonacci_sphere")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cell", type=int, default=176)
    parser.add_argument("--zoom-views", nargs="*", type=int, default=[],
                        help="Optional zero-indexed views to crop and enlarge into mesh_texture_zoom_comparison.png.")
    parser.add_argument("--zoom-cell", type=int, default=280)
    parser.add_argument("--zoom-pad", type=int, default=18)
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
    make_zoom_montage(out_dir, args.entry, args.zoom_views, args.zoom_cell, args.zoom_pad)
    print(out_dir / "mesh_texture_comparison.png")
    if args.zoom_views:
        print(out_dir / "mesh_texture_zoom_comparison.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
