#!/usr/bin/env python3
"""Render one GSO object with texture V flip on/off for GT sanity checks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nvdiffrast
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.camera_utils import create_cameras, render_textured_mesh


def composite_white(path: Path) -> Image.Image:
    image = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    background.alpha_composite(image)
    return background.convert("RGB")


def dark_ratio(path: Path) -> tuple[int, int, float]:
    arr = np.array(Image.open(path).convert("RGBA"))
    mask = arr[..., 3] > 0
    lum = arr[..., :3].mean(axis=2)
    dark = int(((lum < 20) & mask).sum())
    visible = int(mask.sum())
    return dark, visible, dark / max(1, visible)


def make_tile(label: str, path: Path, is_render: bool) -> Image.Image:
    image = composite_white(path) if is_render else Image.open(path).convert("RGB")
    image.thumbnail((320, 320), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (350, 390), (248, 248, 248))
    tile.paste(image, ((350 - image.width) // 2, 50 + (320 - image.height) // 2))
    draw = ImageDraw.Draw(tile)
    draw.multiline_text((10, 10), label, fill=(20, 20, 20))
    return tile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", default="Squirrel")
    parser.add_argument("--view", type=int, default=1)
    parser.add_argument("--out-dir", default="output/10_大狠劲视觉补图/168_NoGTVertexRouterFull54/visualizations/debug_squirrel_raw/flip_check")
    parser.add_argument("--res", type=int, default=1024)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    object_name = args.object
    mesh = Path("datasets/google_scanned_objects/meshes/google_scanned_objects") / object_name / "meshes" / "model.obj"
    existing_gt = Path("datasets/google_scanned_objects/rendered_imgs/google_scanned_objects") / object_name / f"albedo_{args.view:03d}.png"
    thumbnail = Path("datasets/google_scanned_objects/meshes/google_scanned_objects") / object_name / "thumbnails" / "0.jpg"

    device = torch.device("cuda")
    try:
        glctx = nvdiffrast.torch.RasterizeGLContext(False, device=device)
    except Exception:
        glctx = nvdiffrast.torch.RasterizeCudaContext(device=device)

    cameras, _, _, _ = create_cameras(
        num_views=20,
        distance=1.6,
        res=args.res,
        device=device,
        distribution="self_defined",
    )
    camera = cameras[args.view - 1]

    rendered: list[tuple[str, Path]] = []
    for flip in (True, False):
        label = f"flip_{str(flip).lower()}"
        save_dir = out_dir / label
        render_textured_mesh(str(mesh), [camera], device, str(save_dir), save=True, glctx=glctx, texture_flip_v=flip)
        rendered.append((f"render texture_flip_v={flip}", save_dir / "albedo_001.png"))

    rows = [("existing rendered GT", existing_gt), *rendered]
    for label, path in rows:
        dark, visible, ratio = dark_ratio(path)
        print(f"{label}: dark<20={dark} visible={visible} ratio={ratio:.6f} path={path}")

    tiles = []
    for label, path in rows:
        _, _, ratio = dark_ratio(path)
        tiles.append(make_tile(f"{label}\ndark<20 ratio: {ratio:.3f}", path, is_render=True))
    if thumbnail.exists():
        tiles.append(make_tile("GSO thumbnail 0", thumbnail, is_render=False))

    sheet = Image.new("RGB", (350 * len(tiles), 390), (255, 255, 255))
    for idx, tile in enumerate(tiles):
        sheet.paste(tile, (350 * idx, 0))
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / f"{object_name}_view{args.view:03d}_texture_flip_check.png"
    sheet.save(sheet_path)
    print(f"sheet={sheet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
