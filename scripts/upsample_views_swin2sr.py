#!/usr/bin/env python3
"""Upsample multi-view inpainted PNGs with Swin2SR (deterministic classical SR).

Writes an external-views root compatible with run_dataset_recon_batch.py:
  <out-root>/<object>/views/{i}_inpainted.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


DEFAULT_OBJECTS = [
    "Crosley_Alarm_Clock_Vintage_Metal",
    "Threshold_Porcelain_Teapot_White",
    "Tag_Dishtowel_18_x_26",
]


def load_swin2sr(model_id: str, device: str):
    from transformers import AutoImageProcessor, Swin2SRForImageSuperResolution

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = Swin2SRForImageSuperResolution.from_pretrained(model_id).to(device).eval()
    return processor, model


@torch.no_grad()
def upscale_pil(processor, model, image: Image.Image, device: str) -> Image.Image:
    inputs = processor(image, return_tensors="pt").to(device)
    out = model(**inputs).reconstruction.clamp(0, 1)  # [1,3,H,W]
    arr = (out[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src-root",
        default="output/10_大狠劲视觉补图/180_SyncDDNMFull54/sync_ddnm_full54",
        help="Run dirs containing others/{i}_inpainted.png",
    )
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--objects", nargs="+", default=DEFAULT_OBJECTS)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--model-id", default="caidas/swin2SR-classical-sr-x4-64")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--suffix-hint", default="", help="Optional substring to pick src run dir")
    args = parser.parse_args()

    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    print(f"[sr] loading {args.model_id}", flush=True)
    processor, model = load_swin2sr(args.model_id, args.device)

    for name in tqdm(args.objects):
        runs = sorted(src_root.glob(f"{name}_*"))
        if args.suffix_hint:
            runs = [r for r in runs if args.suffix_hint in r.name]
        if not runs:
            print(f"[skip] missing src for {name}")
            continue
        src = runs[0]
        dst_views = out_root / name / "views"
        dst_views.mkdir(parents=True, exist_ok=True)
        for i in range(args.view_num):
            src_img = src / "others" / f"{i}_inpainted.png"
            if not src_img.exists():
                raise FileNotFoundError(src_img)
            img = Image.open(src_img).convert("RGB")
            # Drop alpha if present in RGBA exports.
            up = upscale_pil(processor, model, img, args.device)
            up.save(dst_views / f"{i}_inpainted.png")
        print(f"[sr] {name}: {img.size} -> {up.size}")

    print(f"[done] {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
