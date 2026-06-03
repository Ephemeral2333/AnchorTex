#!/usr/bin/env python3
"""Export PointDreamer-compatible eval views from adapter training buffers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def chw_to_image(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr.transpose(1, 2, 0), 0.0, 1.0)
    return Image.fromarray((arr * 255.0).round().astype(np.uint8), "RGB")


def mask_to_image(arr: np.ndarray) -> Image.Image:
    arr = (arr[0] > 0.5).astype(np.uint8) * 255
    return Image.fromarray(arr, "L")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export eval views from surface adapter buffers.")
    parser.add_argument("--buffer", required=True, help="Path to adapter_training_buffers.npz.")
    parser.add_argument("--out", required=True, help="Output views directory.")
    parser.add_argument("--inpainted-key", default="c_prior", choices=["c_prior", "sparse_rgb", "dense_rgb_gt"])
    parser.add_argument("--inpainted-views-dir", default=None,
                        help="Optional existing views dir whose {i}_inpainted.png files override --inpainted-key.")
    parser.add_argument("--mask-mode", default="unknown", choices=["unknown", "foreground"])
    args = parser.parse_args()

    buffer_path = Path(args.buffer)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(buffer_path)
    view_num = int(data["dense_rgb_gt"].shape[0])
    external = Path(args.inpainted_views_dir) if args.inpainted_views_dir else None

    for i in range(view_num):
        if external is not None:
            Image.open(external / f"{i}_inpainted.png").convert("RGB").resize((256, 256), Image.Resampling.BICUBIC).save(out / f"{i}_inpainted.png")
        else:
            chw_to_image(data[args.inpainted_key][i]).save(out / f"{i}_inpainted.png")
        chw_to_image(data["dense_rgb_gt"][i]).save(out / f"{i}_target.png")
        fg = data["foreground_mask"][i]
        if args.mask_mode == "foreground":
            mask = fg
        else:
            mask = fg * (1.0 - data["known_mask"][i])
        mask_to_image(mask).save(out / f"{i}_mask.png")
        if "c_prior" in data:
            chw_to_image(data["c_prior"][i]).save(out / f"{i}_c_prior.png")

    meta = {
        "buffer": str(buffer_path),
        "inpainted_key": args.inpainted_key,
        "inpainted_views_dir": args.inpainted_views_dir,
        "mask_mode": args.mask_mode,
        "view_num": view_num,
    }
    (out.parent / "eval_view_export_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
