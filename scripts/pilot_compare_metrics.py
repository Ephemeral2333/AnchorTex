#!/usr/bin/env python3
"""Per-object PSNR/LPIPS comparison of one or more eval roots against GT renders."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import PIL.Image
import torch


def load_views(obj_dir: Path) -> torch.Tensor:
    files = sorted(obj_dir.glob("albedo_*.png"))
    imgs = []
    for f in files:
        arr = np.asarray(PIL.Image.open(f).convert("RGB")).astype(np.float32) / 255.0
        imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(imgs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", required=True, help="label=path pairs")
    parser.add_argument("--objects", nargs="+", required=True)
    parser.add_argument(
        "--gt-root",
        default="datasets/google_scanned_objects/rendered_imgs_vflip_false",
    )
    parser.add_argument("--cls-id", default="google_scanned_objects")
    args = parser.parse_args()

    import lpips

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device)

    roots = [r.split("=", 1) for r in args.roots]
    print(f"{'object':<45} {'root':<12} {'PSNR':>7} {'LPIPS':>7}")
    for obj in args.objects:
        gt = load_views(Path(args.gt_root) / args.cls_id / obj).to(device)
        for label, root in roots:
            pred_dir = Path(root) / "rendered_imgs" / args.cls_id / obj
            if not pred_dir.exists():
                print(f"{obj:<45} {label:<12} {'-':>7} {'-':>7}")
                continue
            pred = load_views(pred_dir).to(device)
            n = min(len(pred), len(gt))
            mse = ((pred[:n] - gt[:n]) ** 2).mean().item()
            psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
            with torch.no_grad():
                lp = loss_fn(pred[:n] * 2 - 1, gt[:n] * 2 - 1).mean().item()
            print(f"{obj:<45} {label:<12} {psnr:7.3f} {lp:7.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
