#!/usr/bin/env python3
"""Compute official-style per-object LPIPS/PSNR/SSIM for rendered roots."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from torchvision.transforms import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.run_evaluation import imread  # noqa: E402
from utils.metric_utils.psnr_ssmi import calculate_psnr_batch, calculate_ssim_batch  # noqa: E402


def load_views(root: Path, object_name: str, view_num: int, size: int) -> torch.Tensor:
    views = []
    obj_dir = root / "google_scanned_objects" / object_name
    for view_id in range(view_num):
        path = obj_dir / f"albedo_{view_id + 1:03d}.png"
        if not path.exists():
            path = obj_dir / f"color_{view_id + 1:03d}.png"
        image = torch.tensor(imread(path))
        if image.shape[1] != size:
            image = transforms.Resize((size, size))(image)
        views.append(image)
    return torch.stack(views).float()


def eval_object(lpips_fn, gt_root: Path, pred_root: Path, object_name: str, view_num: int, size: int, device: torch.device) -> dict:
    gt = load_views(gt_root, object_name, view_num, size)
    pred = load_views(pred_root, object_name, view_num, size)
    with torch.no_grad():
        lp = lpips_fn(pred.to(device) * 2.0 - 1.0, gt.to(device) * 2.0 - 1.0).mean().item()
    gt_np = (gt.numpy() * 255.0).round().astype(np.uint8).transpose(0, 2, 3, 1)
    pred_np = (pred.numpy() * 255.0).round().astype(np.uint8).transpose(0, 2, 3, 1)
    return {
        "object_name": object_name,
        "lpips": float(lp),
        "psnr": float(calculate_psnr_batch(gt_np, pred_np, border=0)),
        "ssim": float(calculate_ssim_batch(gt_np, pred_np, border=0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-root", default="datasets/google_scanned_objects/rendered_imgs")
    parser.add_argument("--pred-root", action="append", required=True, help="Rendered root containing google_scanned_objects/<object>/albedo_001.png.")
    parser.add_argument("--label", action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=20)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if len(args.pred_root) != len(args.label):
        raise ValueError("--pred-root and --label counts must match.")
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
    rows = []
    for label, pred_root_str in zip(args.label, args.pred_root):
        pred_root = Path(pred_root_str)
        objects = sorted(p.name for p in (pred_root / "google_scanned_objects").iterdir() if p.is_dir())
        for object_name in tqdm(objects, desc=label):
            row = eval_object(lpips_fn, Path(args.gt_root), pred_root, object_name, args.view_num, args.size, device)
            row["label"] = label
            row["pred_root"] = str(pred_root)
            rows.append(row)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["label", "object_name", "lpips", "psnr", "ssim", "pred_root"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] wrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
