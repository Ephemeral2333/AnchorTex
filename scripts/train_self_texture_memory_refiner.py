#!/usr/bin/env python3
"""Self-supervised per-object texture-memory refiner.

The model never sees target images during training. It hides random known
regions in the object's own c_prior/SCN views, learns to reconstruct them from
surrounding texture, then applies the learned residual to real unknown regions.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_scn_view_residual_refiner import (
    SCNViewResidualRefiner,
    load_mask,
    load_rgb,
    masked_l1,
    sobel_gray,
    tensor_to_pil,
)


class SelfTextureDataset(Dataset):
    def __init__(self, views_dir: Path, view_num: int, size: int, samples_per_view: int, holdout_target: str) -> None:
        self.items = []
        self.size = size
        self.holdout_target = holdout_target
        for view_idx in range(view_num):
            base = load_rgb(views_dir / f"{view_idx}_inpainted.png", size)
            c_prior = load_rgb(views_dir / f"{view_idx}_c_prior.png", size)
            unknown = load_mask(views_dir / f"{view_idx}_mask.png", size)
            target = load_rgb(views_dir / f"{view_idx}_target.png", size)
            fg = ((c_prior.mean(dim=0, keepdim=True) > 0.02) | (base.mean(dim=0, keepdim=True) > 0.02)).float()
            known = (fg * (1.0 - unknown)).clamp(0, 1)
            for _ in range(samples_per_view):
                self.items.append(
                    {
                        "view_idx": view_idx,
                        "base": base,
                        "c_prior": c_prior,
                        "unknown": unknown,
                        "target": target,
                        "known": known,
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def _random_holdout(self, known: torch.Tensor) -> torch.Tensor:
        size = self.size
        mask = torch.zeros_like(known)
        for _ in range(10):
            h = int(torch.randint(max(8, size // 24), max(12, size // 8), ()).item())
            w = int(torch.randint(max(8, size // 24), max(12, size // 8), ()).item())
            y = int(torch.randint(0, max(1, size - h), ()).item())
            x = int(torch.randint(0, max(1, size - w), ()).item())
            patch = known[:, y : y + h, x : x + w]
            if patch.mean() > 0.65:
                mask[:, y : y + h, x : x + w] = 1.0
                break
        if mask.sum() < 1:
            valid = torch.nonzero(known[0] > 0.5, as_tuple=False)
            if valid.numel() > 0:
                pick = valid[torch.randint(0, valid.shape[0], (1,)).item()]
                y = int(pick[0].item())
                x = int(pick[1].item())
                r = max(4, size // 32)
                mask[:, max(0, y - r) : min(size, y + r), max(0, x - r) : min(size, x + r)] = 1.0
                mask = mask * known
        return mask

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        base = item["base"].clone()
        c_prior = item["c_prior"].clone()
        known = item["known"].clone()
        holdout = self._random_holdout(known)
        blur_base = F.avg_pool2d(base.unsqueeze(0), 17, stride=1, padding=8)[0]
        blur_prior = F.avg_pool2d(c_prior.unsqueeze(0), 17, stride=1, padding=8)[0]
        base_corrupt = base * (1.0 - holdout) + blur_base * holdout
        prior_corrupt = c_prior * (1.0 - holdout) + blur_prior * holdout
        cond = torch.cat([base_corrupt, prior_corrupt, holdout, base_corrupt - prior_corrupt], dim=0)
        target = item["target"] if self.holdout_target == "target_known" else c_prior
        return {
            "view_idx": item["view_idx"],
            "cond": cond,
            "base": base_corrupt,
            "target": target,
            "loss_mask": holdout,
            "real_base": item["base"],
            "real_c_prior": item["c_prior"],
            "real_unknown": item["unknown"],
            "real_target": item["target"],
        }


@torch.no_grad()
def evaluate_real(model: nn.Module, dataset: SelfTextureDataset, out_dir: Path, device: torch.device, step: int, size: int, view_num: int) -> dict:
    model.eval()
    views_dir = out_dir / f"step_{step:05d}" / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    for item in dataset.items:
        view_idx = int(item["view_idx"])
        if view_idx in seen:
            continue
        seen.add(view_idx)
        base = item["base"].unsqueeze(0).to(device)
        c_prior = item["c_prior"].unsqueeze(0).to(device)
        unknown = item["unknown"].unsqueeze(0).to(device)
        target = item["target"].unsqueeze(0).to(device)
        cond = torch.cat([base, c_prior, unknown, base - c_prior], dim=1)
        refined, residual = model(cond, base, unknown)
        for suffix, tensor in [
            ("inpainted", refined[0]),
            ("c_prior", c_prior[0]),
            ("target", target[0]),
            ("residual", residual[0].abs().amax(dim=0, keepdim=True).repeat(3, 1, 1)),
        ]:
            tensor_to_pil(tensor, size).save(views_dir / f"{view_idx}_{suffix}.png")
        Image.fromarray((unknown[0, 0].cpu().numpy() * 255).astype(np.uint8), mode="L").save(views_dir / f"{view_idx}_mask.png")
        rows.append(
            {
                "view_idx": view_idx,
                "mae_base_unknown": float(masked_l1(base, target, unknown).item()),
                "mae_refined_unknown": float(masked_l1(refined, target, unknown).item()),
                "mae_base_fg": float((base - target).abs().mean().item()),
                "mae_refined_fg": float((refined - target).abs().mean().item()),
            }
        )
    summary = {
        key: float(np.mean([r[key] for r in rows]))
        for key in rows[0]
        if key != "view_idx"
    }
    summary["step"] = step
    summary["views_dir"] = str(views_dir)
    model.train()
    return {"summary": summary, "rows": rows}


def make_preview(out_dir: Path, result: dict, source_views: Path, view_num: int) -> None:
    views_dir = Path(result["summary"]["views_dir"])
    font = ImageFont.load_default()
    cell = 180
    label_w = 75
    cols = ["SCN45", "refined", "target", "|residual|"]
    canvas = Image.new("RGB", (label_w + len(cols) * cell, 28 + view_num * (cell + 14)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(cols):
        draw.text((label_w + j * cell + 6, 8), label, fill=(0, 0, 0), font=font)
    for i in range(view_num):
        y = 28 + i * (cell + 14)
        draw.text((8, y + cell // 2), f"view {i:02d}", fill=(0, 0, 0), font=font)
        paths = [
            source_views / f"{i}_inpainted.png",
            views_dir / f"{i}_inpainted.png",
            views_dir / f"{i}_target.png",
            views_dir / f"{i}_residual.png",
        ]
        for j, path in enumerate(paths):
            img = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(img, (label_w + j * cell, y))
    canvas.save(out_dir / "self_texture_memory_preview.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train self-supervised object texture-memory refiner.")
    parser.add_argument("--views", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--samples-per-view", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--residual-scale", type=float, default=0.16)
    parser.add_argument("--grad-weight", type=float, default=0.1)
    parser.add_argument("--holdout-target", choices=["c_prior", "target_known"], default="c_prior",
                        help="Use c_prior or observed target colors on synthetic known-region holdouts.")
    parser.add_argument("--save-every", type=int, default=500)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = SelfTextureDataset(Path(args.views), args.view_num, args.size, args.samples_per_view, args.holdout_target)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    model = SCNViewResidualRefiner(width=args.width, residual_scale=args.residual_scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    last_eval = evaluate_real(model, dataset, out_dir, device, 0, args.size, args.view_num)
    print({"step": 0, **last_eval["summary"]}, flush=True)
    step = 0
    while step < args.max_steps:
        for batch in loader:
            if step >= args.max_steps:
                break
            cond = batch["cond"].to(device)
            base = batch["base"].to(device)
            target = batch["target"].to(device)
            loss_mask = batch["loss_mask"].to(device)
            refined, residual = model(cond, base, loss_mask)
            rgb = masked_l1(refined, target, loss_mask)
            grad = masked_l1(sobel_gray(refined), sobel_gray(target), F.max_pool2d(loss_mask, 3, 1, 1))
            reg = (residual.abs() * loss_mask).mean()
            loss = rgb + args.grad_weight * grad + 0.02 * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                print({"step": step, "loss": float(loss.item()), "rgb": float(rgb.item()), "grad": float(grad.item())}, flush=True)
            if step % args.save_every == 0 or step == args.max_steps:
                last_eval = evaluate_real(model, dataset, out_dir, device, step, args.size, args.view_num)
                print({"eval": last_eval["summary"]}, flush=True)

    make_preview(out_dir, last_eval, Path(args.views), args.view_num)
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=last_eval["rows"][0].keys())
        writer.writeheader()
        writer.writerows(last_eval["rows"])
    (out_dir / "summary.json").write_text(json.dumps(last_eval["summary"], indent=2), encoding="utf-8")
    (out_dir / "experiment_summary.md").write_text(
        "# Self Texture Memory Refiner\n\n"
        f"- source views: `{args.views}`\n"
        f"- final unknown: base `{last_eval['summary']['mae_base_unknown']:.6f}`, refined `{last_eval['summary']['mae_refined_unknown']:.6f}`\n"
        f"- refined views: `{last_eval['summary']['views_dir']}`\n",
        encoding="utf-8",
    )
    print(json.dumps(last_eval["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
