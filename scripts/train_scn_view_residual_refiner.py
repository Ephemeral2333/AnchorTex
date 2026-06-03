#!/usr/bin/env python3
"""Train a tiny residual refiner on SCN inpainted views.

Input: SCN inpainted view + c_prior + unknown mask.
Output: a bounded RGB residual applied only to unknown pixels.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.utils.data import DataLoader, Dataset


def load_rgb(path: Path, size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    return torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)


def load_mask(path: Path, size: int) -> torch.Tensor:
    image = Image.open(path).convert("L").resize((size, size), Image.Resampling.NEAREST)
    return torch.from_numpy((np.asarray(image).astype(np.float32) / 255.0)[None])


class ViewResidualDataset(Dataset):
    def __init__(self, views_dir: Path | list[Path], view_num: int, size: int) -> None:
        self.samples = []
        view_dirs = [views_dir] if isinstance(views_dir, Path) else views_dir
        for object_idx, root in enumerate(view_dirs):
            object_name = root.parent.name
            for view_idx in range(view_num):
                inpainted = load_rgb(root / f"{view_idx}_inpainted.png", size)
                c_prior = load_rgb(root / f"{view_idx}_c_prior.png", size)
                target = load_rgb(root / f"{view_idx}_target.png", size)
                unknown = load_mask(root / f"{view_idx}_mask.png", size)
                self.samples.append(
                    {
                        "object_idx": object_idx,
                        "object_name": object_name,
                        "view_idx": view_idx,
                        "cond": torch.cat([inpainted, c_prior, unknown, inpainted - c_prior], dim=0),
                        "base": inpainted,
                        "target": target,
                        "unknown": unknown,
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SCNViewResidualRefiner(nn.Module):
    def __init__(self, in_channels: int = 10, width: int = 64, residual_scale: float = 0.25) -> None:
        super().__init__()
        self.residual_scale = residual_scale
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            ResBlock(width),
            ResBlock(width),
            ResBlock(width),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, 3, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, cond: torch.Tensor, base: torch.Tensor, unknown: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = torch.tanh(self.net(cond)) * self.residual_scale
        refined = (base + residual * unknown).clamp(0.0, 1.0)
        return refined, residual


def masked_l1(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((a - b).abs() * mask).sum() / (mask.sum() * a.shape[1]).clamp_min(1.0)


def sobel_gray(images: torch.Tensor) -> torch.Tensor:
    gray = images.mean(dim=1, keepdim=True)
    kx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=images.device).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=images.device).view(1, 1, 3, 3) / 4.0
    return torch.cat([F.conv2d(gray, kx, padding=1), F.conv2d(gray, ky, padding=1)], dim=1)


def tensor_to_pil(t: torch.Tensor, size: int = 180) -> Image.Image:
    arr = (t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB").resize((size, size), Image.Resampling.BICUBIC)


@torch.no_grad()
def evaluate(model: nn.Module, dataset: ViewResidualDataset, out_dir: Path, device: torch.device, step: int, size: int) -> dict:
    model.eval()
    views_dir = out_dir / f"step_{step:05d}" / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        cond = item["cond"].unsqueeze(0).to(device)
        base = item["base"].unsqueeze(0).to(device)
        target = item["target"].unsqueeze(0).to(device)
        unknown = item["unknown"].unsqueeze(0).to(device)
        refined, residual = model(cond, base, unknown)
        view_idx = int(item["view_idx"])
        for suffix, tensor in [
            ("inpainted", refined[0]),
            ("residual", residual[0].abs().amax(dim=0, keepdim=True).repeat(3, 1, 1)),
            ("target", item["target"]),
            ("c_prior", item["cond"][3:6]),
        ]:
            tensor_to_pil(tensor, size).save(views_dir / f"{view_idx}_{suffix}.png")
        mask_img = (item["unknown"][0].numpy() * 255).astype(np.uint8)
        Image.fromarray(mask_img, mode="L").save(views_dir / f"{view_idx}_mask.png")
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


def make_preview(out_dir: Path, eval_result: dict, source_views: Path, view_num: int) -> None:
    views_dir = Path(eval_result["summary"]["views_dir"])
    font = ImageFont.load_default()
    cell = 180
    label_w = 75
    header_h = 28
    cols = ["SCN45", "refined", "target", "|residual|"]
    canvas = Image.new("RGB", (label_w + len(cols) * cell, header_h + view_num * (cell + 14)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(cols):
        draw.text((label_w + j * cell + 6, 8), label, fill=(0, 0, 0), font=font)
    for i in range(view_num):
        y = header_h + i * (cell + 14)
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
    canvas.save(out_dir / "scn_view_residual_refiner_preview.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a residual refiner for SCN views.")
    parser.add_argument("--views", required=True)
    parser.add_argument("--train-views", nargs="*", default=None)
    parser.add_argument("--eval-views", nargs="*", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--residual-scale", type=float, default=0.25)
    parser.add_argument("--grad-weight", type=float, default=0.15)
    parser.add_argument("--save-every", type=int, default=500)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_roots = [Path(p) for p in args.train_views] if args.train_views else [Path(args.views)]
    eval_roots = [Path(p) for p in args.eval_views] if args.eval_views else [Path(args.views)]
    dataset = ViewResidualDataset(train_roots, args.view_num, args.size)
    eval_dataset = ViewResidualDataset(eval_roots, args.view_num, args.size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    model = SCNViewResidualRefiner(width=args.width, residual_scale=args.residual_scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    last_eval = evaluate(model, eval_dataset, out_dir, device, 0, args.size)
    print({"step": 0, **last_eval["summary"]}, flush=True)
    step = 0
    while step < args.max_steps:
        for batch in loader:
            if step >= args.max_steps:
                break
            cond = batch["cond"].to(device)
            base = batch["base"].to(device)
            target = batch["target"].to(device)
            unknown = batch["unknown"].to(device)
            refined, residual = model(cond, base, unknown)
            rgb_loss = masked_l1(refined, target, unknown)
            grad_loss = masked_l1(sobel_gray(refined), sobel_gray(target), F.max_pool2d(unknown, 3, 1, 1))
            residual_loss = (residual.abs() * unknown).mean()
            loss = rgb_loss + args.grad_weight * grad_loss + 0.02 * residual_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                print({"step": step, "loss": float(loss.item()), "rgb": float(rgb_loss.item()), "grad": float(grad_loss.item())}, flush=True)
            if step % args.save_every == 0 or step == args.max_steps:
                last_eval = evaluate(model, eval_dataset, out_dir, device, step, args.size)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "args": vars(args),
                        "summary": last_eval["summary"],
                    },
                    out_dir / f"refiner_step_{step:05d}.pt",
                )
                print({"eval": last_eval["summary"]}, flush=True)

    make_preview(out_dir, last_eval, eval_roots[0], args.view_num)
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=last_eval["rows"][0].keys())
        writer.writeheader()
        writer.writerows(last_eval["rows"])
    (out_dir / "summary.json").write_text(json.dumps(last_eval["summary"], indent=2), encoding="utf-8")
    (out_dir / "experiment_summary.md").write_text(
        "# SCN View Residual Refiner\n\n"
        f"- train views: `{', '.join(str(p) for p in train_roots)}`\n"
        f"- eval views: `{', '.join(str(p) for p in eval_roots)}`\n"
        f"- final unknown: base `{last_eval['summary']['mae_base_unknown']:.6f}`, refined `{last_eval['summary']['mae_refined_unknown']:.6f}`\n"
        f"- refined views: `{last_eval['summary']['views_dir']}`\n\n"
        "Artifacts:\n\n- `scn_view_residual_refiner_preview.png`\n- `metrics.csv`\n",
        encoding="utf-8",
    )
    print(json.dumps(last_eval["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
