#!/usr/bin/env python3
"""Train a small surface-conditioned texture refiner from buffer NPZ files."""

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

from scripts.train_scn_view_residual_refiner import (  # noqa: E402
    SCNViewResidualRefiner,
    load_mask,
    load_rgb,
    masked_l1,
    sobel_gray,
    tensor_to_pil,
)


def find_buffers(root: Path, exclude_contains: str = "") -> list[Path]:
    paths = sorted(root.glob("*_training_buffers/adapter_training_buffers.npz"))
    if exclude_contains:
        paths = [p for p in paths if exclude_contains not in p.parent.name]
    return paths


class BufferTextureDataset(Dataset):
    def __init__(self, paths: list[Path], view_num: int) -> None:
        self.buffers = [(p, np.load(p, mmap_mode="r")) for p in paths]
        self.samples = []
        for object_idx, (path, _data) in enumerate(self.buffers):
            for view_idx in range(view_num):
                self.samples.append((object_idx, view_idx, path.parent.name))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        object_idx, view_idx, object_name = self.samples[idx]
        _path, data = self.buffers[object_idx]

        def t(key: str) -> torch.Tensor:
            return torch.from_numpy(np.array(data[key][view_idx], copy=True)).float()

        c_prior = t("c_prior")
        sparse = t("sparse_rgb")
        known = t("known_mask")
        fg = t("foreground_mask")
        depth = t("depth")
        normal = t("normal")
        visibility = t("visibility")
        confidence = t("surface_confidence")
        target = t("dense_rgb_gt")
        unknown = (fg * (1.0 - known)).clamp(0, 1)
        cond = torch.cat([c_prior, sparse, unknown, fg, depth, normal, visibility, confidence], dim=0)
        return {
            "object_name": object_name,
            "view_idx": view_idx,
            "cond": cond,
            "base": c_prior,
            "target": target,
            "unknown": unknown,
            "fg": fg,
            "c_prior": c_prior,
        }


@torch.no_grad()
def evaluate_buffer(model: nn.Module, dataset: BufferTextureDataset, out_dir: Path, device: torch.device, step: int) -> dict:
    model.eval()
    views_dir = out_dir / f"step_{step:05d}" / "buffer_views"
    views_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        cond = item["cond"].unsqueeze(0).to(device)
        base = item["base"].unsqueeze(0).to(device)
        target = item["target"].unsqueeze(0).to(device)
        unknown = item["unknown"].unsqueeze(0).to(device)
        fg = item["fg"].unsqueeze(0).to(device)
        refined, residual = model(cond, base, unknown)
        view_idx = int(item["view_idx"])
        for suffix, tensor in [
            ("inpainted", refined[0]),
            ("target", item["target"]),
            ("c_prior", item["c_prior"]),
            ("residual", residual[0].abs().amax(dim=0, keepdim=True).repeat(3, 1, 1)),
        ]:
            tensor_to_pil(tensor, 256).save(views_dir / f"{view_idx}_{suffix}.png")
        Image.fromarray((item["unknown"][0].numpy() * 255).astype(np.uint8), mode="L").save(views_dir / f"{view_idx}_mask.png")
        rows.append(
            {
                "object_name": item["object_name"],
                "view_idx": view_idx,
                "mae_base_unknown": float(masked_l1(base, target, unknown).item()),
                "mae_refined_unknown": float(masked_l1(refined, target, unknown).item()),
                "mae_base_fg": float(masked_l1(base, target, fg).item()),
                "mae_refined_fg": float(masked_l1(refined, target, fg).item()),
            }
        )
    summary = {
        key: float(np.mean([r[key] for r in rows]))
        for key in ["mae_base_unknown", "mae_refined_unknown", "mae_base_fg", "mae_refined_fg"]
    }
    summary["step"] = step
    summary["buffer_views_dir"] = str(views_dir)
    model.train()
    return {"summary": summary, "rows": rows}


@torch.no_grad()
def export_compare_views(
    model: nn.Module,
    buffer_dataset: BufferTextureDataset,
    compare_views: Path,
    out_dir: Path,
    device: torch.device,
    step: int,
    view_num: int,
) -> dict:
    model.eval()
    views_dir = out_dir / f"step_{step:05d}" / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx in range(min(view_num, len(buffer_dataset))):
        item = buffer_dataset[idx]
        cond = item["cond"].unsqueeze(0).to(device)
        base = item["base"].unsqueeze(0).to(device)
        unknown = load_mask(compare_views / f"{idx}_mask.png", 256).unsqueeze(0).to(device)
        target = load_rgb(compare_views / f"{idx}_target.png", 256).unsqueeze(0).to(device)
        scn = load_rgb(compare_views / f"{idx}_inpainted.png", 256).unsqueeze(0).to(device)
        refined, residual = model(cond, base, unknown)

        for suffix, tensor in [
            ("inpainted", refined[0]),
            ("target", target[0]),
            ("c_prior", item["c_prior"]),
            ("residual", residual[0].abs().amax(dim=0, keepdim=True).repeat(3, 1, 1)),
        ]:
            tensor_to_pil(tensor, 256).save(views_dir / f"{idx}_{suffix}.png")
        Image.open(compare_views / f"{idx}_mask.png").convert("L").resize((256, 256), Image.Resampling.NEAREST).save(views_dir / f"{idx}_mask.png")
        rows.append(
            {
                "view_idx": idx,
                "mae_scn_unknown": float(masked_l1(scn, target, unknown).item()),
                "mae_cprior_unknown": float(masked_l1(base, target, unknown).item()),
                "mae_refined_unknown": float(masked_l1(refined, target, unknown).item()),
                "mae_scn_fg": float((scn - target).abs().mean().item()),
                "mae_refined_fg": float((refined - target).abs().mean().item()),
            }
        )
    summary = {
        key: float(np.mean([r[key] for r in rows]))
        for key in ["mae_scn_unknown", "mae_cprior_unknown", "mae_refined_unknown", "mae_scn_fg", "mae_refined_fg"]
    }
    summary["step"] = step
    summary["views_dir"] = str(views_dir)
    model.train()
    return {"summary": summary, "rows": rows}


def make_preview(out_dir: Path, compare_result: dict, compare_views: Path, view_num: int) -> None:
    views_dir = Path(compare_result["summary"]["views_dir"])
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
            compare_views / f"{i}_inpainted.png",
            views_dir / f"{i}_inpainted.png",
            compare_views / f"{i}_target.png",
            views_dir / f"{i}_residual.png",
        ]
        for j, path in enumerate(paths):
            img = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(img, (label_w + j * cell, y))
    canvas.save(out_dir / "buffer_surface_refiner_preview.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a buffer-based surface texture refiner.")
    parser.add_argument("--buffer-root", default="datasets/surface_texture_adapter/04_gso_full")
    parser.add_argument("--eval-buffer", required=True)
    parser.add_argument("--exclude-train-contains", default="")
    parser.add_argument("--compare-views", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--residual-scale", type=float, default=0.3)
    parser.add_argument("--grad-weight", type=float, default=0.08)
    parser.add_argument("--known-weight", type=float, default=0.05)
    parser.add_argument("--save-every", type=int, default=500)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_paths = find_buffers(Path(args.buffer_root), args.exclude_train_contains)
    eval_dataset = BufferTextureDataset([Path(args.eval_buffer)], args.view_num)
    train_dataset = BufferTextureDataset(train_paths, args.view_num)
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=True)
    model = SCNViewResidualRefiner(in_channels=14, width=args.width, residual_scale=args.residual_scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    last_buffer_eval = evaluate_buffer(model, eval_dataset, out_dir, device, 0)
    last_compare_eval = None
    compare_views = Path(args.compare_views) if args.compare_views else None
    if compare_views:
        last_compare_eval = export_compare_views(model, eval_dataset, compare_views, out_dir, device, 0, args.view_num)
    print({"step": 0, "buffer": last_buffer_eval["summary"], "compare": last_compare_eval["summary"] if last_compare_eval else None}, flush=True)

    step = 0
    while step < args.max_steps:
        for batch in loader:
            if step >= args.max_steps:
                break
            cond = batch["cond"].to(device, non_blocking=True)
            base = batch["base"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            unknown = batch["unknown"].to(device, non_blocking=True)
            fg = batch["fg"].to(device, non_blocking=True)
            refined, residual = model(cond, base, unknown)
            rgb_loss = masked_l1(refined, target, unknown)
            grad_loss = masked_l1(sobel_gray(refined), sobel_gray(target), F.max_pool2d(unknown, 3, 1, 1))
            known_loss = masked_l1(refined, target, fg * (1.0 - unknown))
            residual_loss = (residual.abs() * unknown).mean()
            loss = rgb_loss + args.grad_weight * grad_loss + args.known_weight * known_loss + 0.01 * residual_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                print({"step": step, "loss": float(loss.item()), "rgb": float(rgb_loss.item()), "grad": float(grad_loss.item())}, flush=True)
            if step % args.save_every == 0 or step == args.max_steps:
                last_buffer_eval = evaluate_buffer(model, eval_dataset, out_dir, device, step)
                if compare_views:
                    last_compare_eval = export_compare_views(model, eval_dataset, compare_views, out_dir, device, step, args.view_num)
                torch.save({"model": model.state_dict(), "args": vars(args), "buffer": last_buffer_eval["summary"], "compare": last_compare_eval["summary"] if last_compare_eval else None}, out_dir / f"buffer_refiner_step_{step:05d}.pt")
                print({"eval_buffer": last_buffer_eval["summary"], "eval_compare": last_compare_eval["summary"] if last_compare_eval else None}, flush=True)

    if last_compare_eval and compare_views:
        make_preview(out_dir, last_compare_eval, compare_views, args.view_num)
    with (out_dir / "buffer_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=last_buffer_eval["rows"][0].keys())
        writer.writeheader()
        writer.writerows(last_buffer_eval["rows"])
    if last_compare_eval:
        with (out_dir / "compare_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=last_compare_eval["rows"][0].keys())
            writer.writeheader()
            writer.writerows(last_compare_eval["rows"])
    summary = {"buffer": last_buffer_eval["summary"], "compare": last_compare_eval["summary"] if last_compare_eval else None}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "experiment_summary.md").write_text(
        "# Buffer Surface Texture Refiner\n\n"
        f"- train buffers: `{len(train_paths)}`\n"
        f"- excluded train name contains: `{args.exclude_train_contains}`\n"
        f"- eval buffer: `{args.eval_buffer}`\n"
        f"- compare views: `{args.compare_views}`\n\n"
        f"Buffer unknown: base `{last_buffer_eval['summary']['mae_base_unknown']:.6f}`, refined `{last_buffer_eval['summary']['mae_refined_unknown']:.6f}`.\n\n"
        + (
            f"Compare unknown: SCN `{last_compare_eval['summary']['mae_scn_unknown']:.6f}`, "
            f"c_prior `{last_compare_eval['summary']['mae_cprior_unknown']:.6f}`, "
            f"refined `{last_compare_eval['summary']['mae_refined_unknown']:.6f}`.\n\n"
            if last_compare_eval
            else ""
        )
        + "Artifacts:\n\n- `buffer_surface_refiner_preview.png`\n- `buffer_metrics.csv`\n- `compare_metrics.csv`\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
