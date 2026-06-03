#!/usr/bin/env python3
"""Train a richer SCN-afterburner using surface buffer conditions.

This is the next step after experiment 99: keep SCN45 as the base image, but
condition the residual on the object's surface buffers and learn a gate so the
model can leave already-good regions alone.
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

from scripts.train_scn_view_residual_refiner import (  # noqa: E402
    ResBlock,
    load_mask,
    load_rgb,
    masked_l1,
    sobel_gray,
    tensor_to_pil,
)


def object_name_from_views(views_dir: Path) -> str:
    return views_dir.parent.name


class RichSCNSurfaceDataset(Dataset):
    def __init__(self, view_dirs: list[Path], buffer_root: Path, view_num: int, size: int) -> None:
        self.size = size
        self.samples = []
        self.buffers = {}
        for root in view_dirs:
            name = object_name_from_views(root)
            buffer_path = buffer_root / f"{name}_training_buffers" / "adapter_training_buffers.npz"
            if not buffer_path.exists():
                raise FileNotFoundError(f"Missing buffer for {name}: {buffer_path}")
            if name not in self.buffers:
                self.buffers[name] = np.load(buffer_path, mmap_mode="r")
            for view_idx in range(view_num):
                self.samples.append((root, name, view_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        root, name, view_idx = self.samples[idx]
        data = self.buffers[name]

        def b(key: str) -> torch.Tensor:
            return torch.from_numpy(np.array(data[key][view_idx], copy=True)).float()

        scn = load_rgb(root / f"{view_idx}_inpainted.png", self.size)
        c_prior = load_rgb(root / f"{view_idx}_c_prior.png", self.size)
        target = load_rgb(root / f"{view_idx}_target.png", self.size)
        unknown = load_mask(root / f"{view_idx}_mask.png", self.size)
        sparse = b("sparse_rgb")
        known = b("known_mask")
        fg = b("foreground_mask")
        depth = b("depth")
        normal = b("normal")
        visibility = b("visibility")
        confidence = b("surface_confidence")
        visible_unknown = (unknown * visibility).clamp(0, 1)

        cond = torch.cat(
            [
                scn,
                c_prior,
                sparse,
                unknown,
                known,
                fg,
                depth,
                normal,
                visibility,
                confidence,
                scn - c_prior,
            ],
            dim=0,
        )
        return {
            "object_name": name,
            "view_idx": view_idx,
            "cond": cond,
            "base": scn,
            "target": target,
            "unknown": unknown,
            "visible_unknown": visible_unknown,
            "fg": fg,
            "c_prior": c_prior,
        }


class GatedResidualRefiner(nn.Module):
    def __init__(
        self,
        in_channels: int,
        width: int = 96,
        residual_scale: float = 0.18,
        gate_init: float = -2.0,
        force_gate_one: bool = False,
    ) -> None:
        super().__init__()
        self.residual_scale = residual_scale
        self.force_gate_one = force_gate_one
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            ResBlock(width),
            ResBlock(width),
            ResBlock(width),
            ResBlock(width),
            nn.GroupNorm(8, width),
            nn.SiLU(),
        )
        self.residual_head = nn.Conv2d(width, 3, 3, padding=1)
        self.gate_head = nn.Conv2d(width, 1, 3, padding=1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, gate_init)

    def forward(self, cond: torch.Tensor, base: torch.Tensor, unknown: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.stem(cond)
        residual = torch.tanh(self.residual_head(feat)) * self.residual_scale
        if self.force_gate_one:
            gate = unknown
        else:
            gate = torch.sigmoid(self.gate_head(feat)) * unknown
        refined = (base + residual * gate).clamp(0.0, 1.0)
        return refined, residual, gate


@torch.no_grad()
def evaluate(model: nn.Module, dataset: RichSCNSurfaceDataset, out_dir: Path, device: torch.device, step: int, size: int) -> dict:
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
        visible_unknown = item["visible_unknown"].unsqueeze(0).to(device)
        fg = item["fg"].unsqueeze(0).to(device)
        refined, residual, gate = model(cond, base, unknown)
        view_idx = int(item["view_idx"])
        for suffix, tensor in [
            ("inpainted", refined[0]),
            ("target", item["target"]),
            ("c_prior", item["c_prior"]),
            ("residual", residual[0].abs().amax(dim=0, keepdim=True).repeat(3, 1, 1)),
            ("gate", gate[0].repeat(3, 1, 1)),
        ]:
            tensor_to_pil(tensor, size).save(views_dir / f"{view_idx}_{suffix}.png")
        Image.fromarray((item["unknown"][0].numpy() * 255).astype(np.uint8), mode="L").save(views_dir / f"{view_idx}_mask.png")
        base_err = (base - target).abs().mean(dim=1, keepdim=True)
        refined_err = (refined - target).abs().mean(dim=1, keepdim=True)
        rows.append(
            {
                "object_name": item["object_name"],
                "view_idx": view_idx,
                "mae_base_unknown": float(masked_l1(base, target, unknown).item()),
                "mae_refined_unknown": float(masked_l1(refined, target, unknown).item()),
                "mae_base_visible_unknown": float(masked_l1(base, target, visible_unknown).item()),
                "mae_refined_visible_unknown": float(masked_l1(refined, target, visible_unknown).item()),
                "mae_base_fg": float(masked_l1(base, target, fg).item()),
                "mae_refined_fg": float(masked_l1(refined, target, fg).item()),
                "worse_unknown": float(((refined_err - base_err).clamp_min(0) * unknown).sum().item() / unknown.sum().clamp_min(1).item()),
                "worse_visible_unknown": float(((refined_err - base_err).clamp_min(0) * visible_unknown).sum().item() / visible_unknown.sum().clamp_min(1).item()),
                "gate_unknown_mean": float((gate * unknown).sum().item() / unknown.sum().clamp_min(1).item()),
                "gate_visible_unknown_mean": float((gate * visible_unknown).sum().item() / visible_unknown.sum().clamp_min(1).item()),
            }
        )
    summary = {
        key: float(np.mean([r[key] for r in rows]))
        for key in [
            "mae_base_unknown",
            "mae_refined_unknown",
            "mae_base_visible_unknown",
            "mae_refined_visible_unknown",
            "mae_base_fg",
            "mae_refined_fg",
            "worse_unknown",
            "worse_visible_unknown",
            "gate_unknown_mean",
            "gate_visible_unknown_mean",
        ]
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
    cols = ["SCN45", "refined", "target", "|residual|", "gate"]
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
            views_dir / f"{i}_gate.png",
        ]
        for j, path in enumerate(paths):
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(image, (label_w + j * cell, y))
    canvas.save(out_dir / "rich_scn_surface_refiner_preview.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train rich surface-conditioned SCN residual refiner.")
    parser.add_argument("--scn-root", default="output/10_大狠劲视觉补图/98_SCN45DirectX0_Full54Views")
    parser.add_argument("--buffer-root", default="datasets/surface_texture_adapter/04_gso_full")
    parser.add_argument("--eval-name", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--residual-scale", type=float, default=0.18)
    parser.add_argument("--grad-weight", type=float, default=0.12)
    parser.add_argument("--worse-weight", type=float, default=0.6)
    parser.add_argument("--gate-weight", type=float, default=0.01)
    parser.add_argument("--gate-init", type=float, default=-2.0)
    parser.add_argument("--force-gate-one", action="store_true")
    parser.add_argument("--loss-mask-mode", choices=["unknown", "visible_unknown", "confidence_unknown"], default="unknown")
    parser.add_argument("--train-names", nargs="*", default=None,
                        help="Optional exact object names to include in training.")
    parser.add_argument("--train-name-substrings", nargs="*", default=None,
                        help="Optional substrings; keep train objects whose names contain any of them.")
    parser.add_argument("--save-every", type=int, default=500)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scn_root = Path(args.scn_root)
    train_views = sorted(p / "views" for p in scn_root.iterdir() if p.is_dir() and p.name != args.eval_name and (p / "views").exists())
    if args.train_names is not None:
        keep = set(args.train_names)
        train_views = [p for p in train_views if p.parent.name in keep]
    if args.train_name_substrings is not None:
        needles = tuple(args.train_name_substrings)
        train_views = [p for p in train_views if any(s in p.parent.name for s in needles)]
    eval_views = scn_root / args.eval_name / "views"
    if not eval_views.exists():
        raise FileNotFoundError(f"Missing eval views: {eval_views}")

    train_dataset = RichSCNSurfaceDataset(train_views, Path(args.buffer_root), args.view_num, args.size)
    eval_dataset = RichSCNSurfaceDataset([eval_views], Path(args.buffer_root), args.view_num, args.size)
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=True)
    model = GatedResidualRefiner(
        in_channels=21,
        width=args.width,
        residual_scale=args.residual_scale,
        gate_init=args.gate_init,
        force_gate_one=args.force_gate_one,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    last_eval = evaluate(model, eval_dataset, out_dir, device, 0, args.size)
    print({"step": 0, **last_eval["summary"]}, flush=True)

    step = 0
    while step < args.max_steps:
        for batch in loader:
            if step >= args.max_steps:
                break
            cond = batch["cond"].to(device, non_blocking=True)
            base = batch["base"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            unknown = batch["unknown"].to(device, non_blocking=True)
            visible_unknown = batch["visible_unknown"].to(device, non_blocking=True)
            confidence = cond[:, 18:19]
            if args.loss_mask_mode == "visible_unknown":
                loss_mask = visible_unknown
            elif args.loss_mask_mode == "confidence_unknown":
                loss_mask = (unknown * confidence).clamp(0, 1)
            else:
                loss_mask = unknown
            refined, residual, gate = model(cond, base, unknown)

            rgb_loss = masked_l1(refined, target, loss_mask)
            grad_loss = masked_l1(sobel_gray(refined), sobel_gray(target), F.max_pool2d(loss_mask, 3, 1, 1))
            base_err = (base - target).abs().mean(dim=1, keepdim=True)
            refined_err = (refined - target).abs().mean(dim=1, keepdim=True)
            worse_loss = ((refined_err - base_err).clamp_min(0) * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
            gate_loss = (gate * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
            residual_loss = (residual.abs() * gate).mean()
            loss = (
                rgb_loss
                + args.grad_weight * grad_loss
                + args.worse_weight * worse_loss
                + args.gate_weight * gate_loss
                + 0.01 * residual_loss
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                print(
                    {
                        "step": step,
                        "loss": float(loss.item()),
                        "rgb": float(rgb_loss.item()),
                        "grad": float(grad_loss.item()),
                        "worse": float(worse_loss.item()),
                        "gate": float(gate_loss.item()),
                    },
                    flush=True,
                )
            if step % args.save_every == 0 or step == args.max_steps:
                last_eval = evaluate(model, eval_dataset, out_dir, device, step, args.size)
                torch.save({"model": model.state_dict(), "args": vars(args), "summary": last_eval["summary"]}, out_dir / f"rich_refiner_step_{step:05d}.pt")
                print({"eval": last_eval["summary"]}, flush=True)

    make_preview(out_dir, last_eval, eval_views, args.view_num)
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=last_eval["rows"][0].keys())
        writer.writeheader()
        writer.writerows(last_eval["rows"])
    (out_dir / "summary.json").write_text(json.dumps(last_eval["summary"], indent=2), encoding="utf-8")
    (out_dir / "experiment_summary.md").write_text(
        "# Rich SCN Surface Refiner\n\n"
        f"- train objects: `{len(train_views)}`\n"
        f"- held-out eval object: `{args.eval_name}`\n"
        f"- final unknown: base `{last_eval['summary']['mae_base_unknown']:.6f}`, refined `{last_eval['summary']['mae_refined_unknown']:.6f}`\n"
        f"- final foreground: base `{last_eval['summary']['mae_base_fg']:.6f}`, refined `{last_eval['summary']['mae_refined_fg']:.6f}`\n"
        f"- refined views: `{last_eval['summary']['views_dir']}`\n\n"
        "Artifacts:\n\n- `rich_scn_surface_refiner_preview.png`\n- `metrics.csv`\n- `summary.json`\n",
        encoding="utf-8",
    )
    print(json.dumps(last_eval["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
