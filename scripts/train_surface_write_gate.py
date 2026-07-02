#!/usr/bin/env python3
"""Train a no-target-at-test surface write gate for residual candidate views."""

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

from scripts.train_scn_view_residual_refiner import ResBlock, masked_l1, sobel_gray, tensor_to_pil  # noqa: E402


def load_rgb(path: Path, size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    return torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)


def load_mask(path: Path, size: int) -> torch.Tensor:
    image = Image.open(path).convert("L").resize((size, size), Image.Resampling.NEAREST)
    return torch.from_numpy((np.asarray(image).astype(np.float32) / 255.0)[None])


def resize_chw(t: torch.Tensor, size: int, mode: str = "bilinear") -> torch.Tensor:
    if t.shape[-2:] == (size, size):
        return t.float()
    kwargs = {"mode": mode}
    if mode != "nearest":
        kwargs["align_corners"] = False
    return F.interpolate(t.float().unsqueeze(0), size=(size, size), **kwargs).squeeze(0)


def image_grad(rgb: torch.Tensor) -> torch.Tensor:
    gray = rgb.mean(dim=0, keepdim=True)
    gx = F.pad((gray[:, :, 1:] - gray[:, :, :-1]).abs(), (0, 1, 0, 0))
    gy = F.pad((gray[:, 1:, :] - gray[:, :-1, :]).abs(), (0, 0, 0, 1))
    mag = gx + gy
    return (mag / mag.flatten().quantile(0.90).clamp_min(1e-4)).clamp(0, 2) / 2


def find_object_dirs(candidate_root: Path, eval_names: set[str], names: list[str] | None) -> list[Path]:
    dirs = sorted(p for p in candidate_root.iterdir() if (p / "views").exists())
    if names is not None:
        keep = set(names)
        dirs = [p for p in dirs if p.name in keep]
    return [p for p in dirs if p.name not in eval_names]


class SurfaceWriteGateDataset(Dataset):
    def __init__(
        self,
        object_dirs: list[Path],
        buffer_root: Path,
        size: int,
        view_num: int,
        oracle_tau: float,
        oracle_margin: float,
    ) -> None:
        self.samples = []
        self.buffers = {}
        self.size = size
        self.oracle_tau = oracle_tau
        self.oracle_margin = oracle_margin
        for obj_dir in object_dirs:
            name = obj_dir.name
            buffer_path = buffer_root / f"{name}_training_buffers" / "adapter_training_buffers.npz"
            if not buffer_path.exists():
                raise FileNotFoundError(f"Missing buffer for {name}: {buffer_path}")
            self.buffers[name] = np.load(buffer_path, mmap_mode="r")
            for view_idx in range(view_num):
                self.samples.append((obj_dir / "views", name, view_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def _buffer(self, name: str, key: str, view_idx: int, mode: str = "bilinear") -> torch.Tensor:
        arr = np.array(self.buffers[name][key][view_idx], copy=True)
        return resize_chw(torch.from_numpy(arr).float(), self.size, mode=mode)

    def __getitem__(self, idx: int) -> dict:
        views, name, view_idx = self.samples[idx]
        base = load_rgb(views / f"{view_idx}_base.png", self.size)
        candidate = load_rgb(views / f"{view_idx}_inpainted.png", self.size)
        c_prior = load_rgb(views / f"{view_idx}_c_prior.png", self.size)
        target = load_rgb(views / f"{view_idx}_target.png", self.size)
        unknown = load_mask(views / f"{view_idx}_mask.png", self.size)
        sparse = self._buffer(name, "sparse_rgb", view_idx)
        depth = self._buffer(name, "depth", view_idx)
        normal = self._buffer(name, "normal", view_idx)
        visibility = self._buffer(name, "visibility", view_idx)
        surface_conf = self._buffer(name, "surface_confidence", view_idx)
        known = self._buffer(name, "known_mask", view_idx, "nearest")
        fg = self._buffer(name, "foreground_mask", view_idx, "nearest")

        base_err = (base - target).abs().mean(dim=0, keepdim=True)
        candidate_err = (candidate - target).abs().mean(dim=0, keepdim=True)
        oracle = torch.sigmoid((base_err - candidate_err - self.oracle_margin) / max(self.oracle_tau, 1e-6))
        delta = candidate - base
        features = torch.cat(
            [
                base,
                candidate,
                delta,
                delta.abs(),
                c_prior,
                sparse,
                unknown,
                known,
                fg,
                depth,
                normal,
                visibility,
                surface_conf,
                image_grad(base),
                image_grad(candidate),
                image_grad(c_prior),
            ],
            dim=0,
        )
        return {
            "features": features,
            "base": base,
            "candidate": candidate,
            "target": target,
            "unknown": unknown,
            "fg": fg,
            "oracle": oracle,
            "name": name,
            "view_idx": view_idx,
        }


class CachedTrainingDataset(Dataset):
    def __init__(self, source: Dataset, device: torch.device) -> None:
        self.items = []
        for idx in range(len(source)):
            item = source[idx]
            self.items.append(
                {
                    "features": item["features"].to(device),
                    "base": item["base"].to(device),
                    "candidate": item["candidate"].to(device),
                    "target": item["target"].to(device),
                    "unknown": item["unknown"].to(device),
                    "oracle": item["oracle"].to(device),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


class SurfaceWriteGateNet(nn.Module):
    def __init__(self, in_channels: int = 30, width: int = 64, dual_head: bool = False) -> None:
        super().__init__()
        self.dual_head = dual_head
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            ResBlock(width),
            ResBlock(width),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            ResBlock(width),
            nn.GroupNorm(8, width),
            nn.SiLU(),
        )
        self.color_head = nn.Conv2d(width, 1, 1)
        self.confidence_head = nn.Conv2d(width, 1, 1) if dual_head else None

    def forward(self, x: torch.Tensor, unknown: torch.Tensor):
        feat = self.trunk(x)
        color_gate = torch.sigmoid(self.color_head(feat)) * unknown
        if not self.dual_head:
            return color_gate
        confidence_gate = torch.sigmoid(self.confidence_head(feat)) * unknown
        return color_gate, confidence_gate


def predict_gates(model: SurfaceWriteGateNet, features: torch.Tensor, unknown: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = model(features, unknown)
    if isinstance(out, tuple):
        return out
    return out, out


@torch.no_grad()
def evaluate_and_export(
    model,
    dataset: SurfaceWriteGateDataset,
    out_dir: Path,
    device: torch.device,
    step: int,
    size: int,
    views_out: Path | None = None,
) -> dict:
    model.eval()
    if views_out is None:
        views_out = out_dir / f"step_{step:05d}" / "views"
    views_out.mkdir(parents=True, exist_ok=True)
    rows = []
    preview_rows = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        features = item["features"].unsqueeze(0).to(device)
        base = item["base"].unsqueeze(0).to(device)
        candidate = item["candidate"].unsqueeze(0).to(device)
        target = item["target"].unsqueeze(0).to(device)
        unknown = item["unknown"].unsqueeze(0).to(device)
        fg = item["fg"].unsqueeze(0).to(device)
        color_gate, confidence_gate = predict_gates(model, features, unknown)
        hybrid = (base + color_gate * (candidate - base)).clamp(0, 1)
        view_idx = int(item["view_idx"])
        for suffix, tensor in [
            ("inpainted", hybrid[0]),
            ("base", item["base"]),
            ("candidate", item["candidate"]),
            ("target", item["target"]),
            ("c_prior", features[0, 12:15].cpu()),
            ("gate", color_gate[0].repeat(3, 1, 1).cpu()),
            ("confidence", confidence_gate[0].repeat(3, 1, 1).cpu()),
            ("oracle", item["oracle"].repeat(3, 1, 1)),
        ]:
            tensor_to_pil(tensor, size).save(views_out / f"{view_idx}_{suffix}.png")
        Image.fromarray((item["unknown"][0].numpy() * 255).astype(np.uint8), mode="L").save(views_out / f"{view_idx}_mask.png")
        rows.append(
            {
                "object_name": item["name"],
                "view_idx": view_idx,
                "mae_base_unknown": float(masked_l1(base, target, unknown).item()),
                "mae_candidate_unknown": float(masked_l1(candidate, target, unknown).item()),
                "mae_hybrid_unknown": float(masked_l1(hybrid, target, unknown).item()),
                "mae_base_fg": float(masked_l1(base, target, fg).item()),
                "mae_hybrid_fg": float(masked_l1(hybrid, target, fg).item()),
                "gate_unknown_mean": float((color_gate * unknown).sum().item() / unknown.sum().clamp_min(1).item()),
                "confidence_unknown_mean": float((confidence_gate * unknown).sum().item() / unknown.sum().clamp_min(1).item()),
            }
        )
        preview_rows.append(view_idx)
    summary = {
        key: float(np.mean([r[key] for r in rows]))
        for key in [
            "mae_base_unknown",
            "mae_candidate_unknown",
            "mae_hybrid_unknown",
            "mae_base_fg",
            "mae_hybrid_fg",
            "gate_unknown_mean",
            "confidence_unknown_mean",
        ]
    }
    summary["step"] = step
    summary["views_dir"] = str(views_out)
    make_preview(out_dir, views_out, sorted(set(preview_rows)), step)
    return {"summary": summary, "rows": rows}


def make_preview(out_dir: Path, views_dir: Path, view_ids: list[int], step: int) -> None:
    labels = ["base", "candidate", "hybrid", "target", "gate", "confidence", "oracle"]
    font = ImageFont.load_default()
    cell = 150
    label_w = 70
    header_h = 26
    canvas = Image.new("RGB", (label_w + len(labels) * cell, header_h + len(view_ids) * cell), "white")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(labels):
        draw.text((label_w + col * cell + 5, 7), label, fill=(0, 0, 0), font=font)
    for row, view_idx in enumerate(view_ids):
        y = header_h + row * cell
        draw.text((8, y + cell // 2), f"v{view_idx:02d}", fill=(0, 0, 0), font=font)
        for col, label in enumerate(labels):
            suffix = "inpainted" if label == "hybrid" else label
            image = Image.open(views_dir / f"{view_idx}_{suffix}.png").convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(image, (label_w + col * cell, y))
    canvas.save(out_dir / f"write_gate_preview_step_{step:05d}.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", required=True)
    parser.add_argument("--buffer-root", default="datasets/surface_texture_adapter/04_gso_full")
    parser.add_argument("--eval-name", default=None)
    parser.add_argument("--eval-names", nargs="*", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train-names", nargs="*", default=None)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--oracle-tau", type=float, default=0.015)
    parser.add_argument("--oracle-margin", type=float, default=0.0)
    parser.add_argument("--bce-weight", type=float, default=0.15)
    parser.add_argument("--gate-weight", type=float, default=0.001)
    parser.add_argument("--no-worse-weight", type=float, default=0.4)
    parser.add_argument("--dual-head", action="store_true",
                        help="Use separate color and confidence gates.")
    parser.add_argument("--cache-train-samples", action="store_true")
    parser.add_argument("--cache-device", default="cuda", choices=["cpu", "cuda"])
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    candidate_root = Path(args.candidate_root)
    eval_names = args.eval_names if args.eval_names else ([args.eval_name] if args.eval_name else [])
    if not eval_names:
        raise ValueError("Provide --eval-name or --eval-names.")
    train_dirs = find_object_dirs(candidate_root, set(eval_names), args.train_names)
    eval_dirs = []
    for eval_name in eval_names:
        eval_dir = candidate_root / eval_name
        if not eval_dir.exists():
            raise FileNotFoundError(f"Missing eval candidate: {eval_dir}")
        eval_dirs.append(eval_dir)
    train_dataset = SurfaceWriteGateDataset(train_dirs, Path(args.buffer_root), args.size, args.view_num, args.oracle_tau, args.oracle_margin)
    if args.cache_train_samples:
        cache_device = device if args.cache_device == "cuda" and device.type == "cuda" else torch.device("cpu")
        print({"cache_train_samples": len(train_dataset), "cache_device": str(cache_device)}, flush=True)
        train_dataset = CachedTrainingDataset(train_dataset, cache_device)
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    model = SurfaceWriteGateNet(width=args.width, dual_head=args.dual_head).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_dataset = SurfaceWriteGateDataset([eval_dirs[0]], Path(args.buffer_root), args.size, args.view_num, args.oracle_tau, args.oracle_margin)
    last_eval = evaluate_and_export(model, eval_dataset, out_dir / eval_names[0], device, 0, args.size)
    print({"step": 0, **last_eval["summary"]}, flush=True)
    step = 0
    while step < args.max_steps:
        for batch in loader:
            features = batch["features"].to(device)
            base = batch["base"].to(device)
            candidate = batch["candidate"].to(device)
            target = batch["target"].to(device)
            unknown = batch["unknown"].to(device)
            oracle = batch["oracle"].to(device)
            color_gate, confidence_gate = predict_gates(model, features, unknown)
            hybrid = (base + color_gate * (candidate - base)).clamp(0, 1)
            base_err = (base - target).abs().mean(dim=1, keepdim=True)
            hybrid_err = (hybrid - target).abs().mean(dim=1, keepdim=True)
            rgb = masked_l1(hybrid, target, unknown)
            bce = F.binary_cross_entropy(confidence_gate.clamp(1e-4, 1 - 1e-4), oracle, reduction="none")
            bce = (bce * unknown).sum() / unknown.sum().clamp_min(1.0)
            no_worse = ((hybrid_err - base_err).clamp_min(0) * unknown).sum() / unknown.sum().clamp_min(1.0)
            gate_reg = (color_gate * unknown).sum() / unknown.sum().clamp_min(1.0)
            confidence_mean = (confidence_gate * unknown).sum() / unknown.sum().clamp_min(1.0)
            loss = rgb + args.bce_weight * bce + args.no_worse_weight * no_worse + args.gate_weight * gate_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                print({
                    "step": step,
                    "loss": float(loss.item()),
                    "rgb": float(rgb.item()),
                    "bce": float(bce.item()),
                    "no_worse": float(no_worse.item()),
                    "gate": float(gate_reg.item()),
                    "confidence": float(confidence_mean.item()),
                }, flush=True)
            if step % args.save_every == 0 or step >= args.max_steps:
                eval_dataset = SurfaceWriteGateDataset([eval_dirs[0]], Path(args.buffer_root), args.size, args.view_num, args.oracle_tau, args.oracle_margin)
                last_eval = evaluate_and_export(model, eval_dataset, out_dir / eval_names[0], device, step, args.size)
                torch.save({"model": model.state_dict(), "args": vars(args), "summary": last_eval["summary"]}, out_dir / f"write_gate_step_{step:05d}.pt")
                print({"eval": last_eval["summary"]}, flush=True)
            if step >= args.max_steps:
                break

    exported = {}
    all_rows = []
    for eval_name, eval_dir in zip(eval_names, eval_dirs):
        eval_dataset = SurfaceWriteGateDataset([eval_dir], Path(args.buffer_root), args.size, args.view_num, args.oracle_tau, args.oracle_margin)
        result = evaluate_and_export(model, eval_dataset, out_dir / eval_name, device, step, args.size, out_dir / eval_name / "views")
        exported[eval_name] = result["summary"]
        all_rows.extend(result["rows"])
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    summary = {
        "eval_names": eval_names,
        "exported": exported,
        "checkpoint": str(out_dir / f"write_gate_step_{step:05d}.pt"),
        "train_objects": len(train_dirs),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
