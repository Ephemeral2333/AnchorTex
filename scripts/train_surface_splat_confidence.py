#!/usr/bin/env python3
"""Train a surface-aware confidence head for Screen-Splat fusion.

The model predicts a per-pixel reliability map for generated source views.  It
is deliberately small: the confidence head should serve texture fusion, not
become another large image generator.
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


def sobel_mag(image: torch.Tensor) -> torch.Tensor:
    gray = image.mean(dim=0, keepdim=True)
    gx = F.pad((gray[:, :, 1:] - gray[:, :, :-1]).abs(), (0, 1, 0, 0))
    gy = F.pad((gray[:, 1:, :] - gray[:, :-1, :]).abs(), (0, 0, 0, 1))
    mag = gx + gy
    scale = torch.quantile(mag.flatten(), 0.90).clamp_min(1e-4)
    return (mag / scale).clamp(0.0, 2.0) / 2.0


def find_views(views_root: Path, names: list[str] | None, exclude: set[str]) -> list[Path]:
    candidates = sorted(views_root.glob("*/views"))
    out = []
    for path in candidates:
        name = path.parent.name
        if names is not None and name not in names:
            continue
        if name in exclude:
            continue
        if (path / "0_inpainted.png").exists() and (path / "0_target.png").exists():
            out.append(path)
    return out


class SurfaceSplatConfidenceDataset(Dataset):
    def __init__(
        self,
        view_dirs: list[Path],
        buffer_root: Path,
        size: int,
        tau: float,
        view_num: int = 8,
    ) -> None:
        self.size = size
        self.tau = tau
        self.view_num = view_num
        self.samples: list[tuple[Path, str, int]] = []
        self.buffers: dict[str, np.lib.npyio.NpzFile] = {}
        for views in view_dirs:
            name = views.parent.name
            buffer_path = buffer_root / f"{name}_training_buffers" / "adapter_training_buffers.npz"
            if not buffer_path.exists():
                raise FileNotFoundError(f"Missing buffer for {name}: {buffer_path}")
            self.buffers[name] = np.load(buffer_path, mmap_mode="r")
            for view_idx in range(view_num):
                self.samples.append((views, name, view_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def _buffer(self, name: str, key: str, view_idx: int, mode: str = "bilinear") -> torch.Tensor:
        arr = np.array(self.buffers[name][key][view_idx], copy=True)
        return resize_chw(torch.from_numpy(arr).float(), self.size, mode=mode)

    def __getitem__(self, idx: int) -> dict:
        views, name, view_idx = self.samples[idx]
        inpainted = load_rgb(views / f"{view_idx}_inpainted.png", self.size)
        target = load_rgb(views / f"{view_idx}_target.png", self.size)
        c_prior_path = views / f"{view_idx}_c_prior.png"
        c_prior = load_rgb(c_prior_path, self.size) if c_prior_path.exists() else self._buffer(name, "c_prior", view_idx)
        unknown_path = views / f"{view_idx}_mask.png"
        unknown = load_mask(unknown_path, self.size) if unknown_path.exists() else (
            self._buffer(name, "foreground_mask", view_idx, "nearest")
            * (1.0 - self._buffer(name, "known_mask", view_idx, "nearest"))
        ).clamp(0, 1)

        sparse = self._buffer(name, "sparse_rgb", view_idx)
        known = self._buffer(name, "known_mask", view_idx, "nearest")
        fg = self._buffer(name, "foreground_mask", view_idx, "nearest")
        depth = self._buffer(name, "depth", view_idx)
        normal = self._buffer(name, "normal", view_idx)
        visibility = self._buffer(name, "visibility", view_idx)
        surface_conf = self._buffer(name, "surface_confidence", view_idx)

        err = (inpainted - target).abs().mean(dim=0, keepdim=True)
        conf_target = torch.exp(-err / max(self.tau, 1e-6)).clamp(0.0, 1.0)
        fg_unknown = (fg * unknown).clamp(0, 1)
        supervise = (fg * (0.15 + 0.85 * unknown)).clamp(0, 1)

        features = torch.cat(
            [
                inpainted,
                c_prior,
                (inpainted - c_prior).abs(),
                sparse,
                known,
                unknown,
                fg,
                depth,
                normal,
                visibility,
                surface_conf,
                sobel_mag(inpainted),
                sobel_mag(c_prior),
            ],
            dim=0,
        )
        return {
            "features": features,
            "target": conf_target,
            "weight": supervise,
            "unknown": fg_unknown,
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
                    "target": item["target"].to(device),
                    "weight": item["weight"].to(device),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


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


class SurfaceSplatConfidenceNet(nn.Module):
    def __init__(self, in_channels: int = 23, width: int = 64) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            ResBlock(width),
            ResBlock(width),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            ResBlock(width),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.enc(x))


def masked_mse(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return ((pred - target).pow(2) * weight).sum() / weight.sum().clamp_min(1.0)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return ((pred - target).abs() * weight).sum() / weight.sum().clamp_min(1.0)


@torch.no_grad()
def export_confidence(
    model: nn.Module,
    view_dir: Path,
    buffer_root: Path,
    out_dir: Path,
    size: int,
    tau: float,
    device: torch.device,
    view_num: int,
) -> dict:
    ds = SurfaceSplatConfidenceDataset([view_dir], buffer_root, size=size, tau=tau, view_num=view_num)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    confs = []
    rows = []
    preview_rows = []
    for item in ds:
        features = item["features"].unsqueeze(0).to(device)
        pred = model(features).cpu()[0].clamp(0, 1)
        view_idx = int(item["view_idx"])
        confs.append(pred)
        arr = (pred[0].numpy() * 255).round().astype(np.uint8)
        Image.fromarray(arr, "L").save(out_dir / f"{view_idx}_confidence.png")
        mae = masked_l1(pred, item["target"], item["weight"])
        rows.append({"view_idx": view_idx, "confidence_mae": float(mae.item())})
        preview_rows.append((view_idx, pred, item["target"], item["unknown"]))
    stack = torch.stack(confs)
    torch.save(stack, out_dir / "confidence.pt")
    with (out_dir / "confidence_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["view_idx", "confidence_mae"])
        writer.writeheader()
        writer.writerows(rows)
    make_preview(preview_rows, out_dir / "confidence_preview.png")
    return {
        "confidence_pt": str(out_dir / "confidence.pt"),
        "mean_confidence_mae": float(np.mean([r["confidence_mae"] for r in rows])),
    }


def export_oracle_confidence(
    view_dir: Path,
    buffer_root: Path,
    out_dir: Path,
    size: int,
    tau: float,
    view_num: int,
) -> dict:
    ds = SurfaceSplatConfidenceDataset([view_dir], buffer_root, size=size, tau=tau, view_num=view_num)
    out_dir.mkdir(parents=True, exist_ok=True)
    confs = []
    rows = []
    preview_rows = []
    for item in ds:
        conf = item["target"].clamp(0, 1)
        view_idx = int(item["view_idx"])
        confs.append(conf)
        arr = (conf[0].numpy() * 255).round().astype(np.uint8)
        Image.fromarray(arr, "L").save(out_dir / f"{view_idx}_confidence.png")
        rows.append({"view_idx": view_idx, "confidence_mae": 0.0})
        preview_rows.append((view_idx, conf, item["target"], item["unknown"]))
    stack = torch.stack(confs)
    torch.save(stack, out_dir / "confidence.pt")
    with (out_dir / "confidence_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["view_idx", "confidence_mae"])
        writer.writeheader()
        writer.writerows(rows)
    make_preview(preview_rows, out_dir / "confidence_preview.png")
    return {"confidence_pt": str(out_dir / "confidence.pt"), "mean_confidence_mae": 0.0}


def make_preview(rows, out_path: Path) -> None:
    cell = 128
    label_w = 70
    header_h = 24
    labels = ["pred", "target", "unknown"]
    canvas = Image.new("RGB", (label_w + len(labels) * cell, header_h + len(rows) * cell), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for col, label in enumerate(labels):
        draw.text((label_w + col * cell + 5, 6), label, fill=(0, 0, 0), font=font)
    for row, (view_idx, pred, target, unknown) in enumerate(rows):
        y = header_h + row * cell
        draw.text((8, y + cell // 2), f"v{view_idx:02d}", fill=(0, 0, 0), font=font)
        imgs = [pred, target, unknown]
        for col, t in enumerate(imgs):
            arr = (t[0].float().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
            img = Image.fromarray(arr, "L").convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(img, (label_w + col * cell, y))
    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train learned confidence maps for Screen-Splat fusion.")
    parser.add_argument("--views-root", default="output/10_大狠劲视觉补图/98_SCN45DirectX0_Full54Views")
    parser.add_argument("--buffer-root", default="datasets/surface_texture_adapter/04_gso_full")
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--exclude-names", nargs="*", default=[])
    parser.add_argument("--eval-name", default=None)
    parser.add_argument("--eval-names", nargs="*", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--tau", type=float, default=0.08)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--cache-train-samples", action="store_true")
    parser.add_argument("--cache-device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--oracle-confidence", action="store_true",
                        help="Export confidence maps directly from target error for upper-bound diagnostics.")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    views_root = Path(args.views_root)
    buffer_root = Path(args.buffer_root)
    eval_names = args.eval_names if args.eval_names else ([args.eval_name] if args.eval_name else [])
    if not eval_names:
        raise ValueError("Provide --eval-name or --eval-names.")
    for eval_name in eval_names:
        eval_view = views_root / eval_name / "views"
        if not eval_view.exists():
            raise FileNotFoundError(f"Missing eval views: {eval_view}")

    if args.oracle_confidence:
        exported = {}
        for eval_name in eval_names:
            result = export_oracle_confidence(
                views_root / eval_name / "views",
                buffer_root,
                out_dir / eval_name,
                args.size,
                args.tau,
                args.view_num,
            )
            exported[eval_name] = result
        summary = {
            "eval_names": eval_names,
            "views_root": str(views_root),
            "buffer_root": str(buffer_root),
            "oracle_confidence": True,
            "exported": exported,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    model = SurfaceSplatConfidenceNet(width=args.width).to(device)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state["model"] if "model" in state else state)

    if not args.eval_only:
        exclude = set(args.exclude_names) | set(eval_names)
        train_dirs = find_views(views_root, args.names, exclude)
        if not train_dirs:
            raise RuntimeError("No training views found.")
        ds = SurfaceSplatConfidenceDataset(train_dirs, buffer_root, args.size, args.tau, args.view_num)
        if args.cache_train_samples:
            cache_device = device if args.cache_device == "cuda" and device.type == "cuda" else torch.device("cpu")
            print({"cache_train_samples": len(ds), "cache_device": str(cache_device)}, flush=True)
            ds = CachedTrainingDataset(ds, cache_device)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        log_rows = []
        step = 0
        while step < args.max_steps:
            for batch in loader:
                features = batch["features"].to(device)
                target = batch["target"].to(device)
                weight = batch["weight"].to(device)
                pred = model(features)
                loss = masked_mse(pred, target, weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step += 1
                if step == 1 or step % 50 == 0:
                    row = {"step": step, "loss": float(loss.item())}
                    log_rows.append(row)
                    print(row, flush=True)
                if step >= args.max_steps:
                    break
        torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / "confidence_model.pt")
        with (out_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "loss"])
            writer.writeheader()
            writer.writerows(log_rows)

    exported = {}
    for eval_name in eval_names:
        result = export_confidence(
            model,
            views_root / eval_name / "views",
            buffer_root,
            out_dir / eval_name,
            args.size,
            args.tau,
            device,
            args.view_num,
        )
        exported[eval_name] = result
    summary = {
        "eval_names": eval_names,
        "views_root": str(views_root),
        "buffer_root": str(buffer_root),
        "checkpoint": str(out_dir / "confidence_model.pt") if not args.eval_only else args.checkpoint,
        "exported": exported,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
