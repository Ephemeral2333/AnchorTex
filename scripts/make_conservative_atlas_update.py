#!/usr/bin/env python3
"""Build a no-target conservative atlas update.

The script copies an existing textured mesh and replaces only its atlas image
with a conservative blend between a baseline atlas and an update atlas. The
blend strength is estimated per texel from the atlas disagreement itself, so it
does not use target renders or official metrics.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def gradient_magnitude(rgb: np.ndarray) -> np.ndarray:
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    padded = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    dx = 0.5 * (padded[1:-1, 2:] - padded[1:-1, :-2])
    dy = 0.5 * (padded[2:, 1:-1] - padded[:-2, 1:-1])
    return np.sqrt(dx * dx + dy * dy)[..., None]


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    mat = np.array(
        [
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312],
        ],
        dtype=np.float32,
    )
    out = rgb @ mat.T
    out[..., 1:] += 0.5
    return out


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1] - 0.5
    cr = ycbcr[..., 2] - 0.5
    rgb = np.empty_like(ycbcr)
    rgb[..., 0] = y + 1.402 * cr
    rgb[..., 1] = y - 0.344136 * cb - 0.714136 * cr
    rgb[..., 2] = y + 1.772 * cb
    return rgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-models", required=True, help="Directory with baseline model_normalized.{obj,mtl,png}.")
    parser.add_argument("--update-models", required=True, help="Directory with update model_normalized.png.")
    parser.add_argument("--out-models", required=True, help="Output models directory.")
    parser.add_argument("--alpha-max", type=float, default=0.35)
    parser.add_argument("--alpha-min", type=float, default=0.0)
    parser.add_argument("--delta-tau", type=float, default=0.08)
    parser.add_argument("--grad-tau", type=float, default=0.0, help="If > 0, downweight updates that change atlas gradient magnitude.")
    parser.add_argument("--grad-power", type=float, default=1.0)
    parser.add_argument(
        "--update-space",
        choices=["rgb", "chroma"],
        default="rgb",
        help="rgb blends all channels; chroma keeps baseline luminance and updates only CbCr.",
    )
    parser.add_argument("--mode", choices=["exp", "linear"], default="exp")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline = Path(args.baseline_models)
    update = Path(args.update_models)
    out = Path(args.out_models)
    out.mkdir(parents=True, exist_ok=True)

    for name in ["model_normalized.obj", "model_normalized.mtl"]:
        shutil.copy2(baseline / name, out / name)

    base_rgb = np.asarray(Image.open(baseline / "model_normalized.png").convert("RGB"), dtype=np.float32) / 255.0
    update_rgb = np.asarray(Image.open(update / "model_normalized.png").convert("RGB"), dtype=np.float32) / 255.0
    if base_rgb.shape != update_rgb.shape:
        raise ValueError(f"atlas shape mismatch: {base_rgb.shape} vs {update_rgb.shape}")

    delta = np.abs(update_rgb - base_rgb).mean(axis=-1, keepdims=True)
    if args.mode == "exp":
        strength = np.exp(-delta / max(args.delta_tau, 1e-6))
    else:
        strength = np.clip(1.0 - delta / max(args.delta_tau, 1e-6), 0.0, 1.0)
    grad_penalty_mean = 0.0
    if args.grad_tau > 0.0:
        base_grad = gradient_magnitude(base_rgb)
        update_grad = gradient_magnitude(update_rgb)
        grad_delta = np.abs(update_grad - base_grad)
        grad_penalty = np.exp(-grad_delta / max(args.grad_tau, 1e-6))
        strength = strength * np.power(grad_penalty, args.grad_power)
        grad_penalty_mean = float(grad_penalty.mean())
    alpha = args.alpha_min + (args.alpha_max - args.alpha_min) * strength
    if args.update_space == "chroma":
        base_ycc = rgb_to_ycbcr(base_rgb)
        update_ycc = rgb_to_ycbcr(update_rgb)
        mixed_ycc = base_ycc.copy()
        mixed_ycc[..., 1:] = base_ycc[..., 1:] * (1.0 - alpha) + update_ycc[..., 1:] * alpha
        mixed = np.clip(ycbcr_to_rgb(mixed_ycc), 0.0, 1.0)
    else:
        mixed = np.clip(base_rgb * (1.0 - alpha) + update_rgb * alpha, 0.0, 1.0)

    Image.fromarray((mixed * 255.0 + 0.5).astype(np.uint8)).save(out / "model_normalized.png")
    Image.fromarray((np.repeat(alpha, 3, axis=2) * 255.0 + 0.5).astype(np.uint8)).save(out / "conservative_alpha.png")
    with (out / "conservative_update.json").open("w") as f:
        json.dump(
            {
                "baseline_models": str(baseline),
                "update_models": str(update),
                "alpha_max": args.alpha_max,
                "alpha_min": args.alpha_min,
                "delta_tau": args.delta_tau,
                "grad_tau": args.grad_tau,
                "grad_power": args.grad_power,
                "update_space": args.update_space,
                "mode": args.mode,
                "alpha_mean": float(alpha.mean()),
                "alpha_min_actual": float(alpha.min()),
                "alpha_max_actual": float(alpha.max()),
                "grad_penalty_mean": grad_penalty_mean,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
