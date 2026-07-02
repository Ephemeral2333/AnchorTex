#!/usr/bin/env python3
"""Predict no-target object-level atlas update alpha from view statistics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0 > 0.5


def gray_grad(rgb: np.ndarray) -> np.ndarray:
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    padded = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    dx = 0.5 * (padded[1:-1, 2:] - padded[1:-1, :-2])
    dy = 0.5 * (padded[2:, 1:-1] - padded[:-2, 1:-1])
    return np.sqrt(dx * dx + dy * dy)


def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return 0.0
    return float(values[mask].mean())


def object_features(view_dir: Path, view_num: int) -> np.ndarray:
    vals = []
    for idx in range(view_num):
        base = load_rgb(view_dir / f"{idx}_base.png")
        update = load_rgb(view_dir / f"{idx}_inpainted.png")
        c_prior_path = view_dir / f"{idx}_c_prior.png"
        c_prior = load_rgb(c_prior_path) if c_prior_path.exists() else base
        mask = load_mask(view_dir / f"{idx}_mask.png")
        delta = np.abs(update - base).mean(axis=-1)
        base_c = np.abs(base - c_prior).mean(axis=-1)
        update_c = np.abs(update - c_prior).mean(axis=-1)
        grad_delta = np.abs(gray_grad(update) - gray_grad(base))
        gate_path = view_dir / f"{idx}_gate.png"
        if gate_path.exists():
            gate = np.asarray(Image.open(gate_path).convert("L"), dtype=np.float32) / 255.0
            gate_mean = masked_mean(gate, mask)
        else:
            gate_mean = 0.0
        vals.append(
            [
                float(mask.mean()),
                masked_mean(delta, mask),
                masked_mean(delta * delta, mask),
                masked_mean(base_c, mask),
                masked_mean(update_c, mask),
                masked_mean(update_c - base_c, mask),
                masked_mean(gray_grad(base), mask),
                masked_mean(gray_grad(update), mask),
                masked_mean(grad_delta, mask),
                gate_mean,
            ]
        )
    return np.asarray(vals, dtype=np.float32).mean(axis=0)


def oracle_alpha(view_dir: Path, view_num: int, alphas: np.ndarray) -> float:
    errs = []
    for alpha in alphas:
        view_errs = []
        for idx in range(view_num):
            base = load_rgb(view_dir / f"{idx}_base.png")
            update = load_rgb(view_dir / f"{idx}_inpainted.png")
            target = load_rgb(view_dir / f"{idx}_target.png")
            mask = load_mask(view_dir / f"{idx}_mask.png")
            hybrid = np.clip(base * (1.0 - alpha) + update * alpha, 0.0, 1.0)
            err = np.abs(hybrid - target).mean(axis=-1)
            view_errs.append(masked_mean(err, mask))
        errs.append(float(np.mean(view_errs)))
    return float(alphas[int(np.argmin(errs))])


def fit_ridge(x: np.ndarray, y: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    xn = (x - mean) / std
    xb = np.concatenate([xn, np.ones((xn.shape[0], 1), dtype=np.float32)], axis=1)
    eye = np.eye(xb.shape[1], dtype=np.float32)
    eye[-1, -1] = 0.0
    w = np.linalg.solve(xb.T @ xb + ridge * eye, xb.T @ y)
    return w, mean, std


def predict_alpha(features: np.ndarray, w: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    x = (features - mean) / std
    xb = np.concatenate([x, np.ones((1,), dtype=np.float32)])
    return float(np.clip(xb @ w, 0.0, 1.0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-root", required=True)
    parser.add_argument("--predict", nargs="+", default=None, help="name=views_dir entries")
    parser.add_argument("--loo-all", action="store_true", help="Leave-one-object-out alpha prediction for every object under candidate-root.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--view-num", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--alpha-step", type=float, default=0.05)
    parser.add_argument("--alpha-max", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.loo_all and args.predict:
        raise ValueError("--loo-all and --predict are mutually exclusive")
    if not args.loo_all and not args.predict:
        raise ValueError("Either --loo-all or --predict is required")

    candidate_root = Path(args.candidate_root)
    alphas = np.arange(0.0, args.alpha_max + args.alpha_step * 0.5, args.alpha_step, dtype=np.float32)
    if len(alphas) < 2:
        raise ValueError("--alpha-max/--alpha-step produced fewer than two alpha candidates")

    all_features = {}
    all_oracles = {}
    rows = []
    for obj_dir in sorted(candidate_root.iterdir()):
        view_dir = obj_dir / "views"
        if not view_dir.exists():
            continue
        feat = object_features(view_dir, args.view_num)
        alpha = oracle_alpha(view_dir, args.view_num, alphas)
        all_features[obj_dir.name] = feat
        all_oracles[obj_dir.name] = alpha
        rows.append({"name": obj_dir.name, "oracle_alpha": alpha, **{f"f{i}": float(v) for i, v in enumerate(feat)}})

    if args.loo_all:
        predict_entries = {name: candidate_root / name / "views" for name in sorted(all_features)}
    else:
        predict_entries = {}
        for item in args.predict or []:
            name, view_dir = item.split("=", 1)
            predict_entries[name] = Path(view_dir)

    predictions = []
    for name, view_dir in predict_entries.items():
        train_names = [candidate_name for candidate_name in sorted(all_features) if candidate_name != name]
        if not train_names:
            raise ValueError(f"No training objects available for {name}")
        train_x_arr = np.asarray([all_features[candidate_name] for candidate_name in train_names], dtype=np.float32)
        train_y_arr = np.asarray([all_oracles[candidate_name] for candidate_name in train_names], dtype=np.float32)
        w, mean, std = fit_ridge(train_x_arr, train_y_arr, args.ridge)
        feat = all_features[name] if name in all_features else object_features(view_dir, args.view_num)
        alpha = predict_alpha(feat, w, mean, std)
        predictions.append(
            {
                "name": name,
                "views": str(view_dir),
                "pred_alpha": alpha,
                "oracle_alpha": all_oracles.get(name),
                **{f"f{i}": float(v) for i, v in enumerate(feat)},
            }
        )

    with (out / "train_alpha_rows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "predictions.json").open("w") as f:
        json.dump(
            {
                "predictions": predictions,
                "ridge": args.ridge,
                "alpha_step": args.alpha_step,
                "alpha_max": args.alpha_max,
                "loo_all": args.loo_all,
            },
            f,
            indent=2,
        )
    print(json.dumps({"predictions": predictions}, indent=2))


if __name__ == "__main__":
    main()
