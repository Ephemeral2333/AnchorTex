#!/usr/bin/env python3
"""Train the Learned Per-Vertex Confidence Blending gate with object-level k-fold CV.

Inputs are the per-object .npz feature files produced by
`scripts/export_per_vertex_fusion_features.py`. For every vertex v we predict
`alpha(v) in [0, 1]` from *no-GT, input-side* local features only:

    local_nn_dist, local_atlas_pc_diff, local_pc_color_std,
    local_point_density, local_high_freq_score

and blend:

    final_color(v) = alpha(v) * screen_splat_color(v) + (1 - alpha(v)) * pc_nearest_color(v)

Training objective is *direct color regression* against the GT color baked
from the native GSO texture (not a regression onto the noisy closed-form
`oracle_alpha`, which is ill-conditioned whenever screen and PC colors are
already close -- see 176 feature-export sanity plot). A soft "no-worse"
hinge penalizes predictions that are worse than the better of the two single
experts at a vertex, matching the plan's safety-net requirement.

Cross-validation is done by object (k-fold over the 54 objects), so every
prediction comes from a fold that never saw that object's vertices during
training -- no test-set leakage, unlike write-gate's early mistakes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ALL_FEATURES = [
    "local_nn_dist",
    "local_atlas_pc_diff",
    "local_pc_color_std",
    "local_point_density",
    "local_high_freq_score",
]


class FusionGateMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


def load_objects(features_root: Path, feature_names: list[str]) -> dict[str, dict[str, np.ndarray]]:
    data = {}
    for npz_path in sorted(features_root.glob("*.npz")):
        name = npz_path.stem
        d = np.load(npz_path)
        if "gt_color" not in d:
            continue
        raw = np.stack([np.log1p(d[f]) if f in ("local_nn_dist", "local_point_density") else d[f] for f in feature_names], axis=-1)
        data[name] = {
            "features": raw.astype(np.float32),
            "screen_color": d["screen_splat_color"].astype(np.float32),
            "pc_color": d["pc_nearest_color"].astype(np.float32),
            "gt_color": d["gt_color"].astype(np.float32),
            "oracle_alpha": d["oracle_alpha"].astype(np.float32),
        }
    return data


def make_folds(object_names: list[str], k: int, seed: int) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    order = list(object_names)
    rng.shuffle(order)
    return {name: i % k for i, name in enumerate(order)}


def color_mse(color: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return ((color - gt) ** 2).mean(dim=-1)


def train_one_fold(
    train_data: dict[str, dict[str, np.ndarray]],
    feature_dim: int,
    epochs: int,
    lr: float,
    lambda_noworse: float,
    device: torch.device,
    hidden: int,
    batch_size: int,
    diff_weighted_loss: bool = False,
    alpha_prior_pc: float = 0.0,
) -> tuple[FusionGateMLP, np.ndarray, np.ndarray]:
    feats = np.concatenate([v["features"] for v in train_data.values()], axis=0)
    screen = np.concatenate([v["screen_color"] for v in train_data.values()], axis=0)
    pc = np.concatenate([v["pc_color"] for v in train_data.values()], axis=0)
    gt = np.concatenate([v["gt_color"] for v in train_data.values()], axis=0)

    mean = feats.mean(axis=0)
    std = feats.std(axis=0) + 1e-6
    feats_norm = (feats - mean) / std

    feats_t = torch.from_numpy(feats_norm).to(device)
    screen_t = torch.from_numpy(screen).to(device)
    pc_t = torch.from_numpy(pc).to(device)
    gt_t = torch.from_numpy(gt).to(device)

    model = FusionGateMLP(feature_dim, hidden=hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    n = feats_t.shape[0]
    error_pc = color_mse(pc_t, gt_t)
    error_screen = color_mse(screen_t, gt_t)
    best_single = torch.minimum(error_pc, error_screen)

    # B2 fix 1: vertices where the two experts already agree carry no routing
    # information but dominate the plain-MSE loss; re-weight by |screen - pc|
    # so the gate is trained mostly where the decision actually matters.
    if diff_weighted_loss:
        expert_diff = (screen_t - pc_t).abs().mean(dim=-1)
        sample_weight = expert_diff / (expert_diff.mean() + 1e-8)
    else:
        sample_weight = torch.ones(n, device=device)

    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            alpha = model(feats_t[idx])
            blended = alpha.unsqueeze(-1) * screen_t[idx] + (1 - alpha).unsqueeze(-1) * pc_t[idx]
            err_pred = color_mse(blended, gt_t[idx])
            hinge = torch.relu(err_pred - best_single[idx])
            w = sample_weight[idx]
            loss = (w * err_pred).mean() + lambda_noworse * (w * hinge).mean()
            if alpha_prior_pc > 0:
                # B2 fix 2: prior toward the PC expert (alpha -> 0), matching the
                # corrected-protocol evidence that PC colors are the safer default;
                # the gate must earn its trust in the Screen-Splat branch.
                loss = loss + alpha_prior_pc * (alpha**2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * idx.shape[0]
        if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == 0:
            print(f"    epoch {epoch + 1}/{epochs} loss={total_loss / n:.6f}", flush=True)

    return model, mean, std


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--k-folds", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--lambda-noworse", type=float, default=1.0, help="Set to 0 for the no-safety-net ablation.")
    parser.add_argument("--drop-features", nargs="*", default=[], help="Ablation: feature names to exclude, e.g. local_high_freq_score.")
    parser.add_argument("--object-level-route", action="store_true", help="Ablation: collapse per-vertex alpha to a single per-object hard choice.")
    parser.add_argument("--diff-weighted-loss", action="store_true", help="B2 fix: weight the loss by |screen-pc| so decision-relevant vertices dominate.")
    parser.add_argument("--alpha-prior-pc", type=float, default=0.0, help="B2 fix: L2 prior pulling alpha toward 0 (PC expert default).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    feature_names = [f for f in ALL_FEATURES if f not in args.drop_features]
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    features_root = Path(args.features_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    pred_dir = out_root / "predicted_alpha"
    pred_dir.mkdir(parents=True, exist_ok=True)

    data = load_objects(features_root, feature_names)
    object_names = sorted(data.keys())
    print(f"Loaded {len(object_names)} objects with GT labels, feature_dim={len(feature_names)} ({feature_names})")

    folds = make_folds(object_names, args.k_folds, args.seed)
    (out_root / "fold_assignment.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")

    diagnostics = []
    for fold_i in range(args.k_folds):
        train_names = [n for n in object_names if folds[n] != fold_i]
        held_names = [n for n in object_names if folds[n] == fold_i]
        print(f"[fold {fold_i}] train={len(train_names)} held_out={len(held_names)}: {held_names}")

        train_data = {n: data[n] for n in train_names}
        model, mean, std = train_one_fold(
            train_data,
            feature_dim=len(feature_names),
            epochs=args.epochs,
            lr=args.lr,
            lambda_noworse=args.lambda_noworse,
            device=device,
            hidden=args.hidden,
            batch_size=args.batch_size,
            diff_weighted_loss=args.diff_weighted_loss,
            alpha_prior_pc=args.alpha_prior_pc,
        )
        model.eval()

        for name in held_names:
            d = data[name]
            feats_norm = (d["features"] - mean) / std
            with torch.no_grad():
                alpha = model(torch.from_numpy(feats_norm).to(device)).cpu().numpy()

            if args.object_level_route:
                alpha = np.full_like(alpha, 1.0 if alpha.mean() >= 0.5 else 0.0)

            blended = alpha[:, None] * d["screen_color"] + (1 - alpha[:, None]) * d["pc_color"]
            err_pred = float(np.mean((blended - d["gt_color"]) ** 2))
            err_pc = float(np.mean((d["pc_color"] - d["gt_color"]) ** 2))
            err_screen = float(np.mean((d["screen_color"] - d["gt_color"]) ** 2))
            corr = float(np.corrcoef(alpha, d["oracle_alpha"])[0, 1]) if alpha.std() > 1e-8 else float("nan")
            row = {
                "object": name,
                "fold": fold_i,
                "mean_alpha": float(alpha.mean()),
                "mean_oracle_alpha": float(d["oracle_alpha"].mean()),
                "alpha_oracle_corr": corr,
                "gt_diag_mse_pred": err_pred,
                "gt_diag_mse_pc_only": err_pc,
                "gt_diag_mse_screen_only": err_screen,
                "gt_diag_mse_best_single": min(err_pc, err_screen),
                "worse_than_best_single": err_pred > min(err_pc, err_screen) + 1e-9,
            }
            diagnostics.append(row)
            np.savez_compressed(pred_dir / f"{name}.npz", alpha=alpha.astype(np.float32))
            print(f"  [{name}] {row}", flush=True)

    n_worse = sum(r["worse_than_best_single"] for r in diagnostics)
    summary = {
        "args": vars(args),
        "feature_names": feature_names,
        "num_objects": len(object_names),
        "num_worse_than_best_single": n_worse,
        "mean_gt_diag_mse_pred": float(np.mean([r["gt_diag_mse_pred"] for r in diagnostics])),
        "mean_gt_diag_mse_pc_only": float(np.mean([r["gt_diag_mse_pc_only"] for r in diagnostics])),
        "mean_gt_diag_mse_screen_only": float(np.mean([r["gt_diag_mse_screen_only"] for r in diagnostics])),
        "mean_gt_diag_mse_best_single": float(np.mean([r["gt_diag_mse_best_single"] for r in diagnostics])),
        "mean_alpha_oracle_corr": float(np.nanmean([r["alpha_oracle_corr"] for r in diagnostics])),
    }
    (out_root / "training_summary.json").write_text(json.dumps({"summary": summary, "objects": diagnostics}, indent=2), encoding="utf-8")
    print(f"[done] wrote {out_root}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
