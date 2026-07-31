#!/usr/bin/env python3
"""177: No-GT local high-frequency detail injection on a 172-style base.

Generalizes the 174 clock dial hand-blend without object-name hardcoding:

    C_base(v) = PC color          if object uses 172 pcExpert default
              = Screen-Splat color if object is a 172 Screen fallback
    β(v)      = β_max * sigmoid(a * z(hf) + b * z(diff) - t)
    C*(v)     = (1 - β(v)) * C_base(v) + β(v) * C_screen(v)

Features come from export_per_vertex_fusion_features.py (same wedge mesh as 176).
Hyperparameters are chosen by 6-fold held-out *vertex* GT MSE (no official
full54 metric peeking). Geometry is the feature/wedge mesh (not the 80k PC
symlink mesh), so results are apples-to-apples with 176.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def write_obj_with_vertex_colors(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for v, c in zip(vertices, colors):
            f.write(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f} {c[0]:.7f} {c[1]:.7f} {c[2]:.7f}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def load_router_base_labels(stats_csv: Path) -> dict[str, str]:
    rows = list(csv.DictReader(stats_csv.open(encoding="utf-8")))
    return {r["object"]: r["selected_label"] for r in rows}


def zscore(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (x - mean) / max(std, 1e-6)


def compute_beta(
    hf: np.ndarray,
    diff: np.ndarray,
    hf_mean: float,
    hf_std: float,
    diff_mean: float,
    diff_std: float,
    beta_max: float,
    a: float,
    b: float,
    t: float,
) -> np.ndarray:
    logit = a * zscore(hf, hf_mean, hf_std) + b * zscore(diff, diff_mean, diff_std) - t
    return (beta_max * sigmoid(logit)).astype(np.float32)


def feature_stats(features_root: Path, objects: list[str]) -> tuple[float, float, float, float]:
    hfs, diffs = [], []
    for name in objects:
        d = np.load(features_root / f"{name}.npz")
        hfs.append(d["local_high_freq_score"])
        diffs.append(d["local_atlas_pc_diff"])
    hf = np.concatenate(hfs)
    diff = np.concatenate(diffs)
    return float(hf.mean()), float(hf.std()), float(diff.mean()), float(diff.std())


def object_mse(
    features_root: Path,
    name: str,
    base_label: str,
    beta_max: float,
    a: float,
    b: float,
    t: float,
    hf_mean: float,
    hf_std: float,
    diff_mean: float,
    diff_std: float,
) -> tuple[float, float]:
    d = np.load(features_root / f"{name}.npz")
    screen = d["screen_splat_color"]
    pc = d["pc_nearest_color"]
    gt = d["gt_color"]
    base = screen if base_label == "screen288" else pc
    if base_label == "screen288":
        beta = np.zeros((screen.shape[0],), dtype=np.float32)
        colors = screen
    else:
        beta = compute_beta(
            d["local_high_freq_score"],
            d["local_atlas_pc_diff"],
            hf_mean,
            hf_std,
            diff_mean,
            diff_std,
            beta_max,
            a,
            b,
            t,
        )
        colors = (1.0 - beta[:, None]) * base + beta[:, None] * screen
    mse = float(np.mean((colors - gt) ** 2))
    return mse, float(beta.mean())


def select_params_by_fold_mse(
    features_root: Path,
    fold_assignment: dict[str, int],
    base_labels: dict[str, str],
    grid: list[dict[str, float]],
) -> dict:
    objects = sorted(fold_assignment)
    folds = sorted(set(fold_assignment.values()))
    # Aggregate held-out MSE for each config (apply train-fold feature stats).
    scores = {i: [] for i in range(len(grid))}
    mean_betas = {i: [] for i in range(len(grid))}
    for fold in folds:
        train = [o for o in objects if fold_assignment[o] != fold]
        val = [o for o in objects if fold_assignment[o] == fold]
        hf_mean, hf_std, diff_mean, diff_std = feature_stats(features_root, train)
        for i, cfg in enumerate(grid):
            mses, betas = [], []
            for name in val:
                mse, mean_b = object_mse(
                    features_root,
                    name,
                    base_labels.get(name, "pcExpert"),
                    cfg["beta_max"],
                    cfg["a"],
                    cfg["b"],
                    cfg["t"],
                    hf_mean,
                    hf_std,
                    diff_mean,
                    diff_std,
                )
                mses.append(mse)
                betas.append(mean_b)
            scores[i].append(float(np.mean(mses)))
            mean_betas[i].append(float(np.mean(betas)))

    ranked = []
    for i, cfg in enumerate(grid):
        ranked.append(
            {
                "cfg": cfg,
                "mean_held_out_mse": float(np.mean(scores[i])),
                "mean_beta": float(np.mean(mean_betas[i])),
            }
        )
    ranked.sort(key=lambda r: r["mean_held_out_mse"])
    best = ranked[0]
    return {"best": best, "ranked": ranked}


def build_root(
    features_root: Path,
    out_root: Path,
    base_labels: dict[str, str],
    objects: list[str],
    beta_max: float,
    a: float,
    b: float,
    t: float,
    hf_mean: float,
    hf_std: float,
    diff_mean: float,
    diff_std: float,
    cls_id: str,
) -> list[dict]:
    logs = []
    for name in objects:
        d = np.load(features_root / f"{name}.npz")
        screen = d["screen_splat_color"]
        pc = d["pc_nearest_color"]
        label = base_labels.get(name, "pcExpert")
        if label == "screen288":
            beta = np.zeros((screen.shape[0],), dtype=np.float32)
            colors = screen
            base_name = "screen288"
        else:
            beta = compute_beta(
                d["local_high_freq_score"],
                d["local_atlas_pc_diff"],
                hf_mean,
                hf_std,
                diff_mean,
                diff_std,
                beta_max,
                a,
                b,
                t,
            )
            colors = (1.0 - beta[:, None]) * pc + beta[:, None] * screen
            base_name = "pcExpert"
        colors = np.clip(colors, 0.0, 1.0).astype(np.float32)
        out_obj = out_root / "meshes" / cls_id / name / "models" / "model_normalized.obj"
        write_obj_with_vertex_colors(d["vertices"], d["faces"], colors, out_obj)
        row = {
            "object": name,
            "base": base_name,
            "vertices": int(d["vertices"].shape[0]),
            "mean_beta": float(beta.mean()),
            "p90_beta": float(np.percentile(beta, 90)),
            "frac_beta_gt_0.1": float((beta > 0.1).mean()),
        }
        logs.append(row)
        print(row, flush=True)
    return logs


def default_grid() -> list[dict[str, float]]:
    grid = []
    for beta_max in (0.25, 0.50):
        for a in (1.0, 1.5):
            for b in (0.5, 1.0):
                for t in (0.5, 1.0, 1.5):
                    grid.append({"beta_max": beta_max, "a": a, "b": b, "t": t})
    return grid


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-root",
        default="output/10_大狠劲视觉补图/176_VertexFusionGateFull54/features_full54",
    )
    parser.add_argument(
        "--router-stats-csv",
        default=(
            "output/10_大狠劲视觉补图/172_NoGTPCRouterFull54/"
            "full54_noGT_pcDefault_screenFallback_v1/no_gt_pc_screen_router_stats.csv"
        ),
    )
    parser.add_argument(
        "--fold-assignment",
        default="output/10_大狠劲视觉补图/176_VertexFusionGateFull54/fold_predictions_main/fold_assignment.json",
    )
    parser.add_argument(
        "--out-root",
        default="output/10_大狠劲视觉补图/177_NoGTLocalHFDetailFull54/full54_noGT_localHF_detail_v1",
    )
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--select-by-fold-mse", action="store_true", help="Pick (β_max,a,b,t) by 6-fold vertex MSE.")
    parser.add_argument("--beta-max", type=float, default=0.50)
    parser.add_argument("--a", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=1.0)
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--objects", nargs="*", default=None)
    args = parser.parse_args()

    features_root = Path(args.features_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    base_labels = load_router_base_labels(Path(args.router_stats_csv))
    fold_assignment = json.loads(Path(args.fold_assignment).read_text(encoding="utf-8"))
    objects = sorted(fold_assignment)
    if args.objects:
        keep = set(args.objects)
        objects = [o for o in objects if o in keep]

    selection = None
    beta_max, a, b, t = args.beta_max, args.a, args.b, args.t
    if args.select_by_fold_mse:
        selection = select_params_by_fold_mse(features_root, fold_assignment, base_labels, default_grid())
        cfg = selection["best"]["cfg"]
        beta_max, a, b, t = cfg["beta_max"], cfg["a"], cfg["b"], cfg["t"]
        print(f"[select] best cfg={cfg} held_out_mse={selection['best']['mean_held_out_mse']:.6f}", flush=True)
        (out_root / "param_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    # Global feature stats from all objects (params already chosen via CV if enabled).
    hf_mean, hf_std, diff_mean, diff_std = feature_stats(features_root, sorted(fold_assignment))
    logs = build_root(
        features_root,
        out_root,
        base_labels,
        objects,
        beta_max,
        a,
        b,
        t,
        hf_mean,
        hf_std,
        diff_mean,
        diff_std,
        args.cls_id,
    )
    summary = {
        "args": {
            "features_root": str(features_root),
            "router_stats_csv": args.router_stats_csv,
            "beta_max": beta_max,
            "a": a,
            "b": b,
            "t": t,
            "hf_mean": hf_mean,
            "hf_std": hf_std,
            "diff_mean": diff_mean,
            "diff_std": diff_std,
            "select_by_fold_mse": bool(args.select_by_fold_mse),
        },
        "selection_best": None if selection is None else selection["best"],
        "objects": logs,
        "mean_beta_all": float(np.mean([r["mean_beta"] for r in logs])),
    }
    (out_root / "local_hf_detail_root_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] wrote {out_root} mean_beta={summary['mean_beta_all']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
