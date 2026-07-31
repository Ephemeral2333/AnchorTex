#!/usr/bin/env python3
"""178: No-GT sparse high-frequency detail islands on 172/166 PC geometry.

    C_base = PC (166) for pcExpert; Screen for 172 screen288 fallbacks
    candidates = z(hf) > t_hf AND z(diff) > t_diff
    islands = connected components with N_min <= |CC| <= N_max
    keep top-M islands by mean score; cap at K% vertices
    porcelain gate: if mean(hf) and mean(diff) both low -> beta=0 (pure 172)
    C* = (1-beta)*PC + beta*Screen   with beta in {0, beta_max} on kept islands

Hyperparameters chosen by 6-fold held-out score:
    mean(mse_fused) + lambda * mean(relu(mse_fused - mse_pc))
subject to mean_beta <= beta_budget on held-out pcExpert objects.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointdreamer.pc_aligned_fusion_data import (  # noqa: E402
    assemble_172_style_root,
    build_vertex_adjacency,
    connected_components_on_mask,
    load_router_base_labels,
    save_json,
    transfer_features_to_pc,
    write_colored_obj,
)


def zscore(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (x - mean) / max(std, 1e-6)


def feature_stats(cache_loader, objects: list[str]) -> tuple[float, float, float, float]:
    hfs, diffs = [], []
    for name in objects:
        d = cache_loader(name)
        hfs.append(d["local_high_freq_score"])
        diffs.append(d["local_atlas_pc_diff"])
    hf = np.concatenate(hfs)
    diff = np.concatenate(diffs)
    return float(hf.mean()), float(hf.std()), float(diff.mean()), float(diff.std())


def compute_island_beta(
    data: dict[str, np.ndarray],
    hf_mean: float,
    hf_std: float,
    diff_mean: float,
    diff_std: float,
    t_hf: float,
    t_diff: float,
    n_min: int,
    n_max: int,
    max_islands: int,
    max_frac: float,
    beta_max: float,
    porcelain_hf_max: float,
    porcelain_diff_max: float,
    adj: list[list[int]] | None = None,
) -> tuple[np.ndarray, dict]:
    hf = data["local_high_freq_score"]
    diff = data["local_atlas_pc_diff"]
    n = hf.shape[0]
    mean_hf = float(hf.mean())
    mean_diff = float(diff.mean())
    beta = np.zeros(n, dtype=np.float32)
    info = {
        "mean_hf": mean_hf,
        "mean_diff": mean_diff,
        "porcelain_gated": False,
        "n_candidates": 0,
        "n_islands_raw": 0,
        "n_islands_kept": 0,
        "frac_beta": 0.0,
        "mean_beta": 0.0,
    }
    if mean_hf <= porcelain_hf_max and mean_diff <= porcelain_diff_max:
        info["porcelain_gated"] = True
        return beta, info

    cand = (zscore(hf, hf_mean, hf_std) > t_hf) & (zscore(diff, diff_mean, diff_std) > t_diff)
    info["n_candidates"] = int(cand.sum())
    if not np.any(cand):
        return beta, info

    if adj is None:
        adj = build_vertex_adjacency(data["faces"], n)
    comps = connected_components_on_mask(cand, adj)
    info["n_islands_raw"] = len(comps)
    scored = []
    for comp in comps:
        if comp.size < n_min or comp.size > n_max:
            continue
        score = float(hf[comp].mean() + diff[comp].mean())
        scored.append((score, comp))
    scored.sort(key=lambda x: -x[0])
    scored = scored[:max_islands]

    budget = max(1, int(round(max_frac * n)))
    kept = 0
    for _, comp in scored:
        if kept >= budget:
            break
        take = comp
        if kept + take.size > budget:
            # keep highest-score vertices inside island
            local = hf[take] + diff[take]
            order = np.argsort(-local)[: budget - kept]
            take = take[order]
        beta[take] = beta_max
        kept += int(take.size)
        info["n_islands_kept"] += 1

    info["frac_beta"] = float((beta > 0).mean())
    info["mean_beta"] = float(beta.mean())
    return beta, info


def object_scores(
    data: dict[str, np.ndarray],
    label: str,
    cfg: dict,
    stats: tuple[float, float, float, float],
    adj_cache: dict[str, list[list[int]]],
    name: str,
) -> tuple[float, float, float, float]:
    """Return mse_fused, mse_pc, mean_beta, penalty."""
    pc = data["pc_nearest_color"]
    screen = data["screen_splat_color"]
    gt = data["gt_color"]
    mse_pc = float(np.mean((pc - gt) ** 2))
    if label == "screen288":
        mse_f = float(np.mean((screen - gt) ** 2))
        return mse_f, mse_pc, 0.0, 0.0
    if name not in adj_cache:
        adj_cache[name] = build_vertex_adjacency(data["faces"], pc.shape[0])
    beta, _ = compute_island_beta(
        data,
        stats[0],
        stats[1],
        stats[2],
        stats[3],
        cfg["t_hf"],
        cfg["t_diff"],
        int(cfg["n_min"]),
        int(cfg["n_max"]),
        int(cfg["max_islands"]),
        cfg["max_frac"],
        cfg["beta_max"],
        cfg["porcelain_hf_max"],
        cfg["porcelain_diff_max"],
        adj_cache[name],
    )
    colors = (1.0 - beta[:, None]) * pc + beta[:, None] * screen
    mse_f = float(np.mean((colors - gt) ** 2))
    penalty = max(0.0, mse_f - mse_pc)
    return mse_f, mse_pc, float(beta.mean()), penalty


def default_grid() -> list[dict]:
    grid = []
    for t_hf, t_diff, n_min, n_max, max_islands, max_frac, beta_max, ph, pd in itertools.product(
        (0.5, 1.0, 1.5),
        (0.5, 1.0, 1.5),
        (50, 150),
        (8000, 20000),
        (1, 3, 5),
        (0.01, 0.03, 0.05),
        (0.5, 1.0),
        (0.02, 0.04),
        (0.04, 0.08),
    ):
        if n_min >= n_max:
            continue
        grid.append(
            {
                "t_hf": float(t_hf),
                "t_diff": float(t_diff),
                "n_min": int(n_min),
                "n_max": int(n_max),
                "max_islands": int(max_islands),
                "max_frac": float(max_frac),
                "beta_max": float(beta_max),
                "porcelain_hf_max": float(ph),
                "porcelain_diff_max": float(pd),
            }
        )
    return grid


def select_params(
    cache_loader,
    fold_assignment: dict[str, int],
    base_labels: dict[str, str],
    grid: list[dict],
    lambda_noworse: float,
    beta_budget: float,
) -> dict:
    objects = sorted(fold_assignment)
    folds = sorted(set(fold_assignment.values()))
    adj_cache: dict[str, list[list[int]]] = {}
    ranked = []
    for i, cfg in enumerate(grid):
        fold_scores = []
        fold_betas = []
        fold_penalties = []
        valid = True
        for fold in folds:
            train = [o for o in objects if fold_assignment[o] != fold]
            val = [o for o in objects if fold_assignment[o] == fold]
            stats = feature_stats(cache_loader, train)
            mses, betas, pens = [], [], []
            for name in val:
                data = cache_loader(name)
                mse_f, mse_pc, mean_b, pen = object_scores(
                    data, base_labels.get(name, "pcExpert"), cfg, stats, adj_cache, name
                )
                mses.append(mse_f)
                if base_labels.get(name, "pcExpert") == "pcExpert":
                    betas.append(mean_b)
                    pens.append(pen)
            mean_beta = float(np.mean(betas)) if betas else 0.0
            if mean_beta > beta_budget:
                valid = False
                break
            fold_scores.append(float(np.mean(mses)) + lambda_noworse * float(np.mean(pens)))
            fold_betas.append(mean_beta)
            fold_penalties.append(float(np.mean(pens)) if pens else 0.0)
        if not valid:
            continue
        ranked.append(
            {
                "cfg": cfg,
                "score": float(np.mean(fold_scores)),
                "mean_beta": float(np.mean(fold_betas)),
                "mean_penalty": float(np.mean(fold_penalties)),
            }
        )
        if (i + 1) % 50 == 0:
            print(f"[select] evaluated {i+1}/{len(grid)} valid={len(ranked)}", flush=True)

    ranked.sort(key=lambda r: r["score"])
    if not ranked:
        raise RuntimeError("No config satisfied beta_budget; relax constraints.")
    return {"best": ranked[0], "ranked": ranked[:40], "n_valid": len(ranked), "n_grid": len(grid)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pc-root",
        default="output/10_大狠劲视觉补图/166_PCNearestVertexColorFull54/full54_anchorGeom_pcNearestVertex_sub2",
    )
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
        "--router-root",
        default=(
            "output/10_大狠劲视觉补图/172_NoGTPCRouterFull54/"
            "full54_noGT_pcDefault_screenFallback_v1"
        ),
    )
    parser.add_argument(
        "--fold-assignment",
        default="output/10_大狠劲视觉补图/176_VertexFusionGateFull54/fold_predictions_main/fold_assignment.json",
    )
    parser.add_argument(
        "--cache-root",
        default="output/10_大狠劲视觉补图/178_SparseDetailIslandFull54/pc_aligned_features",
    )
    parser.add_argument(
        "--out-root",
        default="output/10_大狠劲视觉补图/178_SparseDetailIslandFull54/full54_sparse_island_v1",
    )
    parser.add_argument("--select-by-fold", action="store_true")
    parser.add_argument("--lambda-noworse", type=float, default=8.0)
    parser.add_argument("--beta-budget", type=float, default=0.03)
    parser.add_argument("--t-hf", type=float, default=1.0)
    parser.add_argument("--t-diff", type=float, default=1.0)
    parser.add_argument("--n-min", type=int, default=150)
    parser.add_argument("--n-max", type=int, default=8000)
    parser.add_argument("--max-islands", type=int, default=3)
    parser.add_argument("--max-frac", type=float, default=0.03)
    parser.add_argument("--beta-max", type=float, default=0.5)
    parser.add_argument("--porcelain-hf-max", type=float, default=0.04)
    parser.add_argument("--porcelain-diff-max", type=float, default=0.08)
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--compact-grid", action="store_true", help="Smaller grid for faster selection.")
    args = parser.parse_args()

    pc_root = Path(args.pc_root)
    features_root = Path(args.features_root)
    cache_root = Path(args.cache_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    base_labels = load_router_base_labels(Path(args.router_stats_csv))
    fold_assignment = json.loads(Path(args.fold_assignment).read_text(encoding="utf-8"))
    objects = sorted(fold_assignment)
    router_root = Path(args.router_root)

    def cache_loader(name: str):
        return transfer_features_to_pc(features_root, pc_root, name, cache_root, args.cls_id)

    # Warm cache
    for name in objects:
        print(f"[cache] {name}", flush=True)
        cache_loader(name)

    cfg = {
        "t_hf": args.t_hf,
        "t_diff": args.t_diff,
        "n_min": args.n_min,
        "n_max": args.n_max,
        "max_islands": args.max_islands,
        "max_frac": args.max_frac,
        "beta_max": args.beta_max,
        "porcelain_hf_max": args.porcelain_hf_max,
        "porcelain_diff_max": args.porcelain_diff_max,
    }
    selection = None
    if args.select_by_fold:
        if args.compact_grid:
            grid = []
            for t_hf, t_diff, n_min, max_islands, max_frac, beta_max, ph in itertools.product(
                (0.75, 1.25),
                (0.75, 1.25),
                (100, 200),
                (1, 3),
                (0.02, 0.04),
                (0.5, 1.0),
                (0.03, 0.05),
            ):
                grid.append(
                    {
                        "t_hf": float(t_hf),
                        "t_diff": float(t_diff),
                        "n_min": int(n_min),
                        "n_max": 15000,
                        "max_islands": int(max_islands),
                        "max_frac": float(max_frac),
                        "beta_max": float(beta_max),
                        "porcelain_hf_max": float(ph),
                        "porcelain_diff_max": float(ph * 2.0),
                    }
                )
        else:
            grid = default_grid()
        print(f"[select] grid size={len(grid)} beta_budget={args.beta_budget}", flush=True)
        selection = select_params(
            cache_loader, fold_assignment, base_labels, grid, args.lambda_noworse, args.beta_budget
        )
        cfg = selection["best"]["cfg"]
        save_json(out_root / "param_selection.json", selection)
        print(f"[select] best={cfg} score={selection['best']['score']:.6f}", flush=True)

    # Global stats from all objects for final build (params already CV-selected).
    stats = feature_stats(cache_loader, objects)
    adj_cache: dict[str, list[list[int]]] = {}

    def write_fn(name: str) -> dict:
        data = cache_loader(name)
        if name not in adj_cache:
            adj_cache[name] = build_vertex_adjacency(data["faces"], data["vertices"].shape[0])
        beta, info = compute_island_beta(
            data,
            stats[0],
            stats[1],
            stats[2],
            stats[3],
            cfg["t_hf"],
            cfg["t_diff"],
            int(cfg["n_min"]),
            int(cfg["n_max"]),
            int(cfg["max_islands"]),
            cfg["max_frac"],
            cfg["beta_max"],
            cfg["porcelain_hf_max"],
            cfg["porcelain_diff_max"],
            adj_cache[name],
        )
        colors = np.clip(
            (1.0 - beta[:, None]) * data["pc_nearest_color"] + beta[:, None] * data["screen_splat_color"],
            0.0,
            1.0,
        ).astype(np.float32)
        out_obj = out_root / "meshes" / args.cls_id / name / "models" / "model_normalized.obj"
        write_colored_obj(data["vertices"], data["faces"], colors, out_obj)
        mse_f = float(np.mean((colors - data["gt_color"]) ** 2))
        mse_pc = float(np.mean((data["pc_nearest_color"] - data["gt_color"]) ** 2))
        row = {
            "vertices": int(data["vertices"].shape[0]),
            "mse": mse_f,
            "mse_pc": mse_pc,
            **info,
        }
        print(row | {"object": name}, flush=True)
        return row

    logs = assemble_172_style_root(
        out_root, base_labels, objects, pc_root, router_root, write_fn, args.cls_id
    )
    summary = {
        "cfg": cfg,
        "stats": {
            "hf_mean": stats[0],
            "hf_std": stats[1],
            "diff_mean": stats[2],
            "diff_std": stats[3],
        },
        "selection_best": None if selection is None else selection["best"],
        "objects": logs,
        "mean_beta_pcExpert": float(
            np.mean([r.get("mean_beta", 0.0) for r in logs if r.get("base") == "pcExpert"])
        ),
    }
    save_json(out_root / "sparse_island_root_summary.json", summary)
    with (out_root / "sparse_island_stats.csv").open("w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in logs for k in r})
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(logs)
    print(f"[done] {out_root} mean_beta_pcExpert={summary['mean_beta_pcExpert']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
