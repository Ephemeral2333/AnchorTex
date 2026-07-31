#!/usr/bin/env python3
"""Phase 0: GT-oracle ceilings for sparse Screen detail on 166/172 PC geometry.

Oracles (pcExpert objects only; screen288 kept as 172 Screen):
  O1 Sparse-GT: blend Screen where ||C_s-GT|| < ||C_pc-GT|| with fixed alpha
  O2 TopK-GT:   blend only top-k% Screen-advantage vertices
  O3 174-style: Crosley only, whole-object alpha=0.5 with Screen288 (not dial refine)

Features/colors are NN-transferred from 176 feature NPZs onto 166 PC meshes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointdreamer.pc_aligned_fusion_data import (  # noqa: E402
    assemble_172_style_root,
    load_router_base_labels,
    pc_obj_path,
    read_colored_obj,
    save_json,
    transfer_features_to_pc,
    write_colored_obj,
)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def diagnose_object(data: dict[str, np.ndarray], label: str, alpha: float, topk: float | None) -> dict:
    pc = data["pc_nearest_color"]
    screen = data["screen_splat_color"]
    gt = data["gt_color"]
    if label == "screen288":
        return {
            "mse_pc": mse(pc, gt),
            "mse_screen": mse(screen, gt),
            "mse_o1": mse(screen, gt),
            "mse_o2": mse(screen, gt),
            "frac_screen_better": 0.0,
            "mean_beta_o1": 0.0,
            "mean_beta_o2": 0.0,
        }

    err_pc = np.mean((pc - gt) ** 2, axis=1)
    err_sc = np.mean((screen - gt) ** 2, axis=1)
    better = err_sc < err_pc
    beta1 = better.astype(np.float32) * alpha
    c1 = (1.0 - beta1[:, None]) * pc + beta1[:, None] * screen

    if topk is None:
        topk = 0.05
    adv = err_pc - err_sc
    k = max(1, int(round(topk * adv.shape[0])))
    idx = np.argpartition(-adv, k - 1)[:k]
    beta2 = np.zeros(adv.shape[0], dtype=np.float32)
    # only keep vertices that are actually better
    keep = idx[adv[idx] > 0]
    beta2[keep] = alpha
    c2 = (1.0 - beta2[:, None]) * pc + beta2[:, None] * screen

    return {
        "mse_pc": mse(pc, gt),
        "mse_screen": mse(screen, gt),
        "mse_o1": mse(c1, gt),
        "mse_o2": mse(c2, gt),
        "frac_screen_better": float(better.mean()),
        "mean_beta_o1": float(beta1.mean()),
        "mean_beta_o2": float(beta2.mean()),
    }


def build_o1_colors(data: dict[str, np.ndarray], alpha: float) -> tuple[np.ndarray, np.ndarray]:
    pc = data["pc_nearest_color"]
    screen = data["screen_splat_color"]
    gt = data["gt_color"]
    err_pc = np.mean((pc - gt) ** 2, axis=1)
    err_sc = np.mean((screen - gt) ** 2, axis=1)
    beta = ((err_sc < err_pc).astype(np.float32)) * alpha
    colors = np.clip((1.0 - beta[:, None]) * pc + beta[:, None] * screen, 0.0, 1.0)
    return colors.astype(np.float32), beta


def build_o2_colors(data: dict[str, np.ndarray], alpha: float, topk: float) -> tuple[np.ndarray, np.ndarray]:
    pc = data["pc_nearest_color"]
    screen = data["screen_splat_color"]
    gt = data["gt_color"]
    err_pc = np.mean((pc - gt) ** 2, axis=1)
    err_sc = np.mean((screen - gt) ** 2, axis=1)
    adv = err_pc - err_sc
    k = max(1, int(round(topk * adv.shape[0])))
    idx = np.argpartition(-adv, k - 1)[:k]
    beta = np.zeros(adv.shape[0], dtype=np.float32)
    keep = idx[adv[idx] > 0]
    beta[keep] = alpha
    colors = np.clip((1.0 - beta[:, None]) * pc + beta[:, None] * screen, 0.0, 1.0)
    return colors.astype(np.float32), beta


def build_o3_clock(data: dict[str, np.ndarray], alpha: float) -> tuple[np.ndarray, np.ndarray]:
    pc = data["pc_nearest_color"]
    screen = data["screen_splat_color"]
    beta = np.full((pc.shape[0],), alpha, dtype=np.float32)
    colors = np.clip((1.0 - beta[:, None]) * pc + beta[:, None] * screen, 0.0, 1.0)
    return colors.astype(np.float32), beta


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
        "--cache-root",
        default="output/10_大狠劲视觉补图/178_SparseDetailIslandFull54/pc_aligned_features",
    )
    parser.add_argument(
        "--out-root",
        default="output/10_大狠劲视觉补图/178_SparseDetailIslandFull54/oracle",
    )
    parser.add_argument("--mode", choices=["diagnose", "build-o1", "build-o2", "build-o3"], default="diagnose")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--topk", type=float, default=0.05, help="O2 fraction of vertices.")
    parser.add_argument("--alpha-grid", nargs="*", type=float, default=[0.5, 1.0])
    parser.add_argument("--topk-grid", nargs="*", type=float, default=[0.02, 0.05, 0.10])
    parser.add_argument("--clock-object", default="Crosley_Alarm_Clock_Vintage_Metal")
    parser.add_argument("--cls-id", default="google_scanned_objects")
    args = parser.parse_args()

    pc_root = Path(args.pc_root)
    features_root = Path(args.features_root)
    cache_root = Path(args.cache_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    base_labels = load_router_base_labels(Path(args.router_stats_csv))
    objects = sorted(base_labels)

    # Alignment report
    align_rows = []
    for name in objects:
        pc_v, _, _ = read_colored_obj(pc_obj_path(pc_root, name, args.cls_id))
        feat = np.load(features_root / f"{name}.npz")
        align_rows.append(
            {
                "object": name,
                "pc_vertices": int(pc_v.shape[0]),
                "feat_vertices": int(feat["vertices"].shape[0]),
                "same_count": bool(pc_v.shape[0] == feat["vertices"].shape[0]),
            }
        )
    save_json(out_root / "vertex_alignment.json", {"note": "NN transfer required if same_count false", "objects": align_rows})

    if args.mode == "diagnose":
        rows = []
        for name in objects:
            print(f"[transfer] {name}", flush=True)
            data = transfer_features_to_pc(features_root, pc_root, name, cache_root, args.cls_id)
            label = base_labels[name]
            best_o1 = None
            for a in args.alpha_grid:
                d = diagnose_object(data, label, a, None)
                d["object"] = name
                d["label"] = label
                d["alpha"] = a
                d["mean_feat_nn_dist"] = float(data["feat_nn_dist"].mean())
                rows.append(d)
                if best_o1 is None or d["mse_o1"] < best_o1["mse_o1"]:
                    best_o1 = d
            for a in args.alpha_grid:
                for k in args.topk_grid:
                    d = diagnose_object(data, label, a, k)
                    rows.append(
                        {
                            "object": name,
                            "label": label,
                            "alpha": a,
                            "topk": k,
                            "mse_pc": d["mse_pc"],
                            "mse_screen": d["mse_screen"],
                            "mse_o2": d["mse_o2"],
                            "mean_beta_o2": d["mean_beta_o2"],
                            "frac_screen_better": d["frac_screen_better"],
                        }
                    )
            # O3 clock-only diagnostic
            if name == args.clock_object:
                c3, b3 = build_o3_clock(data, 0.5)
                rows.append(
                    {
                        "object": name,
                        "label": label,
                        "oracle": "O3_clock_screen_a050",
                        "mse_pc": mse(data["pc_nearest_color"], data["gt_color"]),
                        "mse_o3": mse(c3, data["gt_color"]),
                        "mean_beta_o3": float(b3.mean()),
                    }
                )

        # Aggregate O1 by alpha (pcExpert only for fair mean)
        agg = []
        for a in args.alpha_grid:
            subset = [r for r in rows if r.get("alpha") == a and "mse_o1" in r and "topk" not in r]
            pc_ex = [r for r in subset if r["label"] == "pcExpert"]
            # full54 proxy: screen objects use mse_screen, pc use mse_o1
            all_mse = []
            for r in subset:
                all_mse.append(r["mse_o1"] if r["label"] == "pcExpert" else r["mse_screen"])
            agg.append(
                {
                    "alpha": a,
                    "mean_mse_o1_pcExpert": float(np.mean([r["mse_o1"] for r in pc_ex])),
                    "mean_mse_pc_pcExpert": float(np.mean([r["mse_pc"] for r in pc_ex])),
                    "mean_mse_full54_proxy": float(np.mean(all_mse)),
                    "mean_beta_o1_pcExpert": float(np.mean([r["mean_beta_o1"] for r in pc_ex])),
                    "mean_frac_screen_better": float(np.mean([r["frac_screen_better"] for r in pc_ex])),
                }
            )
        save_json(out_root / "oracle_diagnose_summary.json", {"aggregate_o1": agg, "rows": rows})
        with (out_root / "oracle_diagnose.csv").open("w", newline="", encoding="utf-8") as f:
            # flatten heterogeneous rows
            keys = sorted({k for r in rows for k in r})
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(json.dumps({"aggregate_o1": agg}, indent=2))
        print(f"[done] diagnose -> {out_root}")
        return 0

    # Build modes
    alpha = args.alpha
    topk = args.topk
    router_root = Path(args.router_root)

    if args.mode == "build-o1":
        tag = f"o1_sparse_gt_a{str(alpha).replace('.', '')}"
    elif args.mode == "build-o2":
        tag = f"o2_topk{str(topk).replace('.', '')}_a{str(alpha).replace('.', '')}"
    else:
        tag = f"o3_clock_screen_a{str(alpha).replace('.', '')}"

    if out_root.name == "oracle":
        out_root = out_root / tag
    out_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "build-o1":

        def write_fn(name: str) -> dict:
            data = transfer_features_to_pc(features_root, pc_root, name, cache_root, args.cls_id)
            colors, beta = build_o1_colors(data, alpha)
            out_obj = out_root / "meshes" / args.cls_id / name / "models" / "model_normalized.obj"
            write_colored_obj(data["vertices"], data["faces"], colors, out_obj)
            return {
                "vertices": int(data["vertices"].shape[0]),
                "mean_beta": float(beta.mean()),
                "frac_beta": float((beta > 0).mean()),
                "mse": mse(colors, data["gt_color"]),
                "mse_pc": mse(data["pc_nearest_color"], data["gt_color"]),
            }

    elif args.mode == "build-o2":

        def write_fn(name: str) -> dict:
            data = transfer_features_to_pc(features_root, pc_root, name, cache_root, args.cls_id)
            colors, beta = build_o2_colors(data, alpha, topk)
            out_obj = out_root / "meshes" / args.cls_id / name / "models" / "model_normalized.obj"
            write_colored_obj(data["vertices"], data["faces"], colors, out_obj)
            return {
                "vertices": int(data["vertices"].shape[0]),
                "mean_beta": float(beta.mean()),
                "frac_beta": float((beta > 0).mean()),
                "mse": mse(colors, data["gt_color"]),
                "mse_pc": mse(data["pc_nearest_color"], data["gt_color"]),
            }

    else:

        def write_fn(name: str) -> dict:
            from pointdreamer.pc_aligned_fusion_data import link_or_copy_tree

            if name != args.clock_object:
                link_or_copy_tree(
                    router_root / "meshes" / args.cls_id / name,
                    out_root / "meshes" / args.cls_id / name,
                )
                src_r = router_root / "rendered_imgs" / args.cls_id / name
                if src_r.exists():
                    link_or_copy_tree(src_r, out_root / "rendered_imgs" / args.cls_id / name)
                return {"action": "symlink_172_pc", "mean_beta": 0.0}
            data = transfer_features_to_pc(features_root, pc_root, name, cache_root, args.cls_id)
            colors, beta = build_o3_clock(data, alpha)
            out_obj = out_root / "meshes" / args.cls_id / name / "models" / "model_normalized.obj"
            write_colored_obj(data["vertices"], data["faces"], colors, out_obj)
            return {
                "vertices": int(data["vertices"].shape[0]),
                "mean_beta": float(beta.mean()),
                "mse": mse(colors, data["gt_color"]),
                "mse_pc": mse(data["pc_nearest_color"], data["gt_color"]),
            }

    logs = assemble_172_style_root(
        out_root,
        base_labels,
        objects,
        pc_root,
        router_root,
        write_fn,
        args.cls_id,
    )
    summary = {
        "mode": args.mode,
        "alpha": alpha,
        "topk": topk,
        "out_root": str(out_root),
        "objects": logs,
        "mean_beta_pcExpert": float(
            np.mean([r.get("mean_beta", 0.0) for r in logs if r.get("base") == "pcExpert"])
        ),
    }
    save_json(out_root / "oracle_build_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("mode", "alpha", "topk", "out_root", "mean_beta_pcExpert")}, indent=2))
    print(f"[done] built {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
