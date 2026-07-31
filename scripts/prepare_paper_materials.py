#!/usr/bin/env python3
"""Assemble paper-ready tables, figure captions, and contribution text."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP176 = ROOT / "output/10_大狠劲视觉补图/176_VertexFusionGateFull54"
EXP169 = ROOT / "output/10_大狠劲视觉补图/169_CorrectedGSOFlipEval/eval_logs"
EXP174 = ROOT / "output/10_大狠劲视觉补图/174_ClockDialDetailHybrid"
EXP177 = ROOT / "output/10_大狠劲视觉补图/177_NoGTLocalHFDetailFull54"
PAPER = ROOT / "docs/paper"

METRIC_KEYS = ["fid", "lpips", "psnr", "ssim"]


def parse_eval_log(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = list(
        re.finditer(
            r"fid\s+lpips\s+psnr\s+ssim\s*\n([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)",
            text,
        )
    )
    if not matches:
        raise ValueError(f"No metric block found in {path}")
    m = matches[-1]
    return {k: float(m.group(i + 1)) for i, k in enumerate(METRIC_KEYS)}

MAIN_ENTRIES: list[tuple[str, Path, str]] = [
    ("PointDreamer full", ROOT / "output/10_大狠劲视觉补图/175_PDFullBaselineFull54Corrected/pointdreamer_full_corrected_gt_eval.log", "175"),
    ("Screen-Splat 288", EXP169 / "screen_splat_288_corrected_gt.log", "161"),
    ("167 atlasBake", EXP169 / "atlasBake_corrected_gt.log", "167"),
    ("170 PC expert", ROOT / "output/10_大狠劲视觉补图/170_CrackFreePCExpertFull54/eval_logs/pcExpert_full_corrected_gt.log", "170"),
    ("168 router", EXP169 / "noGT_router_corrected_gt.log", "168"),
    ("172 no-GT router", ROOT / "output/10_大狠劲视觉补图/172_NoGTPCRouterFull54/noGT_pcDefault_screenFallback_v1_corrected_gt.log", "172"),
    ("174 clockDialBlend a050", EXP174 / "full54_pc_screen_clockDialVertexBlend_a050_corrected_gt.log", "174"),
    ("176 per-vertex v1", EXP176 / "main_corrected_gt_eval.log", "176"),
    ("176 B2 alpha-prior", EXP176 / "full54_vertex_fusion_b2_alpha_prior_pc.corrected_gt_eval.log", "176"),
    ("177 localHF detail v1", EXP177 / "full54_noGT_localHF_detail_v1.corrected_gt_eval.log", "177"),
    ("177 localHF detail b025", EXP177 / "full54_noGT_localHF_detail_b025.corrected_gt_eval.log", "177"),
]

ABLATION_ENTRIES: list[tuple[str, Path]] = [
    ("176 per-vertex v1 (main)", EXP176 / "main_corrected_gt_eval.log"),
    ("drop local_high_freq_score", EXP176 / "full54_ablation_no_highfreq.corrected_gt_eval.log"),
    ("drop no-worse hinge", EXP176 / "full54_ablation_no_noworse.corrected_gt_eval.log"),
    ("object-level routing", EXP176 / "full54_ablation_object_level.corrected_gt_eval.log"),
    ("B2 diff-weighted", EXP176 / "full54_vertex_fusion_b2_diff_weighted.corrected_gt_eval.log"),
    ("B2 alpha-prior 0.03", EXP176 / "full54_vertex_fusion_b2_alpha_prior_pc.corrected_gt_eval.log"),
    ("B2 combined", EXP176 / "full54_vertex_fusion_b2_combined.corrected_gt_eval.log"),
]

WRITEGATE_ENTRIES: list[tuple[str, Path]] = [
    ("Screen-Splat 288", EXP169 / "screen_splat_288_corrected_gt.log"),
    ("write-gate r168", EXP169 / "writegate_r168_corrected_gt.log"),
]

TRAINING_SUMMARIES: list[tuple[str, Path]] = [
    ("176 per-vertex v1", EXP176 / "fold_predictions_main/training_summary.json"),
    ("drop local_high_freq_score", EXP176 / "ablation_no_highfreq/training_summary.json"),
    ("drop no-worse hinge", EXP176 / "ablation_no_noworse/training_summary.json"),
    ("object-level routing", EXP176 / "ablation_object_level_route/training_summary.json"),
    ("B2 diff-weighted", EXP176 / "fold_predictions_b2_diff_weighted/training_summary.json"),
    ("B2 alpha-prior 0.03", EXP176 / "fold_predictions_b2_alpha_prior_pc/training_summary.json"),
    ("B2 combined", EXP176 / "fold_predictions_b2_combined/training_summary.json"),
]

CLOCK_CASE_ROWS = [
    ("172 no-GT router (full54)", 45.035479, 0.08310231, 28.518662, 0.937413),
    ("174 clock dial blend α=0.50 (full54)", 44.866684, 0.08303959, 28.521986, 0.937435),
    ("176 B2 alpha-prior (full54)", 47.605181, 0.08845453, 28.496106, 0.934897),
    ("177 localHF detail v1 (full54)", 51.886528, 0.09085488, 28.189746, 0.930873),
    ("177 localHF detail b025 (full54)", 48.030497, 0.08811211, 28.414466, 0.934497),
    ("pcExpert (clock only, per-object)", None, 0.041613, 32.098464, 0.970315),
    ("blend α=0.50 (clock only, per-object)", None, 0.038226, 32.278030, 0.971507),
]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt_metric(key: str, value: float) -> str:
    return f"{value:.6f}" if key == "fid" else f"{value:.8f}"


def write_md_table(path: Path, title: str, headers: list[str], rows: list[list[str]], note: str = "") -> None:
    lines = [f"# {title}", ""]
    if note:
        lines.extend([note, ""])
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_table(path: Path, caption: str, label: str, headers: list[str], rows: list[list[str]]) -> None:
    col_spec = "l" + "r" * (len(headers) - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_main_table() -> list[dict]:
    rows = []
    for label, log_path, exp_id in MAIN_ENTRIES:
        if not log_path.exists():
            print(f"[skip] missing eval log for {label}: {log_path}")
            continue
        metrics = parse_eval_log(log_path)
        rows.append({"method": label, "exp_id": exp_id, **metrics})
    if not rows:
        raise RuntimeError("No main-table eval logs found")
    return rows


def build_ablation_table() -> list[dict]:
    rows = []
    for label, log_path in ABLATION_ENTRIES:
        metrics = parse_eval_log(log_path)
        rows.append({"variant": label, **metrics})
    return rows


def build_training_diagnostics() -> list[dict]:
    rows = []
    for label, summary_path in TRAINING_SUMMARIES:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        agg = data.get("aggregate") or data["summary"]
        rows.append(
            {
                "variant": label,
                "held_out_vertex_mse": agg["mean_gt_diag_mse_pred"],
                "pc_only_mse": agg["mean_gt_diag_mse_pc_only"],
                "screen_only_mse": agg["mean_gt_diag_mse_screen_only"],
                "best_single_mse": agg["mean_gt_diag_mse_best_single"],
                "num_worse_than_best_single": agg["num_worse_than_best_single"],
            }
        )
    return rows


def generate_tables(out_dir: Path) -> None:
    tables = out_dir / "tables"
    main_rows = build_main_table()
    write_csv(tables / "table1_main_results.csv", ["method", "exp_id"] + METRIC_KEYS, main_rows)

    best = {k: (min if k in ("fid", "lpips") else max)(r[k] for r in main_rows) for k in METRIC_KEYS}
    md_rows = []
    tex_rows = []
    for r in main_rows:
        cells = []
        for k in METRIC_KEYS:
            v = fmt_metric(k, r[k])
            if r[k] == best[k]:
                v = f"**{v}**"
            cells.append(v)
        md_rows.append([r["method"], *cells])
        tex_rows.append([r["method"].replace("_", "\\_"), *[fmt_metric(k, r[k]) for k in METRIC_KEYS]])

    write_md_table(
        tables / "table1_main_results.md",
        "Table 1: Full54 Main Results (Corrected Clean-GT Protocol)",
        ["method", "FID↓", "LPIPS↓", "PSNR↑", "SSIM↑"],
        md_rows,
        "Benchmark: 54 Google Scanned Objects, 20 self-defined views, 512² evaluation. GT: `rendered_imgs_vflip_false`.",
    )
    write_latex_table(
        tables / "table1_main_results.tex",
        "Full54 main results under the corrected clean-GT protocol.",
        "tab:main",
        ["Method", "FID", "LPIPS", "PSNR", "SSIM"],
        tex_rows,
    )

    ablation_rows = build_ablation_table()
    write_csv(tables / "table2_ablations_official.csv", ["variant"] + METRIC_KEYS, ablation_rows)
    ab_md = [[r["variant"], *[fmt_metric(k, r[k]) for k in METRIC_KEYS]] for r in ablation_rows]
    write_md_table(
        tables / "table2_ablations_official.md",
        "Table 2: Per-Vertex Fusion Ablations (Official Metrics)",
        ["variant", "FID↓", "LPIPS↓", "PSNR↑", "SSIM↑"],
        ab_md,
    )

    diag_rows = build_training_diagnostics()
    write_csv(
        tables / "table3_vertex_diagnostics.csv",
        ["variant", "held_out_vertex_mse", "pc_only_mse", "screen_only_mse", "best_single_mse", "num_worse_than_best_single"],
        diag_rows,
    )
    diag_md = [
        [
            r["variant"],
            f"{r['held_out_vertex_mse']:.5f}",
            f"{r['pc_only_mse']:.5f}",
            f"{r['screen_only_mse']:.5f}",
            f"{r['best_single_mse']:.5f}",
            str(r["num_worse_than_best_single"]),
        ]
        for r in diag_rows
    ]
    write_md_table(
        tables / "table3_vertex_diagnostics.md",
        "Table 3: Held-Out Vertex-Level GT Diagnostics (6-Fold CV)",
        ["variant", "pred MSE↓", "PC-only", "Screen-only", "best-single", "#worse/54"],
        diag_md,
        "Vertex MSE is computed on held-out folds only; lower is better.",
    )

    wg_rows = []
    for label, log_path in WRITEGATE_ENTRIES:
        wg_rows.append({"method": label, **parse_eval_log(log_path)})
    write_csv(tables / "table4_writegate_negative.csv", ["method"] + METRIC_KEYS, wg_rows)
    write_md_table(
        tables / "table4_writegate_negative.md",
        "Table 4: Write-Gate Negative Result (Corrected Protocol)",
        ["method", "FID↓", "LPIPS↓", "PSNR↑", "SSIM↑"],
        [[r["method"], *[fmt_metric(k, r[k]) for k in METRIC_KEYS]] for r in wg_rows],
        "Under corrected GT, write-gate is worse than Screen-Splat on all four metrics.",
    )

    clock_csv_rows = []
    for name, fid, lpips, psnr, ssim in CLOCK_CASE_ROWS:
        clock_csv_rows.append(
            {
                "method": name,
                "fid": "" if fid is None else fid,
                "lpips": lpips,
                "psnr": psnr,
                "ssim": ssim,
            }
        )
    write_csv(tables / "table5_clock_case_study.csv", ["method", "fid", "lpips", "psnr", "ssim"], clock_csv_rows)
    write_md_table(
        tables / "table5_clock_case_study.md",
        "Table 5: Clock Dial Case Study",
        ["method", "FID↓", "LPIPS↓", "PSNR↑", "SSIM↑"],
        [
            [r["method"], str(r["fid"]) if r["fid"] != "" else "—", f"{r['lpips']:.6f}", f"{r['psnr']:.6f}", f"{r['ssim']:.6f}"]
            for r in clock_csv_rows
        ],
        "Full54 rows aggregate 54 objects; per-object rows are for Crosley alarm clock only.",
    )

    src_per_object = ROOT / "output/10_大狠劲视觉补图/171_PCTextureResidualSearch/per_object_all_methods_clean_gt.csv"
    if src_per_object.exists():
        shutil.copy2(src_per_object, tables / "supplement_per_object_baselines_171.csv")

    per176 = tables / "supplement_per_object_176_methods.csv"
    if per176.exists():
        _write_per_object_win_counts(per176, tables / "table6_per_object_win_counts.md")


def _write_per_object_win_counts(csv_path: Path, out_md: Path) -> None:
    from collections import defaultdict

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    by_obj: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for row in rows:
        by_obj[row["object_name"]][row["label"]] = {k: float(row[k]) for k in ("lpips", "psnr", "ssim")}
    labels = sorted({row["label"] for row in rows})
    metrics = ["lpips", "psnr", "ssim"]
    better = {"lpips": min, "psnr": max, "ssim": max}
    wins = {label: {m: 0 for m in metrics} for label in labels}
    for methods in by_obj.values():
        for metric in metrics:
            vals = {label: methods[label][metric] for label in labels if label in methods}
            if len(vals) != len(labels):
                continue
            best = better[metric](vals.values())
            for label, value in vals.items():
                if value == best:
                    wins[label][metric] += 1
    md_rows = [[label, str(wins[label]["lpips"]), str(wins[label]["psnr"]), str(wins[label]["ssim"])] for label in labels]
    write_md_table(
        out_md,
        f"Table 6: Per-Object Win Counts ({' / '.join(labels)})",
        ["method", "LPIPS wins", "PSNR wins", "SSIM wins"],
        md_rows,
        f"Computed from `{csv_path.name}` on {len(by_obj)} objects.",
    )


def python_for_gpu_scripts() -> str:
    """Prefer the pointdreamer conda env when base Python lacks nvdiffrast."""
    candidates = [
        Path(sys.executable),
        Path.home() / "anaconda3/envs/pointdreamer/bin/python",
        Path.home() / "miniconda3/envs/pointdreamer/bin/python",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            subprocess.run(
                [str(candidate), "-c", "import nvdiffrast"],
                check=True,
                capture_output=True,
            )
            return str(candidate)
        except (subprocess.CalledProcessError, OSError):
            continue
    return sys.executable


def run_figures(skip_per_object: bool) -> None:
    figures = PAPER / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    alpha_out = EXP176 / "alpha_viz"
    py = python_for_gpu_scripts()
    cmd_alpha = [
        py,
        str(ROOT / "scripts/visualize_vertex_fusion_alpha.py"),
        "--features-root",
        str(EXP176 / "features_full54"),
        "--alpha-root",
        str(EXP176 / "fold_predictions_b2_alpha_prior_pc/predicted_alpha"),
        "--objects",
        "Crosley_Alarm_Clock_Vintage_Metal",
        "Tag_Dishtowel_Basket_Weave_Red_18_x_26",
        "Threshold_Porcelain_Teapot_White",
        "--fused-render-root",
        str(
            EXP176
            / "full54_vertex_fusion_b2_alpha_prior_pc/rendered_imgs/google_scanned_objects"
        ),
        "--out-root",
        str(alpha_out),
    ]
    print("[run]", " ".join(cmd_alpha))
    subprocess.run(cmd_alpha, cwd=ROOT, check=True)

    for name in (
        "Crosley_Alarm_Clock_Vintage_Metal_alpha_comparison.png",
        "Tag_Dishtowel_Basket_Weave_Red_18_x_26_alpha_comparison.png",
        "Threshold_Porcelain_Teapot_White_alpha_comparison.png",
    ):
        src = alpha_out / name
        if src.exists():
            shutil.copy2(src, figures / f"fig_alpha_{name}")

    cmd_grid = [py, str(ROOT / "scripts/make_paper_render_comparison_grid.py"), "--out-dir", str(figures)]
    print("[run]", " ".join(cmd_grid))
    subprocess.run(cmd_grid, cwd=ROOT, check=True)

    if not skip_per_object:
        per_obj_out = PAPER / "tables" / "supplement_per_object_176_methods.csv"
        cmd_per = [
            py,
            str(ROOT / "scripts/official_per_object_metric_table.py"),
            "--gt-root",
            "datasets/google_scanned_objects/rendered_imgs_vflip_false",
            "--pred-root",
            str(EXP176 / "full54_vertex_fusion_b2_alpha_prior_pc/rendered_imgs"),
            "--label",
            "176_B2_alpha_prior",
            "--pred-root",
            str(EXP176 / "full54_vertex_fusion_gate_main/rendered_imgs"),
            "--label",
            "176_v1_main",
            "--pred-root",
            str(ROOT / "output/10_大狠劲视觉补图/172_NoGTPCRouterFull54/full54_noGT_pcDefault_screenFallback_v1/rendered_imgs"),
            "--label",
            "172_router",
            "--out",
            str(per_obj_out),
        ]
        print("[run]", " ".join(cmd_per))
        subprocess.run(cmd_per, cwd=ROOT, check=True)


def write_prose(out_dir: Path) -> None:
    contributions_zh = out_dir / "contributions_zh.md"
    contributions_zh.write_text(
        """# 论文贡献点（中文）

## 主创新：Screen-Splat Surface Fusion

我们指出 **atlas-space unprojection** 是 colored-point-cloud-to-textured-mesh 流程中的主要瓶颈：多视角补图本身质量尚可，但旧 atlas bake 路径会在高频纹理、薄结构与 UV 岛边界处引入 moire、错位与采样不一致。Screen-Splat 改为 **raster-visible screen-pixel-to-UV splatting**，把真实可见 screen pixel 写回 atlas，并在修正后的干净 GT 协议下相对完整 PointDreamer 与 atlasBake 取得显著领先（Table 1）。

## 次创新：Learned Per-Vertex Confidence Blending

在 Screen-Splat 补全色与 PC-nearest 直接点云色之间，我们引入 **逐顶点连续插值**：

```text
C*(v) = α(v)·C_screen(v) + (1-α(v))·C_pc(v)
α(v) = MLP(5 个无 GT 局部特征)
```

特征仅依赖输入侧统计（几何距离、两专家色差、点云颜色一致性、局部密度、Screen-Splat 高频梯度）。训练用 GSO 原生纹理烘焙的顶点 GT 色 + no-worse hinge；**6-fold 按物体交叉验证**，推理零 GT 泄漏。

**核心证据：**
- 官方 full54：B2 alpha-prior 变体 FID **47.61**，全面优于 atlas 系（70.04）与 object-level 路由消融（61.66）（Table 1–2）。
- 顶点级 held-out MSE：0.0427 vs object-level 0.0493（Table 3），证明 **逐顶点粒度必要**。
- α(v) 空间可视化：表盘/毛巾/白瓷上呈现“该信生成 vs 该信点云”的可解释分布（Figure α）。

**诚实边界：** 修正协议下可部署最强仍是 **172 no-GT 整物体路由**（FID 45.04）；逐顶点 B2 尚未全面超越 PC expert 或 172，但提供了 principled soft-fusion 机制与完整消融链。174 号 clock 手调原型说明局部细节融合仍有上升空间。

## 辅助模块与负结果

- **Surface-ControlNet**：surface-conditioned 视图增强，为 Screen-Splat 提供更好的源图；不作为主贡献单独包装。
- **Write-gate（已废弃）**：在修正 GT 下四项指标均差于 Screen-Splat（Table 4），作为评估协议严谨性的 negative result 一笔带过。

## 推荐摘要句

> 我们提出 Screen-Splat Surface Fusion 解决 atlas unprojection 瓶颈，并进一步用学习的逐顶点置信度在生成纹理与点云直接颜色证据之间做局部连续融合；全部结论建立在修正后的干净 GT 协议与 54 物体 full benchmark 上。
""",
        encoding="utf-8",
    )

    contributions_en = out_dir / "contributions_en.md"
    contributions_en.write_text(
        """# Paper Contributions (English)

## Primary: Screen-Splat Surface Fusion

We identify atlas-space unprojection as a major bottleneck in colored-point-cloud-to-textured-mesh reconstruction. Screen-Splat Surface Fusion replaces error-prone atlas-to-view sampling with **raster-visible screen-pixel-to-UV splatting**, preserving high-frequency view details during atlas construction. Under the corrected clean-GT protocol on 54 Google Scanned Objects, it substantially outperforms the full PointDreamer pipeline and classical atlas baking (Table 1).

## Secondary: Learned Per-Vertex Confidence Blending

Between the Screen-Splat-completed surface color and direct point-cloud color evidence, we introduce a **per-vertex continuous blend**:

```text
C*(v) = α(v)·C_screen(v) + (1-α(v))·C_pc(v),   α(v) ∈ [0,1]
```

α(v) is predicted by a lightweight MLP from five **input-side local statistics** (geometry distance, expert disagreement, point-color consistency, local density, high-frequency score in the completed texture). Training uses cross-validated GT vertex colors with a no-worse hinge; inference uses **no GT**.

**Key evidence:**
- Official Full54 metrics: best learned variant (B2 α-prior) achieves FID **47.61**, beating atlas-family baselines and the object-level routing ablation (Table 1–2).
- Held-out vertex MSE: 0.0427 vs 0.0493 for object-level collapse (Table 3), proving **per-vertex granularity is necessary**.
- Spatial α(v) maps on clock / towel / porcelain illustrate interpretable trust regions (Figure α).

**Honest limit:** the deployable best on corrected Full54 remains the **172 no-GT object router** (FID 45.04). Per-vertex B2 does not yet beat PC expert or 172 on all four metrics, but provides a principled soft-fusion module with full ablations. The 174 clock hand-tuned prototype shows remaining headroom for localized detail fusion.

## Supporting Modules & Negative Results

- **Surface-ControlNet**: surface-conditioned view enhancement feeding Screen-Splat; not claimed as a standalone contribution.
- **Write-gate (deprecated)**: under corrected GT, worse than Screen-Splat on all four metrics (Table 4); report briefly as a negative result demonstrating evaluation rigor.

## Suggested abstract sentence

> We propose Screen-Splat Surface Fusion to address atlas unprojection artifacts, and further introduce learned per-vertex confidence blending between diffusion-completed texture and direct point-cloud color evidence, with all claims validated under a corrected clean-GT protocol on a 54-object benchmark.
""",
        encoding="utf-8",
    )

    setup = out_dir / "experimental_setup.md"
    setup.write_text(
        """# Experimental Setup (Paper Text)

## Dataset & Benchmark

- **54 objects** from Google Scanned Objects (GSO), same subset used throughout experiments 161–176.
- **20 self-defined camera views**, 1024² rendering, **512²** for LPIPS / PSNR / SSIM.
- **GT protocol (corrected):** `datasets/google_scanned_objects/rendered_imgs_vflip_false` — fixes a vertical-flip inconsistency discovered in experiment 169. All numbers in Table 1–5 use this protocol unless noted.

## Metrics

| Metric | Direction | Notes |
| --- | --- | --- |
| FID | lower | Inception-based, full 54-object set |
| LPIPS (VGG) | lower | Per-view average |
| PSNR / SSIM | higher | Computed on rendered albedo vs GT |

## Baselines (Table 1)

| Method | Description |
| --- | --- |
| PointDreamer full | Original end-to-end pipeline (175) |
| Screen-Splat 288 | SCN45 views + screen splat, mipmap 288 |
| atlasBake | Classical wedge atlas bake (167) |
| PC expert | Crack-free PC-nearest vertex color (170) |
| 168 / 172 router | No-GT object-level PC vs Screen selection |
| 176 variants | Learned per-vertex α(v) fusion |

## Training Protocol (176)

1. Export 5 local features + GT vertex colors per subdivided wedge mesh (~4.6M vertices).
2. Train MLP with **6-fold object-level CV**; each object's α is predicted by a model that never saw that object.
3. Build textured meshes via `make_vertex_fusion_gate_root.py`, render, evaluate with `run_evaluation.py`.

## Figures

| File | Content |
| --- | --- |
| `figures/fig_render_comparison_overview.png` | GT / PointDreamer full / Screen-Splat / PC / 172 / 176 B2 on 5 objects × 3 views |
| `figures/fig_alpha_*_alpha_comparison.png` | GT / PointDreamer full / Screen-Splat / PC / fusion / α heatmap for clock, towel, teapot |
| `figures/fig_render_comparison_<object>.png` | Per-object zoom grids |
""",
        encoding="utf-8",
    )

    captions = out_dir / "figure_captions.md"
    captions.write_text(
        """# Figure Captions

## Figure 1 (pipeline — to be drawn)

**Screen-Splat Surface Fusion + Per-Vertex Confidence Blending.** Multi-view surface-conditioned inpainting produces screen-space colors; Screen-Splat splats visible pixels to the UV atlas. At each subdivided mesh vertex, a learned gate α(v) interpolates between the Screen-Splat color and the PC-nearest input color using five input-side local features only.

## Figure 2 (`fig_render_comparison_overview.png`)

Qualitative comparison under the corrected GT protocol. Columns: GT, PointDreamer full, Screen-Splat 288, PC expert, 172 no-GT router, 176 B2 α-prior fusion, and absolute-difference heatmap (×4) for the fusion column. Representative objects include the Crosley clock (high-frequency dial), Tag dishtowel (woven pattern), and Threshold teapot (low-texture porcelain).

## Figure 3 (`fig_alpha_*_alpha_comparison.png`)

Learned per-vertex confidence α(v) visualized as a viridis heatmap on the mesh surface (yellow = trust Screen-Splat, purple = trust PC). Six columns: GT, PointDreamer full, Screen-Splat, PC expert, 176 B2 fusion, α heatmap. Mean α reported in the title; clock shows localized high-α on the dial, teapot shows low-α (PC-dominated) on smooth porcelain.

## Table cross-reference

- Table 1: main benchmark
- Table 2: fusion ablations (official metrics)
- Table 3: held-out vertex MSE (training diagnostics)
- Table 4: write-gate negative result
- Table 5: clock dial case study (174 prototype motivation)
""",
        encoding="utf-8",
    )

    readme = out_dir / "README.md"
    readme.write_text(
        """# Paper Materials Package

Generated by `scripts/prepare_paper_materials.py`. All metrics use the **corrected clean-GT protocol** (`rendered_imgs_vflip_false`).

## Quick Links

| Item | Path |
| --- | --- |
| 中文贡献点 | [contributions_zh.md](contributions_zh.md) |
| English contributions | [contributions_en.md](contributions_en.md) |
| Experimental setup | [experimental_setup.md](experimental_setup.md) |
| Figure captions | [figure_captions.md](figure_captions.md) |
| Main table | [tables/table1_main_results.md](tables/table1_main_results.md) |
| Ablations | [tables/table2_ablations_official.md](tables/table2_ablations_official.md) |
| Vertex diagnostics | [tables/table3_vertex_diagnostics.md](tables/table3_vertex_diagnostics.md) |
| Write-gate negative | [tables/table4_writegate_negative.md](tables/table4_writegate_negative.md) |
| Clock case study | [tables/table5_clock_case_study.md](tables/table5_clock_case_study.md) |
| Render comparisons | [figures/](figures/) |
| Alpha heatmaps | [figures/fig_alpha_*](figures/) |

## Key Numbers (copy-paste)

**Deployable best (172 router):** FID 45.04 / LPIPS 0.0831 / PSNR 28.52 / SSIM 0.9374

**Best learned fusion (176 B2 α-prior):** FID 47.61 / LPIPS 0.0885 / PSNR 28.50 / SSIM 0.9349

**Object-level routing ablation (proves per-vertex need):** FID 61.66

## Regenerate

```bash
# Tables + prose only
python scripts/prepare_paper_materials.py --skip-figures

# Full package including alpha viz and render grids (~GPU, several minutes)
python scripts/prepare_paper_materials.py

# Skip slow per-object LPIPS pass
python scripts/prepare_paper_materials.py --skip-per-object
```
""",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(PAPER))
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--skip-per-object", action="store_true", help="Skip GPU per-object LPIPS table.")
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.figures_only:
        print("[1/3] Generating tables...")
        generate_tables(out_dir)
        print("[2/3] Writing prose...")
        write_prose(out_dir)

    if not args.skip_figures:
        print("[3/3] Generating figures...")
        run_figures(skip_per_object=args.skip_per_object)

    print(f"[done] Paper materials at {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
