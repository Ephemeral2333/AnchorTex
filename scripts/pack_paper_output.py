#!/usr/bin/env python3
"""Collect paper figures and experimental data into output/paper/.

Copies (does not move) everything the paper needs: figures, tables, eval logs,
per-object CSVs, diagnostics, and a small qualitative render set. Regenerable.

  python scripts/pack_paper_output.py
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "paper"
EXP = ROOT / "output/10_大狠劲视觉补图"
GT = ROOT / "datasets/google_scanned_objects/rendered_imgs_vflip_false"

PAPER_OBJECTS = [
    "Crosley_Alarm_Clock_Vintage_Metal",
    "Tag_Dishtowel_18_x_26",
    "Tag_Dishtowel_Dobby_Stripe_Blue_18_x_26",
    "Threshold_Porcelain_Teapot_White",
    "Sootheze_Toasty_Orca",
    "Threshold_Bead_Cereal_Bowl_White",
    "Threshold_Porcelain_Spoon_Rest_White",
    "Top_Paw_Dog_Bowl_Blue_Paw_Bone_Ceramic_25_fl_oz_total",
]
VIEWS = [1, 5, 10]

RENDER_SETS: list[tuple[str, Path]] = [
    ("gt", GT),
    ("185_uv_surface_gather", EXP / "185_SurfaceGatherFull54/official_eval/rendered_imgs"),
    ("195_uv_conflict_anchor", EXP / "195_PAGather/conflict_anchor/official_eval/rendered_imgs"),
    ("195_vertex_atlas_only", EXP / "195_PAGather/conflict_anchor/vertex_protocol_flipv/rendered_imgs"),
    ("189_vertex_router_refine", EXP / "189_GatherRouterRefine12Full54/full54_auto_local_refine_v1/rendered_imgs"),
    ("182_vertex_sync_refine", EXP / "182_SyncRouterLocalRefineFull54/full54_auto_local_refine_v1/rendered_imgs"),
    ("198_uv_tt_refine_negative", EXP / "198_PATestTimeRefine/official_eval/rendered_imgs"),
    ("192_uv_nearest_fill", EXP / "192_GatherNearestFull54/official_eval/rendered_imgs"),
    ("167_vertex_atlasbake", EXP / "167_VertexColorFusionFull54/full54_atlasBake_wedge_sub2_a000/rendered_imgs"),
    ("161_uv_screen_splat", EXP / "161_ScreenSplatFull54MipmapOfficial/official_eval_full54_screen_splat_288_bicubic/rendered_imgs"),
    ("181_vertex_sync_router", EXP / "181_SyncDDNMRouterFull54/full54_pcDefault_syncScreenFallback_v1/rendered_imgs"),
    ("191_gather_30k_nodiffusion", EXP / "191_InputDensityStudy/multi/render_pc30000/rendered_imgs"),
    ("191_gather_500k_nodiffusion", EXP / "191_InputDensityStudy/multi/render_pc500000/rendered_imgs"),
]

EVAL_LOGS: list[tuple[str, Path]] = [
    ("175_pointdreamer_full.log", EXP / "175_PDFullBaselineFull54Corrected/pointdreamer_full_corrected_gt_eval.log"),
    ("161_screen_splat_288.log", EXP / "169_CorrectedGSOFlipEval/eval_logs/screen_splat_288_corrected_gt.log"),
    ("167_atlasbake.log", EXP / "169_CorrectedGSOFlipEval/eval_logs/atlasBake_corrected_gt.log"),
    ("170_pc_expert.log", EXP / "170_CrackFreePCExpertFull54/eval_logs/pcExpert_full_corrected_gt.log"),
    ("172_nogt_router.log", EXP / "172_NoGTPCRouterFull54/noGT_pcDefault_screenFallback_v1_corrected_gt.log"),
    ("174_clock_dial_blend.log", EXP / "174_ClockDialDetailHybrid/full54_pc_screen_clockDialVertexBlend_a050_corrected_gt.log"),
    ("176_b2_alpha_prior.log", EXP / "176_VertexFusionGateFull54/full54_vertex_fusion_b2_alpha_prior_pc.corrected_gt_eval.log"),
    ("179_auto_local_refine.log", EXP / "179_AutoLocalRefineFull54/full54_auto_local_refine_v1.corrected_gt_eval.log"),
    ("182_sync_router_refine.log", EXP / "182_SyncRouterLocalRefineFull54/full54_auto_local_refine_v1.corrected_gt_eval.log"),
    ("188_gather_router_refine8.log", EXP / "188_GatherRouterLocalRefineFull54/full54_auto_local_refine_v1.corrected_gt_eval.log"),
    ("189_gather_router_refine12.log", EXP / "189_GatherRouterRefine12Full54/full54_auto_local_refine_v1.corrected_gt_eval.log"),
    ("194_195_196_official_eval.log", EXP / "194_195_196_official_eval.log"),
    ("195_vertex_protocol_flipv.log", EXP / "195_PAGather/conflict_anchor/vertex_protocol_flipv.eval.log"),
    ("198_pa_tt_refine.log", EXP / "198_PATestTimeRefine/official_eval.log"),
    ("192_193_pipeline.log", EXP / "192_193_pipeline.log"),
]

# Canonical official eval dumps (`*_eval_result.txt`; some filenames contain a newline).
EVAL_RESULT_DIRS: list[tuple[str, Path]] = [
    ("185_uv_surface_gather", EXP / "185_SurfaceGatherFull54/official_eval"),
    ("190_uv_sd_refined_views", EXP / "190_GatherRefinedViewsFull54/official_eval"),
    ("192_uv_nearest_fill", EXP / "192_GatherNearestFull54/official_eval"),
    ("194a_uv_signal_wiring", EXP / "194_SignalWiring/official_eval"),
    ("195_uv_conflict_anchor", EXP / "195_PAGather/conflict_anchor/official_eval"),
    ("195_uv_density_blend", EXP / "195_PAGather/density/official_eval"),
    ("195_uv_fixed_alpha", EXP / "195_PAGather/fixed/official_eval"),
    ("195_uv_footprint", EXP / "195_PAGather/footprint/official_eval"),
    ("196_uv_footprint_replace_cos", EXP / "196_FootprintGather/official_eval"),
    ("198_uv_tt_refine", EXP / "198_PATestTimeRefine/official_eval"),
]

PER_OBJECT_CSVS: list[tuple[str, Path]] = [
    ("per_object_195_vs_185.csv", EXP / "195_PAGather/per_object_195_vs_185.csv"),
    ("per_object_189_vs_182.csv", EXP / "189_GatherRouterRefine12Full54/per_object_189_vs_182.csv"),
    ("per_object_180_vs_screen161.csv", EXP / "180_SyncDDNMFull54/per_object_vs_screen161.csv"),
    ("supplement_per_object_baselines_171.csv", ROOT / "docs/paper/tables/supplement_per_object_baselines_171.csv"),
    ("supplement_per_object_176_methods.csv", ROOT / "docs/paper/tables/supplement_per_object_176_methods.csv"),
]

SUMMARIES: list[tuple[str, Path]] = [
    ("191_InputDensityStudy.md", EXP / "191_InputDensityStudy/EXPERIMENT_SUMMARY.md"),
    ("198_PATestTimeRefine.md", EXP / "198_PATestTimeRefine/EXPERIMENT_SUMMARY.md"),
    ("200_DensityAxis.md", EXP / "200_DensityAxis/DENSITY_AXIS_SUMMARY.md"),
    ("194_SignalWiring.md", EXP / "194_SignalWiring/EXPERIMENT_SUMMARY.md"),
]

DOCS = [
    ROOT / "docs/paper/README.md",
    ROOT / "docs/paper/figure_captions.md",
    ROOT / "docs/paper/experimental_setup.md",
    ROOT / "docs/paper/contributions_zh.md",
    ROOT / "docs/paper/contributions_en.md",
    ROOT / "docs/paper/method_pipeline.md",
    ROOT / "docs/paper/external_baselines_survey.md",
]

# Public filenames only. Experiment IDs stay in scripts, lab paths, and legacy/.
OFFICIAL_FIGURES = [
    "fig1_method.png",
    "fig2_qualitative.png",
    "fig3_ablation.png",
    "fig4_density.png",
]
ID_RE = re.compile(r"\b(?:16[0-9]|17[0-9]|18[0-9]|19[0-9]|200)\b")


def copy_file(src: Path, dst: Path, copied: list[dict], missing: list[str]) -> None:
    if not src.exists() or not src.is_file():
        missing.append(str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src))
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied.append({"src": str(src), "dst": str(dst.relative_to(OUT))})


def copy_tree_files(src: Path, dst: Path, copied: list[dict], missing: list[str], glob: str = "*") -> None:
    if not src.exists():
        missing.append(str(src))
        return
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob(glob)):
        if path.is_file():
            copy_file(path, dst / path.name, copied, missing)


def albedo_path(root: Path, object_name: str, view_id: int) -> Path | None:
    obj = root / "google_scanned_objects" / object_name
    for name in (f"albedo_{view_id:03d}.png", f"color_{view_id:03d}.png"):
        p = obj / name
        if p.exists():
            return p
    return None


def copy_qualitative(copied: list[dict], missing: list[str]) -> None:
    qroot = OUT / "qualitative"
    for label, root in RENDER_SETS:
        if not root.exists():
            missing.append(f"render_set:{label}:{root}")
            continue
        for obj in PAPER_OBJECTS:
            obj_dir = root / "google_scanned_objects" / obj
            if not obj_dir.exists():
                continue
            for view in VIEWS:
                src = albedo_path(root, obj, view)
                if src is None:
                    missing.append(f"qualitative:{label}/{obj}/view_{view:03d}")
                    continue
                dst = qroot / label / obj / src.name
                copy_file(src, dst, copied, missing)


def latest_eval_result(eval_root: Path) -> Path | None:
    if not eval_root.is_dir():
        return None
    candidates = [p for p in eval_root.iterdir() if p.is_file() and p.name.endswith("_eval_result.txt")]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def copy_eval_result_txts(copied: list[dict], missing: list[str]) -> None:
    dest = OUT / "metrics" / "eval_logs" / "official_eval_results"
    for name, eval_root in EVAL_RESULT_DIRS:
        src = latest_eval_result(eval_root)
        if src is None:
            missing.append(f"eval_result:{name}:{eval_root}")
            continue
        copy_file(src, dest / f"{name}.txt", copied, missing)

    ablation = EXP / "193_GatherTermAblation"
    if not ablation.exists():
        missing.append(str(ablation))
        return
    dest193 = OUT / "metrics" / "eval_logs" / "193_gather_term_ablation"
    dest193.mkdir(parents=True, exist_ok=True)
    found = 0
    for variant in ("cos_off", "conflict_off", "sharpen_off", "nbf_off"):
        src = latest_eval_result(ablation / variant / "official_eval")
        if src is None:
            missing.append(f"193:{variant}")
            continue
        copy_file(src, dest193 / f"{variant}.txt", copied, missing)
        found += 1
    if found == 0:
        missing.append("193_GatherTermAblation/*_eval_result.txt")


def copy_figures(copied: list[dict], missing: list[str]) -> None:
    src_dir = ROOT / "docs/paper/figures"
    if not src_dir.exists():
        missing.append(str(src_dir))
        return
    for name in OFFICIAL_FIGURES:
        if ID_RE.search(name):
            raise SystemExit(f"official figure filename contains experiment id: {name}")
        src = src_dir / name
        if not src.exists():
            missing.append(f"official_figure:{name}")
            continue
        copy_file(src, OUT / "figures" / name, copied, missing)
    for path in sorted(src_dir.iterdir()):
        if not path.is_file() or path.name in OFFICIAL_FIGURES:
            continue
        copy_file(path, OUT / "legacy" / path.name, copied, missing)


def write_readme(copied: int, missing: list[str]) -> None:
    text = f"""# Paper figures and experimental data

Packed {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from the PointDreamer repo.
This folder is a **copy**. Original experiments stay under `output/10_大狠劲视觉补图/`.
Regenerate figures: `python scripts/make_paper_official_figures.py --thumb 280`
Regenerate this pack: `python scripts/pack_paper_output.py`

## Layout

| path | contents |
| --- | --- |
| `figures/` | Main-text figures only: `fig1_method.png`, `fig2_qualitative.png`, `fig3_ablation.png`, `fig4_density.png` (no experiment IDs in filenames) |
| `legacy/` | Previous unified / render / density / gap / numbered comparison grids (not for the main text) |
| `diagnostics/` | Dial / glyph close-ups cited in the paper |
| `tables/` | Table 1–10 markdown/csv/tex |
| `metrics/eval_logs/` | Official FID/LPIPS/PSNR/SSIM logs (lab IDs in filenames OK) |
| `metrics/per_object/` | Per-object CSVs for paired significance |
| `metrics/summaries/` | Experiment write-ups |
| `qualitative/` | Paper-object albedos, views 001/005/010, for GT and key methods |
| `paper_text/` | Captions, setup, contributions (for writing, not numbers) |
| `MANIFEST.json` | src → dst map |
| `missing.txt` | Anything the packer expected but did not find |

## Main-text figure labels (copy-paste)

- Fig 1 Method: Point-Anchored Surface Texturing (Ours = PA-Gather conflict referee)
- Fig 2 Qualitative (UV): GT | PointDreamer | Screen-Splat | Surface-Gather | Ours
- Fig 3 Ablation (UV): Surface-Gather | Ours | PC blend (density) | PC blend (fixed)
- Fig 4 Density (analysis): GT | Gather 30k (no diffusion) | Gather 500k (no diffusion) | Ours

## Headline numbers (do not mix UV and vertex protocols)

- **Ours / PA-Gather UV conflict referee (paper headline):** FID 40.19 / LPIPS 0.0923 / PSNR 27.56 / SSIM 0.9277
- **Surface-Gather UV:** FID 40.82 / LPIPS 0.0939 / PSNR 27.42 / SSIM 0.9257
- **Screen-Splat UV:** FID 65.23
- **Ours vertex atlas-only:** FID 41.80 / LPIPS 0.0905 / PSNR 28.07 / SSIM 0.9348
- **Gather-router + refine vertex (pixel-metric SOTA):** FID 42.27 / LPIPS 0.0817 / PSNR 28.61 / SSIM 0.9390
- **Test-time atlas refine UV (negative):** FID 103.67 — do not cite as a method

Protocol: 54 GSO objects, 20 views, 512², GT `datasets/google_scanned_objects/rendered_imgs_vflip_false`.

Copied {copied} files. Missing entries: {len(missing)}.
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    copied: list[dict] = []
    missing: list[str] = []

    copy_figures(copied, missing)
    copy_tree_files(ROOT / "docs/paper/tables", OUT / "tables", copied, missing)
    copy_tree_files(ROOT / "docs/diagnostics", OUT / "diagnostics", copied, missing, glob="*.png")

    for src in DOCS:
        copy_file(src, OUT / "paper_text" / src.name, copied, missing)

    for name, src in EVAL_LOGS:
        copy_file(src, OUT / "metrics" / "eval_logs" / name, copied, missing)
    copy_eval_result_txts(copied, missing)

    for name, src in PER_OBJECT_CSVS:
        copy_file(src, OUT / "metrics" / "per_object" / name, copied, missing)
    for name, src in SUMMARIES:
        copy_file(src, OUT / "metrics" / "summaries" / name, copied, missing)

    copy_qualitative(copied, missing)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "out": str(OUT),
        "copied": copied,
        "n_copied": len(copied),
        "n_missing": len(missing),
        "missing": missing,
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "missing.txt").write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
    with (OUT / "copied.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dst", "src"])
        w.writeheader()
        for row in copied:
            w.writerow({"dst": row["dst"], "src": row["src"]})

    write_readme(len(copied), missing)
    print(f"[done] {OUT}  copied={len(copied)} missing={len(missing)}")
    if missing:
        print("missing (first 20):")
        for line in missing[:20]:
            print(" ", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
