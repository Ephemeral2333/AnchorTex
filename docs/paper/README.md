# Paper Materials Package

Updated 2026-07-29. All metrics use the **corrected clean-GT protocol** (`rendered_imgs_vflip_false`).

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
| Per-object win counts | [tables/table6_per_object_win_counts.md](tables/table6_per_object_win_counts.md) |
| Failure / success analysis | [tables/table7_failure_success_analysis.md](tables/table7_failure_success_analysis.md) |
| 189 vs 182 paired significance | [tables/table8_189_vs_182_significance.md](tables/table8_189_vs_182_significance.md) |
| **Surface-Gather per-term ablation** | [tables/table9_gather_term_ablation.md](tables/table9_gather_term_ablation.md) |
| Method pipeline (mermaid) | [method_pipeline.md](method_pipeline.md) |
| Figures | [figures/](figures/) |
| **主图（创新1+2合一）** | [figures/fig_unified_innovations.png](figures/fig_unified_innovations.png) |
| **输入密度标定图（分析）** | [figures/fig_input_density_scaling.png](figures/fig_input_density_scaling.png) |

## Key Numbers (copy-paste)

**Best full54 / internal SOTA (189 Gather-router + local refine, top-12):** FID **42.27** / LPIPS 0.0817 / PSNR 28.61 / SSIM 0.9390

**Refine-budget ablation (188, same stack capped at top-8):** FID 42.66 / LPIPS 0.0818 / PSNR 28.58 / SSIM 0.9388

**Best UV-protocol fusion (185 Surface-Gather):** FID **40.82** / LPIPS 0.0939 / PSNR 27.42 / SSIM 0.9257

**Completion ablation (192 Gather + nearest fill, no generative model):** FID 52.72 / LPIPS 0.0983 / PSNR 27.13 / SSIM 0.9191 — removing Sync-DDNM costs 11.90 FID with geometry fixed

**Previous SOTA (182 Sync-router + local refine):** FID 42.86 / LPIPS 0.0822 / PSNR 28.54 / SSIM 0.9380

**174 clockDialBlend a050 (hand dial, superseded):** FID 44.87 / LPIPS 0.0830 / PSNR 28.52 / SSIM 0.9374

**Clean no-GT deployable router (172):** FID 45.04 / LPIPS 0.0831 / PSNR 28.52 / SSIM 0.9374

**Best learned soft fusion (176 B2 α-prior):** FID 47.61 / LPIPS 0.0885 / PSNR 28.50 / SSIM 0.9349

**178 Screen288 GT-oracle islands (negative vs 172):** O1 FID 53.01; O2 FID 49.20

**177 automatic local-HF Screen inject (negative):** v1 FID 51.89; b025 FID 48.03

**Object-level routing ablation (proves per-vertex need):** FID 61.66

## Claim discipline

1. **Primary:** **Surface-aware** pull/gather surface fusion (evolved from Screen-Splat; pull/gather replaces push/scatter). Per-term ablation (193) shows the normal-cosine view weight carries the claim (+12.73 FID when removed) while conflict suppression / sharpen / NBF are worth 1.7–1.9 FID each — so do not describe the contribution as pull sampling alone. NBF is **not** obsoleted: removing it still costs 1.85 FID.
2. **Secondary / deployable SOTA:** 189 Gather-router + keep-hires auto local refine, top-12 (no object-name hardcode). Its margin over 182 is consistent but not statistically significant (12 differing objects, 9/3 LPIPS wins, sign-test p = 0.15) — do not lean on it as the headline claim.
3. **176** = learned soft-fusion mechanism + ablations (not deployable SOTA).
4. **177 / 178 / 187 / 190** = negative results (Screen288 islands / Swin2SR / SD-refined UV atlas glyph corruption).
5. **174** = hand-localized diagnostic; useful as case study.
6. **191** = input-density calibration, analysis only. Answers "why is the dial still soft": the 30k benchmark input carries no dial glyph (0.24 points per covered pixel), and the same fusion with **no generative model** reaches LPIPS 0.0340 at 500k vs 0.0543 for 185. Never quote its numbers as benchmark results, and do not read it as "diffusion is unnecessary" — 192 refutes that on full54.
7. **192** = completion ablation. Removing the generative completion costs 11.90 FID under the UV protocol, so both the completion and the fusion carry weight.

## Regenerate

```bash
python scripts/prepare_paper_materials.py --skip-figures
python scripts/summarize_failure_success_analysis.py
python scripts/make_paper_unified_innovation_figure.py --thumb 320
python scripts/make_paper_gap_figures.py --thumb 300
python scripts/make_paper_render_comparison_grid.py --thumb 300
python scripts/make_paper_input_density_figure.py --thumb 380

# 189 vs 182 paired significance (per-object metrics then the summary)
python scripts/official_per_object_metric_table.py \
  --gt-root datasets/google_scanned_objects/rendered_imgs_vflip_false \
  --pred-root "output/10_大狠劲视觉补图/182_SyncRouterLocalRefineFull54/full54_auto_local_refine_v1/rendered_imgs" --label 182_sync_router_refine \
  --pred-root "output/10_大狠劲视觉补图/189_GatherRouterRefine12Full54/full54_auto_local_refine_v1/rendered_imgs" --label 189_gather_router_refine12 \
  --out "output/10_大狠劲视觉补图/189_GatherRouterRefine12Full54/per_object_189_vs_182.csv"
python scripts/summarize_paired_significance.py \
  --csv "output/10_大狠劲视觉补图/189_GatherRouterRefine12Full54/per_object_189_vs_182.csv" \
  --method 189_gather_router_refine12 --baseline 182_sync_router_refine \
  --out docs/paper/tables/table8_189_vs_182_significance.md

# 192 completion ablation + 193 Surface-Gather per-term ablations (sequential, GPU-bound, ~70 min)
bash scripts/run_192_193_pipeline.sh
python scripts/summarize_gather_term_ablation.py
```
