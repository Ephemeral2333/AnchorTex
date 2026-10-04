# Paper Materials Package

> 2026-09-06 数据审计更新：历史 185/193/195 full54 结果包含 TABLEWARE_SET、TWISTED_PUZZLE 两例对象缓存错配。入口已修复，旧产物和本页数字尚未重建重评；引用时必须披露这一限制。见[身份错配审计](../experiments/surface_detail_legacy_geometry_mismatch.md)。

Updated 2026-08-18. All metrics use the **corrected clean-GT protocol** (`rendered_imgs_vflip_false`).

Main-text figures (no experiment IDs on canvas or filename): `fig1_method.png`, `fig2_qualitative.png`, `fig3_ablation.png`, `fig4_density.png`. Ours = PA-Gather conflict referee, UV protocol.

**Self-contained copy of every paper figure and number:** [`output/paper/`](../../output/paper/README.md)

Regenerate with `python scripts/pack_paper_output.py`.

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
| **195 vs 185 paired significance (UV)** | [tables/table10_195_vs_185_significance.md](tables/table10_195_vs_185_significance.md) |
| **Surface-Gather per-term ablation** | [tables/table9_gather_term_ablation.md](tables/table9_gather_term_ablation.md) |
| Method pipeline (mermaid) | [method_pipeline.md](method_pipeline.md) |
| Figures (main text) | [figures/](figures/) |
| **Fig 1 Method** | [figures/fig1_method.png](figures/fig1_method.png) |
| **Fig 2 Qualitative (UV)** | [figures/fig2_qualitative.png](figures/fig2_qualitative.png) |
| **Fig 3 Ablation** | [figures/fig3_ablation.png](figures/fig3_ablation.png) |
| **Fig 4 Input density (analysis)** | [figures/fig4_density.png](figures/fig4_density.png) |
| Packed copy | [`output/paper/figures/`](../../output/paper/README.md) (legacy grids in `output/paper/legacy/`) |

## Key Numbers (copy-paste)

**Best full54 / internal SOTA on pixel metrics (189 Gather-router + local refine, top-12):** FID 42.27 / LPIPS **0.0817** / PSNR **28.61** / SSIM **0.9390**

**195 PA-Gather conflict_anchor, vertex protocol (atlas-only bake):** FID **41.80** / LPIPS 0.0905 / PSNR 28.07 / SSIM 0.9348 — FID beats 189; LPIPS/PSNR/SSIM do not. Not an absorb.

**Refine-budget ablation (188, same stack capped at top-8):** FID 42.66 / LPIPS 0.0818 / PSNR 28.58 / SSIM 0.9388

**Best UV-protocol fusion (195 PA-Gather conflict_anchor):** FID **40.19** / LPIPS 0.0923 / PSNR 27.56 / SSIM 0.9277

**Previous UV-protocol fusion (185 Surface-Gather):** FID 40.82 / LPIPS 0.0939 / PSNR 27.42 / SSIM 0.9257

**198 PA test-time refine (UV, negative):** FID 103.67 / LPIPS 0.1616 / PSNR 23.68 / SSIM 0.8131 — 100-step Adam on the gather atlas toward 256px views destroys texels. Do not stack on 185/195.

**Completion ablation (192 Gather + nearest fill, no generative model):** FID 52.72 / LPIPS 0.0983 / PSNR 27.13 / SSIM 0.9191 — removing Sync-DDNM costs 11.90 FID with geometry fixed

**Previous SOTA (182 Sync-router + local refine):** FID 42.86 / LPIPS 0.0822 / PSNR 28.54 / SSIM 0.9380

**174 clockDialBlend a050 (hand dial, superseded):** FID 44.87 / LPIPS 0.0830 / PSNR 28.52 / SSIM 0.9374

**Clean no-GT deployable router (172):** FID 45.04 / LPIPS 0.0831 / PSNR 28.52 / SSIM 0.9374

**Best learned soft fusion (176 B2 α-prior):** FID 47.61 / LPIPS 0.0885 / PSNR 28.50 / SSIM 0.9349

**178 Screen288 GT-oracle islands (negative vs 172):** O1 FID 53.01; O2 FID 49.20

**177 automatic local-HF Screen inject (negative):** v1 FID 51.89; b025 FID 48.03

**Object-level routing ablation (proves per-vertex need):** FID 61.66

## Claim discipline

1. **Primary:** **Point-Anchored Surface Texturing** — input-PC colors re-enter fusion as a
   conflict referee (`conflict_anchor`). UV headline is 195 (FID 40.19), not 185.
   Surface-aware pull/gather remains the fusion backbone; per-term ablation (193) shows the
   normal-cosine view weight carries that backbone (+12.73 FID when removed).
   195 vs 185 is significant on the object split (LPIPS 40/14, p=0.0005; PSNR 52/2; SSIM 47/7).
2. **Secondary / deployable vertex-protocol SOTA on pixel metrics:** 189 Gather-router + keep-hires auto local refine, top-12 (no object-name hardcode). Its margin over 182 is consistent but not statistically significant (12 differing objects, 9/3 LPIPS wins, sign-test p = 0.15) — do not lean on it as the headline claim. Atlas-only 195 vertex bake **wins FID** (41.80 vs 42.27) but **loses LPIPS/PSNR/SSIM**; 195 does not absorb 189.
3. **176** = learned soft-fusion mechanism + ablations (not deployable SOTA).
4. **177 / 178 / 187 / 190 / 194a / 196 / 198** = negative results (Screen288 islands / Swin2SR / SD-refined UV atlas glyph corruption / unused-signal wiring / footprint-replaces-cosine / test-time atlas refine).
5. **174** = hand-localized diagnostic; useful as case study.
6. **191** = input-density calibration, analysis only. Answers "why is the dial still soft": the 30k benchmark input carries no dial glyph (0.24 points per covered pixel), and the same fusion with **no generative model** reaches LPIPS 0.0340 at 500k vs 0.0543 for 185. Never quote its numbers as benchmark results, and do not read it as "diffusion is unnecessary" — 192 refutes that on full54.
7. **192** = completion ablation. Removing the generative completion costs 11.90 FID under the UV protocol, so both the completion and the fusion carry weight.

## Regenerate

```bash
python scripts/prepare_paper_materials.py --skip-figures
python scripts/summarize_failure_success_analysis.py
python scripts/make_paper_official_figures.py --thumb 280
python scripts/pack_paper_output.py

# Previous grids (unified / gap / density with older Ours labels) — keep as lab tools, not main text
# python scripts/make_paper_unified_innovation_figure.py --thumb 320
# python scripts/make_paper_gap_figures.py --thumb 300
# python scripts/make_paper_render_comparison_grid.py --thumb 300
# python scripts/make_paper_input_density_figure.py --thumb 380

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

# 195 conflict_anchor vs 185 (UV protocol, per-object then sign test)
python scripts/official_per_object_metric_table.py \
  --gt-root datasets/google_scanned_objects/rendered_imgs_vflip_false \
  --pred-root "output/10_大狠劲视觉补图/185_SurfaceGatherFull54/official_eval/rendered_imgs" --label 185_surface_gather \
  --pred-root "output/10_大狠劲视觉补图/195_PAGather/conflict_anchor/official_eval/rendered_imgs" --label 195_conflict_anchor \
  --out "output/10_大狠劲视觉补图/195_PAGather/per_object_195_vs_185.csv"
python scripts/summarize_paired_significance.py \
  --csv "output/10_大狠劲视觉补图/195_PAGather/per_object_195_vs_185.csv" \
  --method 195_conflict_anchor --baseline 185_surface_gather \
  --out docs/paper/tables/table10_195_vs_185_significance.md

# 195 conflict_anchor vertex-color protocol.
# 195 atlases need texture_flip_v=True (the UV renderer default). Do NOT pass
# --no-texture-flip-v — that flag is for 189's export path. The first bake into
# vertex_protocol used it and is invalid (FID 80.88, LPIPS 0.152); use flipv.
# python scripts/make_vertex_color_fusion_root.py \
#   --mesh-root output/10_大狠劲视觉补图/195_PAGather/conflict_anchor/official_eval \
#   --out-root output/10_大狠劲视觉补图/195_PAGather/conflict_anchor/vertex_protocol_flipv \
#   --subdivide-midpoint 2 --pc-alpha 0.0
# python data/render_meshes.py --rootpath output/10_大狠劲视觉补图/195_PAGather/conflict_anchor/vertex_protocol_flipv --by kaolin_per_vertex
# python data/run_evaluation.py --pred_root_path output/10_大狠劲视觉补图/195_PAGather/conflict_anchor/vertex_protocol_flipv/rendered_imgs \
#   --dataset_name google_scanned_objects --gt_root_path datasets/google_scanned_objects/rendered_imgs_vflip_false
```
