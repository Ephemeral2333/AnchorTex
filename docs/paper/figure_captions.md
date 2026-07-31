# Figure Captions

## Figure 1 — main combined figure (`fig_unified_innovations.png`)

**Both innovations on one figure.** Top: pipeline (Input → views → **Inn.1 Surface-Gather / Sync-DDNM** → Gather-router → **Inn.2 Auto Local Refine** → output). Bottom: qualitative grid with columns GT | Baseline | Screen-Splat (push) | **Surface-Gather (Inn.1, UV)** | 181 router | **Ours 189** (Gather + local refine). Blue outline = Innovation 1; orange = Innovation 2. Rows: clock (dial), Tag towel, porcelain teapot.

Per-object multi-view companions: `fig_unified_<object>.png`.

Regenerate: `python scripts/make_paper_unified_innovation_figure.py --thumb 320`

## Figure 2 (`fig_render_comparison_overview.png`)

Extended method zoo under corrected GT. Columns: GT, Baseline (PointDreamer/atlasBake), Screen-Splat, 181 router, 174 clock blend, **Ours 189**. Diff column is abs-diff of Ours 189.

## Figure 3 (`fig_alpha_*_alpha_comparison.png`)

Diagnostic α heatmaps for 176 (mechanism ablation). Prefer Figure 1 for the paper main qualitative panel; α figures are supplementary.

## Figure 4 (`fig_gap_absdiff_summary.png` + `fig_gap_*`)

**Primary qualitative evidence.** Render + abs-diff×5 vs GT + MAE. Columns: Baseline / Screen-Splat / 181 / 174 / **Ours 189**. Use when RGB side-by-side looks too similar.

## Figure 5 (`fig_input_density_scaling.png`) — analysis, not a benchmark claim

**Same layout as Figure 1, for the input-density argument.** Columns: GT | Baseline | Screen-Splat | **Gather 30k (no diffusion)** | **Gather 500k (no diffusion)** | **Ours 189**. Rows: clock / Tag towel / porcelain teapot (same objects as Figure 1). Blue = Surface-Gather with nearest hole-fill only and geometry fixed to 185 POCO; the 500k column is outside the 30k benchmark budget. Orange = deployed Ours 189. Per-object companions: `fig_input_density_<object>.png`.

Meshes (OBJ+MTL+PNG atlas, plus `models_viewerCompat/`):  
`output/10_大狠劲视觉补图/191_InputDensityStudy/multi/meshes_for_view/`

Use this figure to justify **not** pursuing super-resolution or generative sharpening (187 / 190) and to argue that Surface-Gather realises whatever high frequency the input actually contains. Details: `output/10_大狠劲视觉补图/191_InputDensityStudy/EXPERIMENT_SUMMARY.md`.

Regenerate: `python scripts/make_paper_input_density_figure.py --thumb 280`

## Writing note

- Large visual gap: Baseline / Screen-Splat → PC-family (181 / 174 / 189).
- **189** is the deployable qualitative “Ours” (vertex FID **42.27**); Gather screen fallback + keep-hires local refine at the standard top-12 budget. 188 is the same stack capped at top-8 (42.66).
- The dial stays soft in the vertex-color “Ours” column by construction; the Surface-Gather UV column is what shows the texture gain. Do not crop only the vertex column when arguing sharpness.
- **185** is the UV-protocol evidence that pull/gather alone already beats push Screen-Splat (FID 65.23 → 40.82).
- Sync-DDNM (180) fixes independent DDNM cross-view inconsistency (83.5 → 65.2).
- 174 remains a hand-tuned dial diagnostic; 176/177/178 are mechanism / negative-result figures if needed.
- 187 Swin2SR and 190 (SD-refined views in the UV atlas) both failed the dial glyph gate; do not claim generative sharpening as a contribution. Inspect dial figures at digit zoom (`docs/diagnostics/dial_digits_185_vs_190.png`), not object zoom — object crops make the corrupted version look sharper.
- If a reviewer asks why the dial is still soft, answer with Figure 5: the 30k input carries no dial glyph at all, and the same fusion reaches near-GT digits once the input is denser. Always label those columns as analysis outside the benchmark budget.
