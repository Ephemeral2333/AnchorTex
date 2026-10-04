# Figure Captions

Formal figures use method names only. Internal experiment IDs belong in scripts and lab paths, not in titles, column labels, footnotes, or public filenames.

Regenerate the four main figures:

```bash
python scripts/make_paper_official_figures.py --thumb 280
```

Pack into `output/paper/` (main four under `figures/`, previous grids under `legacy/`):

```bash
python scripts/pack_paper_output.py
```

## Figure 1 — Method (`fig1_method.png`)

**Point-Anchored Surface Texturing.** Top: pipeline from a colored point cloud and mesh through synchronized multi-view completion and Surface-Gather pull, then the point-cloud **conflict referee**, to a UV atlas. Bottom: three-panel mechanism.

1. Two visible views assign different colors to the same texel.
2. Surface-Gather measures conflict against the weighted view mean.
3. Ours measures conflict against the kNN point-cloud color, down-weights views that deviate, and does **not** blend that color into the texel.

Writing note: PC color blend variants are weaker than Surface-Gather; the gain is arbitration, not staining. Surface-Gather (normal-cosine view weights) remains the fusion backbone.

## Figure 2 — Qualitative (`fig2_qualitative.png`)

UV protocol. Columns: **GT | PointDreamer | Screen-Splat | Surface-Gather | Ours**. Rows: alarm clock (dial), striped towel (weave), porcelain teapot (seams). Each cell is the full render plus a red-box crop inset.

Footnote metrics (UV, 54 objects): Ours FID 40.19 vs Surface-Gather 40.82 vs Screen-Splat 65.23.

Surface-Gather vs Ours is close at object scale; the crop is the evidence, not a new protocol. Do not mix vertex-bake columns into this grid.

## Figure 3 — Ablation (`fig3_ablation.png`)

Columns: **Surface-Gather | Ours | PC blend (density) | PC blend (fixed)** plus abs-diff of Ours vs GT. Rows: bead bowl, dog bowl, spoon rest (largest pixel-metric wins of the referee over Surface-Gather).

PC blend (density-driven or fixed α) loses to Surface-Gather. Ours only uses the point cloud as a conflict referee.

## Figure 4 — Input density (`fig4_density.png`) — analysis, not a benchmark claim

Columns: **GT | Gather 30k (no diffusion) | Gather 500k (no diffusion) | Ours**. Rows: clock glyphs, striped towel, porcelain teapot.

30k input has 0.24 points per covered pixel and no legible dial glyph. 500k is analysis only, outside the benchmark budget. Ours is the full method at the 30k budget (completion + referee), not a drop-in for the no-diffusion Gather columns.

Meshes for interactive inspection: `output/10_大狠劲视觉补图/191_InputDensityStudy/multi/meshes_for_view/`

## Appendix / lab grids (not main-text figures)

Previous unified, render-comparison, α, gap, and numbered comparison grids live in `output/paper/legacy/` after packing. They still mix vertex/UV protocols or label an older vertex stack as Ours. Do not put them in the main text.

Appendix labels, if used in the PDF, must stay semantic: `SD-refined views`, `test-time atlas refine`, `Ours (vertex bake)` vs `Gather-router + refine`. No experiment IDs on those canvases either.

## Writing notes

- **Ours** = Point-Anchored Surface Texturing / PA-Gather (conflict referee) under the UV protocol.
- PointDreamer in Fig. 2 is the atlasBake UV baseline, not a vertex-refine stack.
- Do not claim the UV headline absorbs vertex-protocol pixel-metric SOTA; atlas-only vertex bake of Ours wins FID but loses LPIPS/PSNR/SSIM to Gather-router + local refine.
- If a reviewer asks why the dial is still soft at 30k, answer with Figure 4: the input sampling has no glyph. Do not answer with super-resolution or test-time atlas refine (both failed).
