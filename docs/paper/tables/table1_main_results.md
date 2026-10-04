# Table 1: Full54 Main Results (Corrected Clean-GT Protocol)

> 2026-09-06 数据审计更新：历史 185/193/195 full54 结果包含 TABLEWARE_SET、TWISTED_PUZZLE 两例对象缓存错配。入口已修复，旧产物和本页数字尚未重建重评；引用时必须披露这一限制。见[身份错配审计](../../experiments/surface_detail_legacy_geometry_mismatch.md)。

Benchmark: 54 Google Scanned Objects, 20 self-defined views, 512² evaluation. GT: `rendered_imgs_vflip_false`.

| method | FID↓ | LPIPS↓ | PSNR↑ | SSIM↑ |
| --- | --- | --- | --- | --- |
| PointDreamer full | 76.151187 | 0.15129086 | 21.73458610 | 0.86602357 |
| Independent DDNM + Screen-Splat | 83.457248 | 0.13596213 | 21.37027686 | 0.86236261 |
| Screen-Splat 288 (nearest) | 63.156511 | 0.10720802 | 26.44832347 | 0.91264978 |
| Sync-DDNM + Screen-Splat (180) | 65.225956 | 0.10792345 | 26.40039264 | 0.91150785 |
| 167 atlasBake | 70.038447 | 0.10951954 | 26.39877747 | 0.91282304 |
| 170 PC expert | 46.411593 | 0.08383968 | 28.42755380 | 0.93614650 |
| 168 router | 64.357165 | 0.10583316 | 26.65267766 | 0.91536098 |
| 172 no-GT router | 45.035479 | 0.08310231 | 28.51866169 | 0.93741342 |
| 181 Sync-screen router | 44.936456 | 0.08285978 | 28.47964141 | 0.93718394 |
| 174 clockDialBlend a050 | 44.866684 | 0.08303959 | 28.52198607 | 0.93743548 |
| 176 per-vertex v1 | 49.594969 | 0.09450912 | 28.37636321 | 0.93238949 |
| 176 B2 alpha-prior | 47.605181 | 0.08845453 | 28.49610575 | 0.93489688 |
| 177 localHF detail v1 | 51.886528 | 0.09085488 | 28.18974588 | 0.93087295 |
| 177 localHF detail b025 | 48.030497 | 0.08811211 | 28.41446571 | 0.93449745 |
| 178 O1 Sparse-GT oracle (Screen288) | 53.012639 | 0.09209064 | 28.19698640 | 0.93152377 |
| 178 O2 TopK-GT oracle (5%, Screen288) | 49.199590 | 0.08674532 | 28.34709306 | 0.93458982 |
| 179 auto local refine v1 | 42.960015 | 0.08246574 | 28.58179009 | 0.93818557 |
| 182 Sync-router + local refine | 42.861638 | 0.08222321 | 28.54276981 | 0.93795608 |
| 185 Surface-Gather (UV protocol) | 40.822497 | 0.09387782 | 27.42255443 | 0.92566796 |
| **195 PA-Gather conflict_anchor (UV protocol)** | **40.186414** | **0.09227452** | **27.55984981** | **0.92770294** |
| 195 PA-Gather density blend (UV protocol) | 41.495783 | 0.09218292 | 27.58387625 | 0.92866896 |
| 195 PA-Gather fixed α=0.35 (UV protocol) | 42.033337 | 0.09268538 | 27.57527358 | 0.92824074 |
| 195 PA-Gather + footprint (UV protocol, negative) | 43.631802 | 0.09434902 | 27.58522197 | 0.92797523 |
| 194a unused-signal wiring (UV protocol, negative) | 44.126785 | 0.09534942 | 27.40169471 | 0.92418222 |
| 196 footprint replaces cosine (UV protocol, negative) | 49.111850 | 0.10219479 | 27.25653726 | 0.92160928 |
| 198 PA test-time refine (UV protocol, negative) | 103.669325 | 0.16163594 | 23.67572279 | 0.81312445 |
| 190b Surface-Gather, hires path only (UV protocol) | 40.897813 | 0.09388681 | 27.39783452 | 0.92538876 |
| 190 Surface-Gather + SD-refined views (UV protocol, negative) | 41.591967 | 0.09462643 | 27.18531383 | 0.92427554 |
| 192 Surface-Gather + nearest fill, no generative model (UV protocol) | 52.724774 | 0.09826107 | 27.12572226 | 0.91905412 |
| 188 Gather-router | 45.145866 | 0.08264976 | 28.50664550 | 0.93759942 |
| 188 Gather-router + local refine (top-8) | 42.661738 | 0.08175178 | 28.58449280 | 0.93880809 |
| **189 Gather-router + local refine (top-12)** | **42.273192** | **0.08171147** | **28.60750260** | **0.93895675** |
| 195 PA-Gather conflict_anchor (vertex protocol, atlas-only bake) | 41.800171 | 0.09049979 | 28.07450258 | 0.93476317 |

Notes:
- Rows 161/180/185/190/192/194/195/196/198 are **UV-textured mesh** evaluations (`render_meshes.py --by kaolin`).
- Rows 166–189 and the 195 atlas-only bake are the matched-geometry **vertex-color**
  protocol (`render_meshes.py --by kaolin_per_vertex`). 195 vertex numbers are from
  `vertex_protocol_flipv` (`texture_flip_v=True`, `--pc-alpha 0`, midpoint subdivide 2).
  An earlier bake copied 189's `--no-texture-flip-v` and is invalid (FID 80.88 /
  LPIPS 0.152); do not cite `vertex_protocol/` without `_flipv`.
- 185 shows that pull/gather fusion alone already beats push Screen-Splat (180 FID 65.23 → 40.82) under the UV protocol.
  Per-term ablation (`tables/table9_gather_term_ablation.md`) attributes most of that to the
  **normal-cosine view weight**: removing it costs 12.73 FID, while conflict suppression, the
  sharpen exponent and the NBF shrink are worth 1.7–1.9 FID each.
- **195 conflict_anchor is the UV-protocol headline** (FID **40.19**, −0.64 vs 185). Point-cloud
  colors re-enter fusion as a *conflict referee*, not as a texel blend. The two blend ablations
  (density 41.50 / fixed 42.03) both lose to 185, so the gain is the arbitration mechanism.
  Paired per-object test vs 185 (`tables/table10_195_vs_185_significance.md`):
  LPIPS 40/14 (p=0.0005), PSNR 52/2, SSIM 47/7; all three bootstrap CIs exclude 0
  and there are **zero ties**. The −0.64 FID gap is a broad object-level win, not
  a 12-object routing artifact like 189 vs 182.
- **194a is a negative-result control.** Wiring unused fusion signals (auto confidence, edge
  weight, multi-level NBF, soft depth) degrades 3.31 FID. Remaining headroom is not in weight
  engineering; this is why 195 is a structural change.
- **196 is a negative result.** Replacing the cosine term with a UV/world footprint proxy costs
  8.29 FID; stacking footprint on 195 also hurts (43.63). Do **not** rewrite 193 as "cosine is a
  degenerate footprint". T7 joint geo-texture stays disabled.
- **198 is a negative result.** Point-anchored test-time Adam (100 steps, lr=0.05) on the
  Surface-Gather atlas, supervising known pixels with sparse PC paints and unknown pixels
  with 256px inpainted views upsampled to the hardcoded 1024 rasterizer, **destroys** the
  atlas (FID 40.82 → 103.67, SSIM 0.813). The clock render shows a texel-grid hash, not a
  V-flip. Do not ship this refine on top of gather; 185/195 keep `optimize_from: None`.
- 190b isolates the high-resolution path (676px views, atlas 2048) and is metric-neutral vs 185, so the
  0.77 FID gap of 190 is attributable to the SD-refined views, not to the resolution change.
- **190 is a negative result.** At pixel-level zoom the SD-refined atlas raises local contrast but
  corrupts dial glyphs: the "3" breaks into two strokes and "2" / "10" fragment
  (`docs/diagnostics/dial_digits_185_vs_190.png`). Same failure class as 187 Swin2SR, just subtler —
  it survives a whole-object crop and only shows under digit-level zoom.
- The same SD refine is safe under the vertex protocol (189), where it is blended at α=0.5 onto coarse
  vertex colors and cannot inject false glyph structure at texel resolution.
- **189** remains the vertex-protocol SOTA on **LPIPS / PSNR / SSIM** (0.0817 / 28.61 / 0.9390).
  Atlas-only 195 (`pc-alpha=0`, no router, no local refine) **wins FID** (41.80 vs 42.27) but
  loses the three pixel metrics. Do **not** claim 195 absorbs 189: 189 still carries
  high-frequency identity via PC-expert routing + refine. UV 195 (40.19) and vertex 189
  (42.27) remain different protocols. The 189-vs-182 gap is small and rests on a
  **12-object subset** (the other 42 objects render identically); paired per-object
  testing gives 9/3 LPIPS wins, sign-test p = 0.15
  (`tables/table8_189_vs_182_significance.md`).
- **192** removes the generative completion entirely (nearest hole-fill) with geometry fixed to the
  185 meshes, and costs **11.90 FID** under the UV protocol (40.82 → 52.72). Since 190b showed the
  high-resolution path is metric-neutral, this isolates the completion step and shows both parts of
  the stack are necessary. It also overturns the 3-object reading in 191, where the no-diffusion path
  looked *better* on LPIPS — those three objects are unusually well covered by the 8 views.
- The residual dial softness of every row above is an **input-sampling bound, not a fusion bound**: the
  benchmark's 30k-point input carries no legible dial glyph at all (0.24 points per covered pixel). With
  geometry fixed and the diffusion model removed entirely, Surface-Gather's per-object LPIPS on the clock
  drops monotonically with input density (0.0514 at 30k → 0.0410 at 120k → 0.0340 at 500k vs 0.0543 for
  185), reaching near-GT digits without any generative sharpening. Analysis only, outside the benchmark
  protocol: `output/10_大狠劲视觉补图/191_InputDensityStudy/EXPERIMENT_SUMMARY.md`.
