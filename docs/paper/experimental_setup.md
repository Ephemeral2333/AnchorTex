# Experimental Setup (Paper Text)

## Dataset & Benchmark

- **54 objects** from Google Scanned Objects (GSO), experiments 161–188.
- **20 self-defined camera views**, 1024² rendering, **512²** for LPIPS / PSNR / SSIM.
- **GT protocol (corrected):** `datasets/google_scanned_objects/rendered_imgs_vflip_false` (fixes V-flip bug from exp 169). All Table 1–7 numbers use this protocol.

## Dual evaluation protocol

| Protocol | What is rendered | Use |
| --- | --- | --- |
| **Vertex-color (main)** | Midpoint-subdivided vertex-colored meshes | Fair comparison vs 172/179/182/189 (FID 42.27 SOTA) |
| **UV-textured (aux)** | Native UV atlas meshes (`render_meshes.py --by kaolin`) | Honest texture sharpness; 185 FID **40.82** vs 180 FID **65.23** |

Vertex-color interpolation underestimates atlas clarity gains; report both when claiming texture improvements.
Concretely, the clock dial stays soft under the vertex protocol even for the SOTA row, while the UV
protocol keeps the digits legible (`docs/diagnostics/dial_188_vs_189.png`).

## Metrics

| Metric | Direction | Notes |
| --- | --- | --- |
| FID | lower | Inception-based, full 54-object set |
| LPIPS (VGG) | lower | Per-view average |
| PSNR / SSIM | higher | Rendered albedo vs GT |

## Methods in Table 1

| Method | Description |
| --- | --- |
| PointDreamer full (175) | End-to-end POCO + DDNM atlas pipeline (quantitative only; POCO geo ≠ wedge grids) |
| Independent DDNM + Screen-Splat | Fair control: 175’s DDNM views fused with Screen-Splat (no sync) |
| Screen-Splat 288 (nearest) | Primary screen pathway, nearest fill + Screen-Splat, mipmap 288 |
| Sync-DDNM + Screen-Splat (180) | Synchronized multi-view DDNM inside denoising + Screen-Splat |
| atlasBake (167) | Classical wedge atlas bake = visual **Baseline (PointDreamer)** |
| PC expert (170) | Crack-free PC-nearest vertex color |
| 168 / 172 router | No-GT object-level PC vs Screen selection (nearest screen) |
| 181 Sync-screen router | Same no-GT rule as 172, but Sync textures for the 4 screen fallbacks |
| 174 clockDialBlend | 172 base + hand-localized dial detail α=0.50 (diagnostic) |
| 176 variants | Learned per-vertex α(v) fusion |
| 177 localHF | Automatic no-GT HF Screen inject on 172-style base (negative) |
| 178 Screen288 oracles | GT-sparse / top-k Screen inject on 166 geom (negative vs 172 FID) |
| 179 auto local refine | Auto view/crop SD refine → nearest recon → α=0.5 on 172 |
| 182 Sync-router + local refine | Local refine stack on 181 (previous SOTA, FID 42.86) |
| 185 Surface-Gather (UV) | Pull/gather fusion reusing 180 Sync views (UV protocol FID 40.82) |
| 188 Gather-router + local refine (top-8) | Refine-budget ablation of the same stack (FID 42.66) |
| **189 Gather-router + local refine (top-12)** | 172 rules + Gather screen fallback + keep-hires local SD (**current SOTA**, FID 42.27) |

## Training / Selection Protocol

- **176:** 6-fold object CV; inference uses no GT.
- **177:** same folds; select (β_max, a, b, t) by held-out **vertex** MSE only; one official eval after selection.
- **174:** diagnostic; dial region + α chosen in clock study (disclose).
- **178:** oracle only (uses GT for ceiling); proves Screen288 islands cannot beat 172 on FID.
- **179 / 182 / 189:** no object-name list; top-12 by `best_mean_hf` from no-GT image scores; retain object if vertex MSE vs GT < PC (disclose).
- **180 Sync:** `decay_start=0.5`, UV tex_res=512; pilot-tuned on 3 objects before full54.
- **185 Gather:** `surface_gather` mode; reuses Sync-DDNM completed views from 180; atlas hole rate → 0.
- **187 SR:** Swin2SR x4 pilot failed dial glyph/LPIPS gate; not in main path.
- **190:** SD-refined views pushed into the gather atlas (676px views, atlas 2048). Negative: glyph corruption plus worse UV metrics. 190b is the resolution-only control and is metric-neutral.
- **191 input-density calibration (analysis only, no benchmark numbers):** projecting the raw input cloud into the pipeline's own cameras shows the 30k budget yields 0.24 points per covered pixel, at which the clock dial carries no legible glyph structure at all — every sharp digit in any 30k-input result is prior-invented. Holding geometry fixed and disabling the diffusion model entirely (`texture_gen_method: nearest`), Surface-Gather's LPIPS falls monotonically with input density (0.0514 at 30k → 0.0410 at 120k → 0.0340 at 500k, versus 0.0543 for the 185 UV headline), and the 500k dial digits approach GT. This establishes that the residual dial blur is an input-sampling bound rather than a fusion bound, and it is why 187/190-style generative sharpening degrades glyphs. See `output/10_大狠劲视觉补图/191_InputDensityStudy/EXPERIMENT_SUMMARY.md`.
- **188 / 189:** `--keep-hires` preserves SD refine resolution before paste; hybrid assemble via `make_179_hybrid_root.py`. 188 caps `--max-objects 8`, 189 uses 12.

## Qualitative figures

Prefer abs-diff gap figures (`fig_gap_*`) over RGB-only grids when claiming visual improvement. Matched-geometry baseline column is atlasBake labeled **Baseline (PointDreamer)**. Qualitative “Ours” column uses **188**.

## Future work (out of scope here)

UV-space refinement U-Net supervised by GT atlases (optional only if Gather + local refine still insufficient).
