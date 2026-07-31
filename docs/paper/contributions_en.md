# 论文贡献点（英文）

## Primary: Screen-Splat → Surface-Gather Surface Fusion

We identify atlas-space unprojection as a major bottleneck in colored-point-cloud-to-textured-mesh reconstruction. Screen-Splat first replaced error-prone atlas-to-view sampling with **raster-visible screen-pixel-to-UV splatting** (Table 1: FID 76.15 / 70.04 → 63.16). A further diagnosis showed that residual dial ghosting and speckles arise in the **push/scatter + integer quantization** step of view→UV fusion—not in the completion model.

We therefore propose **Surface-Gather**: for each atlas texel, project `gb_pos` into all views, apply depth visibility, **bilinear pull-sample** colors, and fuse with surface-aware weights (normal cosine power, conflict suppression, sharpen). Atlas hole rate drops to zero without NBF boundary heuristics.

- UV protocol (native textured mesh): Sync-DDNM + Screen-Splat FID **65.23** → Surface-Gather FID **40.82**
- Vertex-color protocol (paper main comparison): Gather-router + Auto Local Refine (**189**) FID **42.27**, beating prior **182** at **42.86**

Note the protocol ceiling: vertex-color baking discards dial-level high frequency no matter how good
the fusion is, so texture-sharpness gains must be reported under the UV protocol.

## Secondary A: Synchronized Multi-View DDNM (Sync-DDNM, 180)

Independent DDNM completions disagree in overlaps; late fusion can only average into blur. Sync-DDNM consensus-projects each step’s x0 onto a shared UV (strong early sync, decayed late for detail):

- Independent DDNM + Screen-Splat: FID **83.46**
- Sync-DDNM + Screen-Splat: FID **65.23** (large gain over independent DDNM)
- nearest Screen-Splat: FID **63.16**

Wiring Sync textures into the 172 no-GT router (181) yields FID **44.94**, slightly better than nearest-screen fallback (45.04).

## Secondary B: Local Detail Refine + Per-Vertex Fusion Analysis

Under the corrected protocol, atlas paths risk seams/black cracks while PC-nearest is stable but loses high-frequency detail (clock dial). The deployable stack keeps a PC-default router and adds automatic local refine:

1. **189 Gather-router + Auto Local Refine (current internal SOTA)**  
   Screen fallback switched to Surface-Gather (185); SD refine pastes keep high resolution (`--keep-hires`);
   refine budget matches the 179/182 top-12 protocol.  
   Full54: **FID 42.27** / LPIPS 0.0817 / PSNR 28.61 / SSIM 0.9390 — beats 182 (42.86) and 179 (42.96).
   188 is the same stack capped at top-8 (FID 42.66), which drops the clock.

2. **182 Sync-router + Auto Local Refine (previous SOTA)**  
   Local SD refine on 181; FID **42.86**.

3. **179 Auto Local Refine** — FID **42.96**.

4. **176 / 174 / 177 / 178** — B2 best FID **47.61**; 174 hand-tuned dial diagnostic; 177/178 negative.

## Auxiliaries and Negatives

- **Surface-ControlNet:** view enhancement only.
- **Write-gate:** worse than Screen-Splat under corrected GT (Table 4).
- **Swin2SR / generative SR (187):** jagged dial digits / glyph risk; failed gate; not in the main path.
- **Pushing SD-refined views into the UV atlas (190):** raises local contrast but corrupts glyphs (dial
  "3" splits into two strokes, "2"/"10" fragment) and worsens all four UV metrics (40.82 → 41.59). The
  190b control shows the hi-res path itself is metric-neutral (40.90), so the loss is due to generative
  refinement. Lesson: verify such methods at texel zoom; object-level crops hide the corruption.
- **Sync vs nearest:** Sync fixes DDNM cross-view inconsistency; Surface-Gather now dominates standalone screen fusion under the UV protocol.

## Recommended abstract sentence

> We propose Surface-Gather Surface Fusion: replacing push/scatter multi-view texture fusion with continuous texel-wise pull sampling to eliminate holes, quantization jaggies, and misaligned ghosts; combined with synchronized multi-view DDNM and automatic local SD refinement, we achieve the strongest results under a corrected clean-GT protocol on a 54-object benchmark (FID 42.27).
