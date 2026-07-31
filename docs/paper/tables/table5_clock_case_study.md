# Table 5: Clock Case Study (Full54 Method Context)

Clock (`Crosley_Alarm_Clock_Vintage_Metal`) motivated local detail refinement. Full54 scores for context:

| method | FID↓ | LPIPS↓ | PSNR↑ | SSIM↑ |
| --- | ---: | ---: | ---: | ---: |
| 172 no-GT router | 45.035479 | 0.083102 | 28.518662 | 0.937413 |
| 174 clockDialBlend a050 | 44.866684 | 0.083040 | 28.521986 | 0.937435 |
| 179 auto local refine v1 | 42.960015 | 0.082466 | 28.581790 | 0.938186 |
| 182 Sync-router + local refine | 42.861638 | 0.082223 | 28.542770 | 0.937956 |
| 188 Gather-router + local refine (top-8, clock not refined) | 42.661738 | 0.081752 | 28.584493 | 0.938808 |
| **189 Gather-router + local refine (top-12, clock refined)** | **42.273192** | **0.081711** | **28.607503** | **0.938957** |

189 generalizes the dial insight without object-name hardcoding: the clock ranks 11th by
`best_mean_hf`, so the standard top-12 budget picks it up automatically (188's top-8 cap missed it).

**Protocol ceiling on the dial.** Even in 189 the dial digits stay softer than the UV-textured
gather mesh (`docs/diagnostics/dial_188_vs_189.png`). Vertex-color baking caps how much dial
detail can survive regardless of fusion quality; the UV protocol (185, FID 40.82) is where the
texture gain is visible. Report both.

**Sharpening the dial further does not work.** 190 pushed the SD-refined views into the UV atlas
and 190b isolated the resolution change. The resolution path is metric-neutral (40.90) while the
generative refinement corrupts glyphs — the dial "3" splits into two strokes — and costs FID
(41.59). See `docs/diagnostics/dial_digits_185_vs_190.png` and the 190 experiment summary. The
remaining headroom is in the 256px completion views themselves, not in fusion or post-sharpening.
