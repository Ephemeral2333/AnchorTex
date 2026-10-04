# External baselines survey (Point-Anchored Surface Texturing)

This document accompanies the Point-Anchored stack. Internal ablations alone
are not enough for a paper; we need either a fair external comparison or a
precise argument for why one is impossible under the GSO colored-PC protocol.

## Task definition we need to match

- **Input:** colored point cloud (~30k points), no images, no GT mesh at test time
- **Output:** textured mesh (UV atlas preferred; vertex-color bake accepted for the legacy protocol)
- **Benchmark:** Google Scanned Objects, 54-object PointDreamer split
- **Metrics:** FID / LPIPS / PSNR / SSIM under (a) vertex-color protocol and (b) UV protocol

## Candidate families

| Family | Examples | Public code? | Fair on our protocol? | Notes |
|---|---|---|---|---|
| Point-cloud textured recon | PointDreamer (baseline), GET3D-style texture fields | PointDreamer yes | Yes (ours) | Our starting point |
| Multi-view mesh texturing | TEXTure, Text2Tex, Fancy123, Paint3D | Often yes | **No** as-is | Need posed images; we only have a PC |
| Image-to-3D / SDS | DreamGaussian, LGM, InstantMesh | Yes | **No** as-is | Need a single RGB (or text); not a colored PC |
| Neural texture fields from PC | TextureField / 3D color field fits | Partial | Partially | Closest conceptually; often no UV atlas export |
| Classical PC→mesh color | Poisson + vertex NN color, MeshLab baking | Yes | Yes but weak | We already have PC-nearest expert |
| Recent PC texture papers (2024–2026) | Search: "point cloud texture reconstruction", "colored point cloud texturing" | Case-by-case | Case-by-case | Must verify input modality |

## Recommended actions

1. **Must-run weak external baselines (cheap, fair):**
   - PC-nearest vertex color (`scripts/make_pc_nearest_vertex_color_root.py`) — already in-repo
   - Screen-Splat + independent DDNM (182-era) — already reported
   - Sync-DDNM + Screen-Splat vs Sync-DDNM + Surface-Gather (185) — already reported

2. **Best external candidate if code is runnable:** any 2024+ method that
   accepts a **colored point cloud** and emits a textured mesh. Before claiming
   SOTA, run it on the same 54 objects with the same 30k input PLYs.

3. **If no fair external exists:** state explicitly in the paper:
   > Prior textured-mesh methods either require posed multi-view images or produce
   > vertex colors without a UV atlas. Under the colored-PC → UV-atlas protocol
   > introduced by PointDreamer, the comparable published baseline is PointDreamer
   > itself; we therefore report against it and against strong ablations of our
   > own stack, and release the density-axis benchmark so future work can compare
   > under a controlled input budget.

4. **Do not** force-compare against TEXTure/Text2Tex by rendering our PC into
   fake views and calling that their input — that leaks geometry/visibility
   information they were designed to exploit and is not a fair reading of either
   method.

## Status

- [ ] Literature sweep for 2024–2026 colored-PC texturing papers (update table)
- [ ] Attempt to run one external colored-PC method on 3 pilot objects
- [x] In-repo fair baselines identified (PC-nearest, Screen-Splat, Gather)
- [x] Protocol ceiling / density axis proposed as a new comparison dimension (T6)

## Claim discipline

Until an external method is actually run, paper text should say
"**improves over PointDreamer / prior in-stack SOTA**", not
"**achieves SOTA among all textured-mesh methods**".
