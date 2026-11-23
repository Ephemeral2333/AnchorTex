# AnchorTex

**AnchorTex** is a standalone 3D-native framework for reconstructing high-resolution (`1024×1024` UV) textured meshes from colored 3D point clouds (`XYZRGB`).

Unlike 2D-to-3D projection pipelines (e.g. PointDreamer) that render sparse points to low-resolution `256×256` views, run slow 2D diffusion inpainting (DDNM), and heuristically blend them back onto 3D (NBF), AnchorTex anchors **geometry, 3D surface color, and native `1024×1024` UV restoration** directly to the input 3D point cloud—achieving **64/64 (100%) LPIPS wins**, **-31.2% FID**, **+0.66 dB PSNR**, and **6× faster** texture generation over PointDreamer on the frozen GSO Final 64 test set.

---

## Pipeline

```text
Colored Point Cloud (XYZRGB)
  │
  ├─ ① Surface Mesh & Point-Anchored Vertex Refinement (utils/geometry.py)
  │     POCO initial mesh + UV unwrap, followed by 13.2ms bounded vertex refinement
  │     directly anchored to the raw 3D input points (topology & UV preserved, zero extra models).
  │
  ├─ ② Stage 1: 3D Surface Color Field (utils/harmonic.py, inference/surface.py)
  │     Mesh graph-Laplacian harmonic diffusion (eliminates gray hole patches on 1k/cap)
  │     + DiffusionNet v2 surface encoder with local adaptive kernel → seamless 1024×1024 initial UV.
  │
  └─ ③ Stage 2: Native 1024 UV Smooth-Sharp Restoration (train_sharp_uv.py, test.py)
        8-channel UVResidualRestormer fusing Stage-1 UV + exact 3D point projection + masks,
        trained on 173 objects with high-gradient patch sampling, edge-weighted L1, strong spatial
        LPIPS, lightweight PatchGAN, and flat-region TV smoothness.
  │
Output: 1024×1024 Textured Mesh (model_normalized.obj / .mtl / .png)
```

---

## Main Results

### 1. GSO Final 64 Frozen Test Set (20-view `1024×1024`)

| Method | Representation | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | Wins vs PD (PSNR / SSIM / LPIPS) | Texture Time / Obj |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPR** (Screened Poisson) | Vertex Color (~100k verts) | 25.73 | 0.8797 | 0.1432 | 62.92 | — | ~3.3s |
| **NKSR + PCNNField** | Vertex Color (~600k verts) | **29.21** | 0.9178 | 0.0959 | 57.04 | — | ~1.4s |
| **PointDreamer** (POCO + DDNM + NBF) | `1024` UV Texture | 27.77 | 0.9291 | 0.0789 | 32.82 | — | ~41.2s (63.3s total) |
| **AnchorTex (Same POCO Mesh)** | `1024` UV Texture | 27.99 | 0.9350 | 0.0619 | 22.91 | 56/64 · 62/64 · **64/64** | **6.76s (6× faster)** |
| **AnchorTex (+13ms Point-Refined)** | `1024` UV Texture | 28.43 | **0.9374** | **0.0606** | **22.57** | **59/64 · 62/64 · 64/64** | **6.77s (+13.2ms)** |

### 2. Ablation on 16 Independent Validation Objects (Same POCO Mesh)

| Configuration | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | Wins vs PD (PSNR / SSIM / LPIPS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PointDreamer (Baseline) | 29.33 | 0.9453 | 0.0652 | 58.17 | — |
| Stage 1 + Stage 2 (45-obj Sharp-GAN) | 29.19 | 0.9457 | 0.0563 | 45.38 | 6/16 · 11/16 · 13/16 |
| Stage 1 + Stage 2 (173-obj Sharp-GAN) | 29.37 | 0.9482 | 0.0468 | 36.82 | 8/16 · 14/16 · 16/16 |
| **Stage 1 + Stage 2 (173-obj Smooth-Sharp)** | **29.49** | **0.9500** | **0.0463 (-29.0%)** | **36.99 (-36.4%)** | **15/16 · 14/16 · 16/16** |

### 3. Sparse (`1k`) & Missing-Cap (`cap`) Robustness (3 Probes, `512px`)

| Regime | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | :--- | :---: | :---: | :---: |
| **`1k` Sparse** | PointDreamer / DDNM | 25.26 | — | 0.1698 |
| | **AnchorTex (Harmonic + Stage 1/2)** | **26.46 (+1.20 dB)** | **0.8964** | **0.1527 (-10.0%)** |
| **`cap` Missing** | PointDreamer / DDNM | 23.95 | — | 0.1413 |
| | **AnchorTex (Harmonic + Stage 1/2)** | **26.39 (+2.44 dB)** | **0.9019** | **0.1248 (-11.6%)** |

### 4. Cross-Dataset Zero-Shot Generalization (ShapeNetCore.v2 Chairs, 8 Objects)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Wins vs PD (PSNR / SSIM / LPIPS) |
| :--- | :---: | :---: | :---: | :---: |
| PointDreamer | 23.15 | 0.9076 | 0.1020 | — |
| **AnchorTex Zero-Shot (Same POCO)** | **23.19** | **0.9081** | **0.0969 (-4.9%)** | 4/8 · 4/8 · **8/8 (100%)** |

---

## Repository Structure

```text
AnchorTex/
├── utils/
│   ├── harmonic.py           # Graph-Laplacian harmonic color diffusion on 3D meshes
│   ├── geometry.py           # Closest-point ops & 13ms point-anchored bounded vertex refinement
│   └── projection.py         # Bilinear UV observation operator A, adjoint A^T, and CG projection
├── inference/
│   ├── surface.py            # Stage 1: DiffusionNet v2 surface color field training & UV export
│   ├── pointdreamer.py       # Official PointDreamer baseline runner
│   └── baselines.py          # Official SPR and NKSR baseline runner
├── models/
│   └── restormer.py          # 8-channel identity-initialized UVResidualRestormer
├── train_sharp_uv.py         # Stage 2: Smooth-Sharp Restormer training (edge-L1 + LPIPS + PatchGAN + flat-TV)
├── test.py                   # Stage 2 inference on exported Stage-1 meshes
├── eval_final64.py           # End-to-end Final 64 frozen test evaluation & timing
└── output/                   # Symlinked final checkpoints, benchmark results, and figures/
```

---

## Quick Start

### Environment
```bash
conda activate anchortex
```

### Stage 1: Train / Export 3D Surface Field
```bash
python inference/surface.py --prepare-pairs \
  --checkpoint output/diffusionnet_pilot_v2/best.pt \
  --stage1-out /media/data2/liyh/AnchorTex/runtime/runs/surface_stage1_v1
```

### Stage 2: Train Native 1024 UV Smooth-Sharp Restormer (173 Objects)
```bash
# 1) Sharp-GAN training (4000 steps)
python train_sharp_uv.py \
  --data /media/data2/liyh/AnchorTex/runtime/datasets/derived/uv_surface_restoration_pairs_expanded_v1 \
  --init /media/data2/liyh/AnchorTex/runtime/runs/surface_uv_restoration_v1/best.pt \
  --out /media/data2/liyh/AnchorTex/runtime/runs/surface_uv_sharp_gan_173_v1 \
  --steps 4000 --batch 4

# 2) Smooth-Sharp polish (1500 steps: lower GAN weight + flat-region TV smoothness)
python train_sharp_uv.py \
  --data /media/data2/liyh/AnchorTex/runtime/datasets/derived/uv_surface_restoration_pairs_expanded_v1 \
  --init /media/data2/liyh/AnchorTex/runtime/runs/surface_uv_sharp_gan_173_v1/best.pt \
  --out /media/data2/liyh/AnchorTex/runtime/runs/surface_uv_smooth_sharp_173_v1 \
  --steps 1500 --batch 4 --lr-g 1.5e-5 --gan-weight 0.012 --flat-tv 0.25
```

### Evaluation (Final 64 Frozen Test)
```bash
python eval_final64.py
```

### Output Layout (`output/`)
- `output/diffusionnet_pilot_v2/` — Stage 1 `DiffusionNet v2` checkpoint (`best.pt`)
- `output/stage2_smooth_sharp_173/` — Stage 2 final `Smooth-Sharp 173` checkpoint (`latest.pt`)
- `output/final64_test/` — Final 64 textured meshes (`poco/`, `point_refined/`) & `summary.json`
- `output/val16_ablation/` — 16-object independent validation results
- `output/sparse_1k_cap/` — `1k` sparse & `cap` missing-region results
- `output/shapenet_chair_zeroshot/` — ShapeNetCore.v2 8-chair zero-shot results
- `output/figures/` — Comparison figures & `paper_summary.md`
