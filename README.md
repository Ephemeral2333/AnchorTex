# AnchorTex

This repository contains the official implementation of **AnchorTex**, a 3D-native framework for high-resolution (`1024×1024` UV) textured mesh reconstruction from colored point clouds (`XYZRGB`).

AnchorTex takes colored point clouds as input and reconstructs corresponding high-quality textured meshes directly in 3D surface and native UV space—replacing slow multi-view 2D diffusion inpainting (e.g. DDNM + NBF) with point-anchored vertex refinement (`13.2 ms`), graph-Laplacian harmonic color diffusion + DiffusionNet surface encoding, and native `1024×1024` Smooth-Sharp UV restoration.

![teaser](assets/teaser.png)

## News
- **2026.11**: Evaluated frozen AnchorTex weights on the **GSO Final 64** blind test set — achieving **64/64 (100%) LPIPS wins**, **-31.2% FID** (`22.57` vs `32.82`), **+0.66 dB PSNR** (`28.43` vs `27.77`), and **6× faster** texture generation (`6.77s` vs `41.2s`) over PointDreamer.
- **2026.11**: Replaced double mesh reconstruction with **13.2ms point-anchored bounded vertex refinement** (`utils/geometry.py`), preserving exact mesh topology and UV layout with zero extra models.
- **2026.11**: Released **Stage 1 Harmonic + DiffusionNet v2** surface color field and **Stage 2 173-object Smooth-Sharp Restormer** (`1024×1024` native UV).

## Install
We conduct our experiments on a single NVIDIA RTX 5090 GPU (32GB) on Ubuntu Linux. Texture generation takes about **6.8s** per object on RTX 5090 (compared to ~41.2s for PointDreamer's DDNM + NBF texture stage).

We tested on Python 3.10, PyTorch 2.8.0, CUDA 12.8. Other recent PyTorch/CUDA versions may also work.
```bash
git clone <your-repo-url>
cd AnchorTex
conda create --name anchortex python=3.10
conda activate anchortex

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install git+https://github.com/NVlabs/nvdiffrast/
pip install -r requirements.txt
```

Download pre-trained weights of [POCO](https://github.com/valeoai/POCO) (`ShapeNet 3k, noise, no normals`) and place it at `models/POCO/checkpoint.pth`:
```bash
wget https://github.com/valeoai/POCO/releases/download/v0.0.0/ShapeNet_3k.zip
unzip ShapeNet_3k.zip
mv ShapeNet_None_FKAConv_InterpAttentionKHeadsNet_None/checkpoint.pth models/POCO/
rm -r ShapeNet_None_FKAConv_InterpAttentionKHeadsNet_None ShapeNet_3k.zip
```

AnchorTex Stage 1 and Stage 2 trained checkpoints are located under `output/`:
- Stage 1 (`DiffusionNet v2` surface color field): `output/diffusionnet_pilot_v2/best.pt`
- Stage 2 (`Smooth-Sharp 173` native 1024 UV Restormer): `output/stage2_smooth_sharp_173/latest.pt`

## Usage

### Run AnchorTex Evaluation (GSO Final 64)
To run end-to-end AnchorTex inference and 20-view `1024×1024` evaluation on the frozen GSO Final 64 test set:
```bash
python eval_final64.py
```
The reconstructed meshes are saved under `output/final64_test/point_refined/[object_name]/models/model_normalized.obj` (along with `.mtl` and `.png`, which can be opened directly in MeshLab or Blender).

### Train Stage 1 (3D Surface Color Field) & Export Pairs
```bash
python inference/surface.py --prepare-pairs \
  --checkpoint output/diffusionnet_pilot_v2/best.pt \
  --stage1-out /media/data2/liyh/AnchorTex/runtime/runs/surface_stage1_v1
```

### Train Stage 2 (Native 1024 UV Smooth-Sharp Restormer)
```bash
# 1) Sharp-GAN training on 173 objects (4000 steps)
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

### Run Baselines (PointDreamer / SPR / NKSR)
We also keep the original baseline scripts for direct comparison:
```bash
# PointDreamer demo on a single .ply file or directory
python demo.py --config configs/default.yaml --pc_file dataset/demo_data/clock.ply

# Screened Poisson Reconstruction (SPR) and NKSR baselines
python inference/baselines.py --help
```

## Key Parameters
Here we explain the important parameters across AnchorTex's three stages:
- **Point-Anchored Vertex Refinement** (`utils/geometry.py:refine_vertices_from_points`):
  - `k=12`: number of nearest raw 3D input points used to compute distance-weighted local target centroids.
  - `max_shift=0.008`: per-vertex bounded displacement cap (with 3-step Laplacian delta smoothing and anti-flip backtracking line search; ~`13.2 ms`/object on CPU).
- **Harmonic Surface Diffusion** (`utils/harmonic.py`):
  - Solves $(\lambda L + \mathrm{diag}(s)) C = b$ via sparse linear solver (`spsolve`, `<0.15s`/mesh) to smoothly propagate observed point colors across unobserved mesh regions, eliminating gray patches on sparse (`1k`) and missing-cap (`cap`) inputs.
- **Stage 2 Smooth-Sharp UV Restoration** (`train_sharp_uv.py`):
  - `--gan-weight`: PatchGAN adversarial loss weight (`0.04` during Sharp-GAN stage; lowered to `0.012` during Smooth-Sharp polish to remove flat-region ripples).
  - `--flat-tv`: flat-region total-variation smoothness weight (`0.25`), gated to regions where GT gradient `< 0.02` so sharp typography and strokes remain crisp.
  - `--lr-g`: generator learning rate (`1.5e-5` during Smooth-Sharp polish).

## Output
Once you run AnchorTex, the results in `output/` are organized as:
- `output/`
  - `diffusionnet_pilot_v2/best.pt`: Stage 1 3D surface color field checkpoint
  - `stage2_smooth_sharp_173/latest.pt`: Stage 2 native `1024×1024` Smooth-Sharp UV checkpoint
  - `final64_test/`
    - `point_refined/[object_name]/models/`
      - `model_normalized.obj`: **the textured mesh reconstructed by AnchorTex (+13ms point-anchored refinement)**
      - `model_normalized.mtl`: corresponding material file
      - `model_normalized.png`: corresponding `1024×1024` UV texture map
    - `poco/[object_name]/models/`: AnchorTex textured mesh on the unmodified POCO mesh
    - `summary.json`: per-object and aggregate PSNR / SSIM / LPIPS / FID metrics
  - `val16_ablation/`: 16-object independent validation ablation results
  - `sparse_1k_cap/`: `1k` sparse and `cap` missing-region robustness results
  - `shapenet_chair_zeroshot/`: ShapeNetCore.v2 8-chair zero-shot generalization results
  - `figures/`: qualitative comparison grids and `paper_summary.md`

## Quantitative Results

### GSO Final 64 Frozen Test Set (20-view `1024×1024`)
| Method | Representation | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | Wins vs PD (PSNR / SSIM / LPIPS) | Texture Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SPR | Vertex Color (~100k verts) | 25.73 | 0.8797 | 0.1432 | 62.92 | — | ~3.3s |
| NKSR + PCNNField | Vertex Color (~600k verts) | **29.21** | 0.9178 | 0.0959 | 57.04 | — | ~1.4s |
| PointDreamer | `1024` UV Texture | 27.77 | 0.9291 | 0.0789 | 32.82 | — | ~41.2s |
| **AnchorTex (Same POCO)** | `1024` UV Texture | 27.99 | 0.9350 | 0.0619 | 22.91 | 56/64 · 62/64 · **64/64** | **6.76s** |
| **AnchorTex (+13ms Point-Refined)** | `1024` UV Texture | 28.43 | **0.9374** | **0.0606** | **22.57** | **59/64 · 62/64 · 64/64** | **6.77s** |

### Additional Benchmarks
- **16-Object Independent Validation (Same POCO)**: `PSNR 29.49` (vs PD `29.33`), `SSIM 0.9500` (vs `0.9453`), `LPIPS 0.0463` (-29.0% vs `0.0652`), `FID 36.99` (-36.4% vs `58.17`), winning `15/16` PSNR, `14/16` SSIM, and `16/16` LPIPS.
- **Sparse (`1k`) & Missing-Cap (`cap`) Robustness**: `+1.20 dB` PSNR / `-10.0%` LPIPS on `1k` (`26.46 / 0.1527` vs DDNM `25.26 / 0.1698`), and `+2.44 dB` PSNR / `-11.6%` LPIPS on `cap` (`26.39 / 0.1248` vs `23.95 / 0.1413`).
- **ShapeNetCore.v2 Chairs Zero-Shot (8 Objects, Same POCO)**: `PSNR 23.19` (vs PD `23.15`), `SSIM 0.9081` (vs `0.9076`), `LPIPS 0.0969` (vs `0.1020`), winning **8/8 (100%)** on LPIPS with zero retraining.

## Acknowledgement
This work is built upon [PointDreamer](https://github.com/YuQiao0303/PointDreamer), [POCO](https://github.com/valeoai/POCO), [DiffusionNet](https://github.com/nmwsharp/diffusion-net), [Restormer](https://github.com/swz30/Restormer), and [nvdiffrast](https://github.com/NVlabs/nvdiffrast). Thank the authors for their amazing work!
