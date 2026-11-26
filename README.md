# AnchorTex

This repository contains the official implementation of **AnchorTex**, a fast single-network **Conditional Flow Matching** framework for high-resolution (`1024×1024` UV) textured mesh reconstruction from colored 3D point clouds (`XYZRGB`).

AnchorTex takes colored point clouds as input and reconstructs corresponding high-quality textured meshes without multi-view 2D diffusion inpainting or extra surface-encoding networks: parameter-free point-constrained vertex refinement (`< 50 ms`) and 3D harmonic surface initialization (`~1.4s`) construct a hole-free coarse UV source $X_0$, which a single **Conditional UV Flow Matching** network (`~0.58s`, 2-step Euler ODE) transports along a straight trajectory to a sharp `1024×1024` texture map.

![teaser](assets/teaser.png)

## News
- **2026.11**: Simplified AnchorTex to a **pure single-network Conditional Flow Matching** pipeline (removing `DiffusionNet` with zero accuracy loss), cutting texture generation time to **`1.97s` per object (21× faster than PointDreamer)** while achieving **64/64 (100%) LPIPS wins**, **-28.6% FID** (`23.45` vs `32.82`), and **+0.65 dB PSNR** (`28.42` vs `27.77`) on the frozen **GSO Final 64** blind test set.
- **2026.11**: Added standalone single-file CLI (`demo.py`) for arbitrary `.ply` files and directories.

## Install
We conduct our experiments on a single NVIDIA RTX 5090 GPU (32GB) on Ubuntu Linux. Texture generation takes only **~1.97s** per object on RTX 5090 (compared to ~41.2s for PointDreamer's DDNM + NBF texture stage).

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

The trained AnchorTex Conditional Flow Matching checkpoint is located at:
- `output/uv_flow_173/latest.pt`

## Usage

### Run AnchorTex Demo (Single `.ply` or Directory)
To reconstruct a `1024×1024` UV textured mesh from any colored point cloud (`.ply`) or directory of `.ply` files:
```bash
python demo.py --pc_file path/to/object.ply --out output/demo
```
The reconstructed mesh will be saved at `output/demo/[object_name]/models/model_normalized.obj` (along with `.mtl` and `.png`, ready for MeshLab or Blender). Optional flags: `--ode_steps 2` (`1`, `2`, or `4`), `--no-refine`, `--noisy`.

### Run AnchorTex Evaluation (GSO Final 64)
To run end-to-end zero-`DiffusionNet` Conditional Flow Matching inference and 20-view `1024×1024` evaluation on the frozen GSO Final 64 test set:
```bash
python test.py
```

### Train Conditional UV Flow Matching (173 GSO Objects)
```bash
python train.py \
  --data /media/data2/liyh/AnchorTex/runtime/datasets/derived/uv_surface_restoration_pairs_expanded_v1 \
  --out /media/data2/liyh/AnchorTex/runtime/runs/uv_adv_flow_173_v2 \
  --steps 3200 --polish-start 2000 --batch 4
```

### Run Baselines (PointDreamer / SPR / NKSR)
```bash
# PointDreamer baseline on a single .ply file or directory
python baselines/pointdreamer/demo.py --config configs/default.yaml --pc_file dataset/demo_data/clock.ply

# Screened Poisson Reconstruction (SPR) and NKSR baselines
python inference/baselines.py --help
```

## Key Parameters
- **Point-Constrained Vertex Refinement** (`utils/geometry.py:refine_vertices_from_points`):
  - `k=12`: nearest raw 3D input points used to compute distance-weighted local surface targets, with 3-step Laplacian delta smoothing and anti-flip backtracking line search (`< 50 ms`/object on CPU, exact topology & UV preserved).
- **Parameter-Free 3D Surface Initialization** (`utils/surface_init.py:bake_surface_initial_uv`):
  - Solves graph-Laplacian harmonic propagation $(\lambda L + \mathrm{diag}(s)) C = b$ plus geodesic-gated local 3D kernel interpolation and Voronoi seam padding in `~1.35s`/mesh (zero neural weights).
- **Conditional UV Flow Matching** (`models/flow.py`, `train.py`):
  - `--ode_steps`: deterministic Euler ODE integration steps from coarse source $X_0$ to sharp target $X_1$ (`2` by default, `0.58s`/object).
  - `--polish-start`: step at which adversarial endpoint weight smoothly anneals (`0.038 -> 0.012`) while gated flat-region TV ramps (`0.04 -> 0.25`).

## Output
- `output/`
  - `uv_flow_173/latest.pt`: trained Conditional UV Flow Matching checkpoint
  - `final64_test/`: Final 64 reconstructed textured meshes (`poco/`, `point_refined/`) & `summary.json`
  - `val16_ablation/`: 16-object independent validation results & `summary.json`
  - `sparse_1k_cap/`: `1k` sparse and `cap` missing-region robustness results
  - `shapenet_chair_zeroshot/`: ShapeNetCore.v2 8-chair cross-dataset zero-shot results
  - `figures/`: qualitative comparison grids, pipeline diagrams (`anchortex_cvpr_pipeline_zh/en.*`), and `paper_summary.md`

## Quantitative Results

### GSO Final 64 Frozen Test Set (20-view `1024×1024`)
| Method | Representation | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | Wins vs PD (PSNR / SSIM / LPIPS) | Texture Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SPR | Vertex Color (~100k verts) | 25.73 | 0.8797 | 0.1432 | 62.92 | — | ~3.3s |
| NKSR + PCNNField | Vertex Color (~600k verts) | **29.21** | 0.9178 | 0.0959 | 57.04 | — | ~1.4s |
| PointDreamer | `1024` UV Texture | 27.77 | 0.9291 | 0.0789 | 32.82 | — | ~41.2s |
| **AnchorTex (Same POCO)** | `1024` UV Texture | 27.99 | 0.9345 | 0.0634 | 23.78 | 57/64 · 61/64 · **64/64** | **1.97s (21×)** |
| **AnchorTex (+Point-Refined)** | `1024` UV Texture | 28.42 | **0.9368** | **0.0621** | **23.45** | **59/64 · 63/64 · 64/64** | **2.02s (20×)** |

### Additional Benchmarks
- **16-Object Independent Validation**: `PSNR 29.99` (vs PD `29.33`), `SSIM 0.9517` (vs `0.9453`), `LPIPS 0.0465` (-28.7% vs `0.0652`), `FID 37.46` (-35.6% vs `58.17`), winning **15/16 PSNR · 15/16 SSIM · 16/16 LPIPS** in `1.95s`/object.
- **Sparse (`1k`) & Missing-Cap (`cap`) Robustness**: `+1.20 dB` PSNR on `1k` (`26.46 / 0.1533` vs DDNM `25.26 / 0.1698`), and `+2.45 dB` PSNR / `-13.7%` LPIPS on `cap` (`26.40 / 0.1219` vs `23.95 / 0.1413`).
- **Cross-Dataset Zero-Shot Generalization (ShapeNetCore.v2 Chairs, 8 Objects)**: `PSNR 23.60` (`+0.45 dB` vs PD `23.15`), `SSIM 0.9100` (vs `0.9076`), `LPIPS 0.0950` (vs `0.1020`), winning **8/8 (100%)** on LPIPS both on unmodified POCO and with point refinement.

## Acknowledgement
This work is built upon [PointDreamer](https://github.com/YuQiao0303/PointDreamer), [POCO](https://github.com/valeoai/POCO), [Restormer](https://github.com/swz30/Restormer), and [nvdiffrast](https://github.com/NVlabs/nvdiffrast). Thank the authors for their amazing work!
