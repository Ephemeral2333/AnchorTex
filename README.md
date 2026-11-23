# AnchorTex

This repository contains the official implementation of **AnchorTex**, a 3D-native framework for high-resolution (`1024×1024` UV) textured mesh reconstruction from colored point clouds (`XYZRGB`).

AnchorTex takes colored point clouds as input and reconstructs corresponding high-quality textured meshes directly in 3D surface and native UV space—replacing slow multi-view 2D diffusion inpainting (e.g. DDNM + NBF) with point-anchored vertex refinement (`13.2 ms`), graph-Laplacian harmonic color diffusion + DiffusionNet surface encoding, and native `1024×1024` Smooth-Sharp UV restoration.

![teaser](assets/teaser.png)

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

### Run AnchorTex Demo (Single `.ply` or Directory)
To reconstruct a `1024×1024` UV textured mesh from any colored point cloud (`.ply`) or directory of `.ply` files:
```bash
python demo.py --pc_file path/to/object.ply --out output/demo
```
The reconstructed mesh will be saved at `output/demo/[object_name]/models/model_normalized.obj` (along with `.mtl` and `.png`, which can be opened in MeshLab or Blender). Use `--no-refine` to disable the 13ms point-anchored vertex refinement, or `--noisy` for noisy input point clouds.

### Run AnchorTex Evaluation (GSO Final 64)
To run end-to-end AnchorTex inference and 20-view `1024×1024` evaluation on the frozen GSO Final 64 test set:
```bash
python test.py
```

### Train Stage 1 (3D Surface Color Field) & Export Pairs
```bash
python inference/surface.py --prepare-pairs \
  --checkpoint output/diffusionnet_pilot_v2/best.pt \
  --stage1-out /media/data2/liyh/AnchorTex/runtime/runs/surface_stage1_v1
```

### Train Stage 2 (Native 1024 UV Smooth-Sharp Restormer)
```bash
# 1) Sharp-GAN training on 173 objects (4000 steps)
python train.py \
  --data /media/data2/liyh/AnchorTex/runtime/datasets/derived/uv_surface_restoration_pairs_expanded_v1 \
  --init /media/data2/liyh/AnchorTex/runtime/runs/surface_uv_restoration_v1/best.pt \
  --out /media/data2/liyh/AnchorTex/runtime/runs/surface_uv_sharp_gan_173_v1 \
  --steps 4000 --batch 4

# 2) Smooth-Sharp polish (1500 steps: lower GAN weight + flat-region TV smoothness)
python train.py \
  --data /media/data2/liyh/AnchorTex/runtime/datasets/derived/uv_surface_restoration_pairs_expanded_v1 \
  --init /media/data2/liyh/AnchorTex/runtime/runs/surface_uv_sharp_gan_173_v1/best.pt \
  --out /media/data2/liyh/AnchorTex/runtime/runs/surface_uv_smooth_sharp_173_v1 \
  --steps 1500 --batch 4 --lr-g 1.5e-5 --gan-weight 0.012 --flat-tv 0.25
```

### Run Baselines (PointDreamer / SPR / NKSR)
We also keep the original baseline scripts for direct comparison:
```bash
# PointDreamer baseline on a single .ply file or directory
python baselines/pointdreamer/demo.py --config configs/default.yaml --pc_file dataset/demo_data/clock.ply

# Screened Poisson Reconstruction (SPR) and NKSR baselines
python inference/baselines.py --help
```