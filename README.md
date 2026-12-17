# AnchorTex: Observation-Guided Flow Matching for Textured Mesh Reconstruction from Colored Point Clouds

Official repository for AnchorTex: Observation-Guided Flow Matching for Textured Mesh Reconstruction from Colored Point Clouds

AnchorTex reconstructs a textured mesh from a colored point cloud. It keeps measured colors and estimated colors distinct, and a single conditional flow-matching network restores a 1024×1024 texture atlas in four steps.

## Installation

We recommend Python 3.10 and a CUDA-capable GPU. The code was tested with PyTorch 2.8.0 and CUDA 12.8.

### 1. Create a conda environment

```bash
conda create -n anchortex python=3.10 -y
conda activate anchortex
```

### 2. Install PyTorch

Install PyTorch before the other dependencies so that `nvdiffrast` is compiled against the correct version.

Visit [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) and copy the command for your OS and CUDA version. The command used in our environment:

```bash
# CUDA 12.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Verify the installation:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install nvdiffrast

`nvdiffrast` is the CUDA rasterizer used for UV baking and rendering. Install it after PyTorch:

```bash
pip install git+https://github.com/NVlabs/nvdiffrast/
```

Quick check:

```bash
python -c "import nvdiffrast.torch as dr; print('nvdiffrast ok')"
```

### 5. Download the POCO geometry checkpoint

Surface reconstruction uses the public POCO weight (`ShapeNet 3k, noise, no normals`). Place it at `models/POCO/checkpoint.pth`:

```bash
wget https://github.com/valeoai/POCO/releases/download/v0.0.0/ShapeNet_3k.zip
unzip ShapeNet_3k.zip
mv ShapeNet_None_FKAConv_InterpAttentionKHeadsNet_None/checkpoint.pth models/POCO/
rm -r ShapeNet_None_FKAConv_InterpAttentionKHeadsNet_None ShapeNet_3k.zip
```

The AnchorTex flow checkpoint used by `demo.py` is `output/uv_flow_173/latest.pt`. Pass another file with `--flow_ckpt` if you keep it elsewhere.

## Inference

Reconstruct a 1024×1024 UV textured mesh from one colored point cloud, or from every `.ply` file in a directory:

```bash
python demo.py --pc_file path/to/object.ply --out output/demo
```

The mesh is written to `output/demo/[object_name]/models/model_normalized.obj`, together with `model_normalized.mtl` and `model_normalized.png`. Open the `.obj` in MeshLab or Blender with those two files in the same folder.

`--ode_steps` sets the number of Euler steps. The paper uses 4. `--no-refine` turns off point-constrained vertex refinement, and `--noisy` switches POCO to its noisy-input setting.

## Results

Compared with PointDreamer, AnchorTex reduces the mean LPIPS distance by 21.6% on Google Scanned Objects. Without fine-tuning, the same network reduces mean LPIPS by 5.7% across three ShapeNet furniture categories. AnchorTex reconstructs a 1024×1024 texture in 3.92 s per object on average. The reported mean runtime for PointDreamer is 48.75 s per object, 12.4 times as long.
