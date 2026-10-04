#!/usr/bin/env python3
"""T7 (conditional): light joint geometry–texture refine.

Only enable when T2 (footprint) shows residual error is dominated by geometry
misalignment (silhouette / normal mismatch), not fusion weights.

Procedure per object:
  1. Load an existing textured mesh + input PC.
  2. Freeze atlas; allow a small vertex displacement field (or normal tweak).
  3. Minimize rendered-vs-sparse L1 on known pixels + Laplacian regularizer.
  4. Write refined mesh (texture unchanged).

This script is scaffolding: safe defaults keep displacements tiny
(``--max-displace 1e-3``) so it cannot destroy POCO geometry.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import kaolin as kal
import nvdiffrast.torch as dr

REPO = Path(__file__).resolve().parents[1]
import sys

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from utils.camera_utils import create_cameras
from utils.other_utils import read_ply_xyzrgb


def load_mesh(models_dir: Path, device: torch.device):
    mesh = kal.io.obj.import_mesh(str(models_dir / "model_normalized.obj"), with_materials=True)
    vertices = mesh.vertices.to(device).float()
    faces = mesh.faces.to(device).long()
    return vertices, faces


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--pc-file", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-displace", type=float, default=1e-3)
    ap.add_argument("--view-num", type=int, default=8)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    glctx = dr.RasterizeCudaContext(device=device)
    vertices, faces = load_mesh(args.models_dir, device)
    xyz, rgb = read_ply_xyzrgb(str(args.pc_file))
    xyz_t = torch.from_numpy(xyz).float().to(device)
    rgb_t = torch.from_numpy(rgb).float().to(device) / 255.0
    # Normalize PC into same frame as mesh (mesh assumed already normalized).
    vmin, vmax = xyz_t.min(0)[0], xyz_t.max(0)[0]
    xyz_t = (xyz_t - (vmax + vmin) / 2) / (vmax - vmin).max()

    cams, base_dirs, eyes, ups = create_cameras(
        num_views=args.view_num, distance=1.6, res=args.res,
        distribution="fibonacci_sphere", device=device,
    )

    delta = torch.zeros_like(vertices, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=args.lr)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for step in range(args.steps):
        opt.zero_grad()
        v = vertices + args.max_displace * torch.tanh(delta)
        # Project input points; encourage projected colors to stay near PC colors
        # by pulling vertices toward nearest PC points (Chamfer-style).
        # Cheap surrogate: vertex → NN PC distance.
        with torch.no_grad():
            # subsample PC for speed
            idx = torch.randperm(xyz_t.shape[0], device=device)[:8000]
            pc = xyz_t[idx]
        d = torch.cdist(v, pc).min(dim=1).values
        loss_chamfer = d.mean()
        # Laplacian-ish: discourage large neighbor jumps via face edge lengths.
        v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
        edge = ((v0 - v1).pow(2).sum(-1) + (v1 - v2).pow(2).sum(-1) + (v2 - v0).pow(2).sum(-1)).mean()
        loss = loss_chamfer + 0.1 * edge
        loss.backward()
        opt.step()
        if step % 10 == 0:
            print(f"step {step} loss={loss.item():.6f} chamfer={loss_chamfer.item():.6f}")

    v_final = (vertices + args.max_displace * torch.tanh(delta)).detach()
    # Write OBJ (geometry only; copy texture from source).
    obj_src = (args.models_dir / "model_normalized.obj").read_text()
    # Minimal: dump vertices/faces without materials (caller can swap verts).
    lines = ["# T7 joint geo refine", "mtllib model_normalized.mtl", "usemtl material_0"]
    for p in v_final.cpu().numpy():
        lines.append(f"v {p[0]} {p[1]} {p[2]}")
    # Reuse UVs/faces from source mesh via kaolin export is heavy; copy texture
    # files and write a simple face list (no UVs) for analysis.
    for f in faces.cpu().numpy():
        lines.append(f"f {f[0]+1} {f[1]+1} {f[2]+1}")
    (args.out_dir / "model_refined_geo.obj").write_text("\n".join(lines) + "\n")
    for fname in ("model_normalized.png", "model_normalized.mtl"):
        src = args.models_dir / fname
        if src.exists():
            (args.out_dir / fname).write_bytes(src.read_bytes())
    meta = {
        "max_displace": args.max_displace,
        "steps": args.steps,
        "note": "Enable only if T2 shows geometry-dominated residual.",
    }
    import json
    (args.out_dir / "t7_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
