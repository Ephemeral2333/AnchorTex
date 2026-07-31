#!/usr/bin/env python3
"""Visualize learned per-vertex fusion alpha as spatial heatmaps.

For each requested object this renders the predicted alpha(v) as a
viridis-colormapped vertex-color mesh with the official kaolin per-vertex
renderer (same self-defined 20 views as the benchmark), then composes a
comparison grid per object:

    GT render | Screen-Splat 288 | PC expert | learned fusion | alpha heatmap

Bright/yellow alpha means "trust the Screen-Splat completed texture";
dark/purple means "trust the direct point-cloud color".
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import nvdiffrast
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.camera_utils import create_cameras, render_per_vertex_color_mesh  # noqa: E402


def write_obj_with_vertex_colors(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for v, c in zip(vertices, colors):
            f.write(f"v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f} {c[0]:.7f} {c[1]:.7f} {c[2]:.7f}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


def load_view(img_dir: Path, view_idx: int) -> np.ndarray:
    path = img_dir / f"albedo_{view_idx:03d}.png"
    img = Image.open(path).convert("RGB")
    return np.asarray(img)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", required=True)
    parser.add_argument("--alpha-root", required=True)
    parser.add_argument("--objects", nargs="+", required=True)
    parser.add_argument("--gt-render-root", default="datasets/google_scanned_objects/rendered_imgs_vflip_false/google_scanned_objects")
    parser.add_argument(
        "--atlas-render-root",
        default="output/10_大狠劲视觉补图/167_VertexColorFusionFull54/full54_atlasBake_wedge_sub2_a000/rendered_imgs/google_scanned_objects",
        help="Matched-geometry PointDreamer-style atlas bake (167). Prefer over end-to-end POCO PD-full for qualitative grids.",
    )
    parser.add_argument(
        "--pd-render-root",
        default="output/10_大狠劲视觉补图/175_PDFullBaselineFull54Corrected/full54_pointdreamer_full_eval_root/rendered_imgs/google_scanned_objects",
        help="End-to-end POCO PointDreamer-full (175). Only used with --use-pd-full.",
    )
    parser.add_argument("--use-pd-full", action="store_true", help="Replace atlasBake column with end-to-end POCO PointDreamer-full.")
    parser.add_argument("--screen-render-root", default="output/10_大狠劲视觉补图/161_ScreenSplatFull54MipmapOfficial/official_eval_full54_screen_splat_288_bicubic/rendered_imgs/google_scanned_objects")
    parser.add_argument("--pc-render-root", default="output/10_大狠劲视觉补图/166_PCNearestVertexColorFull54/full54_anchorGeom_pcNearestVertex_sub2/rendered_imgs/google_scanned_objects")
    parser.add_argument("--fused-render-root", default="output/10_大狠劲视觉补图/176_VertexFusionGateFull54/full54_vertex_fusion_gate_main/rendered_imgs/google_scanned_objects")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--views", nargs="+", type=int, default=[1, 5, 10])
    args = parser.parse_args()

    features_root = Path(args.features_root)
    alpha_root = Path(args.alpha_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    try:
        glctx = nvdiffrast.torch.RasterizeGLContext(False, device=device)
    except Exception:
        glctx = nvdiffrast.torch.RasterizeCudaContext(device=device)
    cameras, _, _, _ = create_cameras(num_views=20, distance=1.6, res=1024, device=device, distribution="self_defined")

    cmap = cm.get_cmap("viridis")
    for name in args.objects:
        d = np.load(features_root / f"{name}.npz")
        alpha = np.load(alpha_root / f"{name}.npz")["alpha"]
        heat_colors = cmap(np.clip(alpha, 0.0, 1.0))[:, :3].astype(np.float32)

        heat_obj = out_root / "alpha_heat_meshes" / name / "model_normalized.obj"
        write_obj_with_vertex_colors(d["vertices"], d["faces"], heat_colors, heat_obj)
        heat_render_dir = out_root / "alpha_heat_renders" / name
        heat_render_dir.mkdir(parents=True, exist_ok=True)
        render_per_vertex_color_mesh(str(heat_obj), cameras, device, str(heat_render_dir), glctx)

        n_views = len(args.views)
        if args.use_pd_full:
            baseline_title, baseline_root = "PointDreamer full (POCO)", Path(args.pd_render_root) / name
        else:
            baseline_title, baseline_root = "Baseline (PointDreamer)", Path(args.atlas_render_root) / name
        col_defs = [
            ("GT (corrected)", Path(args.gt_render_root) / name),
            (baseline_title, baseline_root),
            ("Screen-Splat 288", Path(args.screen_render_root) / name),
            ("PC expert", Path(args.pc_render_root) / name),
            ("Learned fusion", Path(args.fused_render_root) / name),
            ("alpha(v) heatmap", heat_render_dir),
        ]
        fig, axes = plt.subplots(n_views, len(col_defs), figsize=(len(col_defs) * 3.8, n_views * 4.0))
        if n_views == 1:
            axes = axes[None, :]
        for row, view_idx in enumerate(args.views):
            for col, (title, img_dir) in enumerate(col_defs):
                ax = axes[row, col]
                try:
                    ax.imshow(load_view(img_dir, view_idx))
                except FileNotFoundError:
                    ax.text(0.5, 0.5, "missing", ha="center", va="center")
                if row == 0:
                    ax.set_title(title, fontsize=12)
                if col == 0:
                    ax.set_ylabel(f"view {view_idx:03d}", fontsize=11)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"{name}  (mean alpha={float(alpha.mean()):.3f}; yellow=trust Screen-Splat, purple=trust PC)", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        out_png = out_root / f"{name}_alpha_comparison.png"
        fig.savefig(out_png, dpi=110)
        plt.close(fig)
        print(f"[done] {out_png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
