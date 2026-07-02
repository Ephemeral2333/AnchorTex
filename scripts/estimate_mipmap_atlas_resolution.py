#!/usr/bin/env python3
"""Estimate a no-target mip atlas resolution from mesh UV footprints.

The official GSO path renders 20 self-defined views at 1024 and evaluates at
512. This script rasterizes the mesh UVs with the same camera set and estimates
how many source-atlas texels fall inside one evaluation pixel. It can then
recommend a resized atlas resolution and optionally build an official eval root.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import kaolin as kal
import nvdiffrast.torch as dr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utils.camera_utils import create_cameras


DEFAULT_OBJECTS = [
    "Sushi_Mat",
    "Target_Basket_Medium",
    "Threshold_Textured_Damask_Bath_Towel_Pink",
]


def load_sources_from_summary(summary_path: Path, objects: list[str]) -> dict[str, Path]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    by_name = {row["object"]: row for row in data["per_object"]}
    out: dict[str, Path] = {}
    for name in objects:
        if name not in by_name:
            raise KeyError(f"{name} not found in {summary_path}")
        out[name] = Path(by_name[name]["best_dir"]) / "models"
    return out


def load_sources_from_root(source_root: Path, objects: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for name in objects:
        path = source_root / "meshes" / "google_scanned_objects" / name / "models"
        if not path.exists():
            raise FileNotFoundError(f"Missing models for {name}: {path}")
        out[name] = path
    return out


def quantiles(values: np.ndarray) -> dict[str, float]:
    qs = np.quantile(values, [0.50, 0.75, 0.90, 0.95, 0.99])
    return {
        "footprint_q50": float(qs[0]),
        "footprint_q75": float(qs[1]),
        "footprint_q90": float(qs[2]),
        "footprint_q95": float(qs[3]),
        "footprint_q99": float(qs[4]),
        "footprint_mean": float(values.mean()),
        "footprint_count": int(values.size),
    }


def estimate_footprint(
    mesh_path: Path,
    texture_resolution: int,
    render_res: int,
    metric_res: int,
    device: torch.device,
    glctx,
) -> dict[str, float]:
    mesh = kal.io.obj.import_mesh(str(mesh_path), with_materials=True)
    vertices = mesh.vertices.to(device).float()
    faces = mesh.faces.to(device).long()
    vmin = vertices.min(dim=0)[0]
    vmax = vertices.max(dim=0)[0]
    vertices = (vertices - (vmax + vmin) / 2.0) / (vmax - vmin).max()

    uvs = F.pad(mesh.uvs.unsqueeze(0).to(device).float(), (0, 0, 0, 1))
    face_uvs_idx = mesh.face_uvs_idx.to(device).long().clone()
    face_uvs_idx[face_uvs_idx == -1] = uvs.shape[1] - 1

    cams, _base_dirs, _eyes, _ups = create_cameras(
        num_views=20,
        distance=1.6,
        res=render_res,
        distribution="self_defined",
        device=device,
    )
    pos = torch.zeros((len(cams), vertices.shape[0], 4), device=device)
    for idx, cam in enumerate(cams):
        pos[idx] = F.pad(cam.transform(vertices.unsqueeze(0)), (0, 1), value=1.0).contiguous()
    rast = dr.rasterize(glctx, pos, faces.int(), resolution=[render_res, render_res], grad_db=False)[0]
    hard_mask = rast[..., -1] != 0
    face_idx = (rast[..., -1].long() - 1).contiguous()
    uv_map = dr.interpolate(uvs, rast, face_uvs_idx.int())[0] % 1.0

    scale_to_metric_pixel = float(render_res) / float(metric_res)
    values = []
    # Use same-face finite differences to avoid UV-island seam jumps.
    du_x = uv_map[:, :, 1:] - uv_map[:, :, :-1]
    ok_x = hard_mask[:, :, 1:] & hard_mask[:, :, :-1] & (face_idx[:, :, 1:] == face_idx[:, :, :-1])
    mag_x = torch.linalg.norm(du_x, dim=-1) * float(texture_resolution) * scale_to_metric_pixel
    values.append(mag_x[ok_x].detach().float().cpu().numpy())

    du_y = uv_map[:, 1:, :] - uv_map[:, :-1, :]
    ok_y = hard_mask[:, 1:, :] & hard_mask[:, :-1, :] & (face_idx[:, 1:, :] == face_idx[:, :-1, :])
    mag_y = torch.linalg.norm(du_y, dim=-1) * float(texture_resolution) * scale_to_metric_pixel
    values.append(mag_y[ok_y].detach().float().cpu().numpy())

    merged = np.concatenate([v for v in values if v.size > 0])
    if merged.size == 0:
        raise RuntimeError(f"No valid UV footprint samples for {mesh_path}")
    return quantiles(merged)


def choose_resolution(
    original_resolution: int,
    footprint: float,
    candidate_resolutions: list[int],
    target_footprint: float,
    min_resolution: int,
    max_resolution: int,
) -> int:
    raw = float(original_resolution) * float(target_footprint) / max(float(footprint), 1e-6)
    raw = max(float(min_resolution), min(float(max_resolution), raw))
    return min(candidate_resolutions, key=lambda r: abs(float(r) - raw))


def copy_resized_models(src_models: Path, dst_models: Path, resolution: int) -> None:
    dst_models.mkdir(parents=True, exist_ok=True)
    for name in ["model_normalized.obj", "model_normalized.mtl"]:
        shutil.copy2(src_models / name, dst_models / name)
    image = Image.open(src_models / "model_normalized.png").convert("RGB")
    image.resize((resolution, resolution), Image.Resampling.BICUBIC).save(dst_models / "model_normalized.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--advanced-summary")
    group.add_argument("--source-root")
    parser.add_argument("--objects", nargs="*", default=DEFAULT_OBJECTS)
    parser.add_argument("--out", required=True, help="Output directory for CSV/JSON and optional eval root.")
    parser.add_argument("--build-eval-root", action="store_true")
    parser.add_argument("--render-res", type=int, default=1024)
    parser.add_argument("--metric-res", type=int, default=512)
    parser.add_argument("--footprint-quantile", choices=["q50", "q75", "q90", "q95", "q99", "mean"], default="q90")
    parser.add_argument("--target-footprint", type=float, default=2.70)
    parser.add_argument("--candidate-resolutions", nargs="+", type=int, default=[256, 320, 384, 448, 512, 640, 768, 1024])
    parser.add_argument("--min-resolution", type=int, default=256)
    parser.add_argument("--max-resolution", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("UV-footprint estimation uses nvdiffrast and requires CUDA.")
    glctx = dr.RasterizeCudaContext(device=device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.advanced_summary:
        sources = load_sources_from_summary(Path(args.advanced_summary), args.objects)
    else:
        sources = load_sources_from_root(Path(args.source_root), args.objects)

    rows = []
    key = "footprint_mean" if args.footprint_quantile == "mean" else f"footprint_{args.footprint_quantile}"
    for name, src_models in sources.items():
        tex = Image.open(src_models / "model_normalized.png")
        original_resolution = int(tex.size[0])
        stats = estimate_footprint(
            src_models / "model_normalized.obj",
            original_resolution,
            args.render_res,
            args.metric_res,
            device,
            glctx,
        )
        selected = choose_resolution(
            original_resolution,
            stats[key],
            args.candidate_resolutions,
            args.target_footprint,
            args.min_resolution,
            args.max_resolution,
        )
        row = {
            "object_name": name,
            "source_models": str(src_models),
            "original_resolution": original_resolution,
            "selection_metric": key,
            "target_footprint": args.target_footprint,
            "selected_resolution": selected,
            **stats,
        }
        rows.append(row)
        if args.build_eval_root:
            dst = out_dir / "official_eval_mipSelected" / "meshes" / "google_scanned_objects" / name / "models"
            copy_resized_models(src_models, dst, selected)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    csv_path = out_dir / "mip_selection.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "mip_selection.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
