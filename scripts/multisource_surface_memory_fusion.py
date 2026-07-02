#!/usr/bin/env python3
"""No-target multi-source surface-memory fusion.

This fuses several source-view sets into one atlas.  A typical use is:

- 20 self_defined nearest/c_prior views for official-view coverage;
- 8 fibonacci SCN/hybrid views for better generated details.

Unlike the GT20 oracle, this script only consumes no-target source images.  It
is a fast bridge toward Render-Guided Surface Memory Fusion: different source
sets act as memory proposals and are accepted through geometry/view/conflict
weights before the final atlas is rendered and evaluated.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import nvdiffrast.torch as dr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from demo import save_textured_mesh
from pointdreamer.screen_splat_surface import make_uv_raster_with_faces, nearest_fill
from scripts.benchmark_surface_fusion import load_fixed_inputs
from utils.camera_utils import create_cameras, render_textured_mesh


@dataclass(frozen=True)
class SourceSpec:
    name: str
    view_dir: Path
    view_num: int
    res: int
    camera_distribution: str
    suffix: str
    weight: float
    view_power: float
    flip_y: bool


def parse_source(text: str) -> SourceSpec:
    parts = {}
    for item in text.split(","):
        key, value = item.split("=", 1)
        parts[key.strip()] = value.strip()
    return SourceSpec(
        name=parts["name"],
        view_dir=Path(parts["dir"]),
        view_num=int(parts.get("view_num", 8)),
        res=int(parts.get("res", 256)),
        camera_distribution=parts.get("camera", "fibonacci_sphere"),
        suffix=parts.get("suffix", "inpainted"),
        weight=float(parts.get("weight", 1.0)),
        view_power=float(parts.get("view_power", 1.5)),
        flip_y=parts.get("flip_y", "true").lower() not in {"0", "false", "no"},
    )


def load_source_images(spec: SourceSpec, device: torch.device) -> torch.Tensor:
    images = []
    for view_idx in range(spec.view_num):
        path = spec.view_dir / f"{view_idx}_{spec.suffix}.png"
        if not path.exists() and spec.suffix == "inpainted":
            path = spec.view_dir / f"albedo_{view_idx + 1:03d}.png"
        image = Image.open(path).convert("RGB").resize((spec.res, spec.res), Image.Resampling.BICUBIC)
        images.append(torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1))
    return torch.stack(images).to(device)


def offsets(radius: int) -> list[tuple[int, int]]:
    out = [(0, 0)]
    for d in range(1, radius + 1):
        out.extend([(d, 0), (-d, 0), (0, d), (0, -d), (d, d), (d, -d), (-d, d), (-d, -d)])
    return out


def accumulate_sources(
    source_specs: list[SourceSpec],
    vertices: torch.Tensor,
    faces: torch.Tensor,
    f_normals: torch.Tensor,
    xatlas: dict,
    tex_res: int,
    splat_radius: int,
    min_view_weight: float,
    device: torch.device,
    glctx,
    reference: torch.Tensor | None = None,
    conflict_tau: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    accum = torch.zeros((tex_res, tex_res, 3), device=device)
    counts = torch.zeros((tex_res, tex_res, 1), device=device)
    normals = F.normalize(f_normals.float().to(device), dim=1)
    off = offsets(splat_radius)

    for spec in source_specs:
        images = load_source_images(spec, device)
        cams, base_dirs, _eyes, _ups = create_cameras(
            num_views=spec.view_num,
            distance=1.6,
            res=spec.res,
            distribution=spec.camera_distribution,
            device=device,
        )
        base_dirs = F.normalize(base_dirs.float().to(device), dim=1)
        uv_map, hard_mask, face_idx = make_uv_raster_with_faces(vertices, faces, xatlas, cams, spec.res, glctx)
        for view_idx in range(spec.view_num):
            source_chw = torch.flip(images[view_idx], [1]) if spec.flip_y else images[view_idx]
            source = source_chw.permute(1, 2, 0)
            mask = hard_mask[view_idx]
            uv = uv_map[view_idx][mask] % 1.0
            colors = source[mask]
            x = (uv[:, 0] * (tex_res - 1)).round().long().clamp(0, tex_res - 1)
            y = ((1.0 - uv[:, 1]) * (tex_res - 1)).round().long().clamp(0, tex_res - 1)

            fi = face_idx[view_idx][mask].clamp_min(0)
            w = (normals[fi] @ base_dirs[view_idx]).clamp_min(min_view_weight).pow(spec.view_power).unsqueeze(1)
            w = w * float(spec.weight)
            for dy, dx in off:
                yy = (y + dy).clamp(0, tex_res - 1)
                xx = (x + dx).clamp(0, tex_res - 1)
                ww = w
                if reference is not None and conflict_tau > 0:
                    diff = (colors - reference[yy, xx]).abs().mean(dim=1, keepdim=True)
                    ww = ww * torch.exp(-diff / max(conflict_tau, 1e-6))
                accum.index_put_((yy, xx), colors * ww, accumulate=True)
                counts.index_put_((yy, xx), ww, accumulate=True)

    atlas = accum / counts.clamp_min(1e-6)
    painted = counts[..., 0] > 0
    return atlas, painted


def fuse_sources(
    source_specs: list[SourceSpec],
    fixed,
    tex_res: int,
    splat_radius: int,
    min_view_weight: float,
    conflict_tau: float,
    device: torch.device,
    glctx,
) -> tuple[torch.Tensor, torch.Tensor]:
    _cfg, _coords, _colors, vertices, faces, f_normals, xatlas, _camera_info = fixed
    atlas, painted = accumulate_sources(
        source_specs, vertices, faces, f_normals, xatlas, tex_res, splat_radius, min_view_weight, device, glctx
    )
    if conflict_tau > 0:
        atlas, painted = accumulate_sources(
            source_specs,
            vertices,
            faces,
            f_normals,
            xatlas,
            tex_res,
            splat_radius,
            min_view_weight,
            device,
            glctx,
            reference=atlas,
            conflict_tau=conflict_tau,
        )
    valid = xatlas["mask"][0, :, :, 0].bool().to(device)
    atlas = nearest_fill(atlas, painted, valid)
    return atlas, painted


def render_official(variant_dir: Path, device: torch.device, glctx) -> Path:
    cams, _, _, _ = create_cameras(num_views=20, distance=1.6, res=1024, distribution="self_defined", device=device)
    render_dir = variant_dir / "rendered_official"
    render_textured_mesh(
        str(variant_dir / "models" / "model_normalized.obj"),
        cams,
        device,
        str(render_dir),
        glctx,
        save=True,
        normalize_mesh=True,
        light_dirs=None,
    )
    return render_dir


def render_gt_mae(render_dir: Path, gt_root: Path, cls_id: str, object_name: str) -> float:
    rows = []
    for view_idx in range(20):
        pred = Image.open(render_dir / f"albedo_{view_idx + 1:03d}.png").convert("RGBA")
        gt = Image.open(gt_root / cls_id / object_name / f"albedo_{view_idx + 1:03d}.png").convert("RGB").resize(
            pred.size, Image.Resampling.BICUBIC
        )
        p = np.asarray(pred).astype(np.float32) / 255.0
        g = np.asarray(gt).astype(np.float32) / 255.0
        alpha = p[..., 3] > 0.5
        err = np.abs(p[..., :3] - g).mean(axis=-1)
        rows.append(float(err[alpha].mean()))
    return float(np.mean(rows))


def copy_to_official_eval(variant_dir: Path, official_eval_root: Path, cls_id: str, object_name: str) -> None:
    dst = official_eval_root / "meshes" / cls_id / object_name / "models"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["model_normalized.obj", "model_normalized.mtl", "model_normalized.png"]:
        shutil.copy2(variant_dir / "models" / name, dst / name)


def make_preview(out_dir: Path, rows: list[dict], gt_root: Path, cls_id: str, object_name: str) -> None:
    cols = ["gt"] + [r["variant"] for r in rows[:4]]
    cell = 160
    label_w = 64
    header_h = 30
    canvas = Image.new("RGB", (label_w + len(cols) * cell, header_h + 20 * (cell + 10)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for col, label in enumerate(cols):
        draw.text((label_w + col * cell + 5, 8), label[:22], fill=(0, 0, 0), font=font)
    for view_idx in range(20):
        y = header_h + view_idx * (cell + 10)
        draw.text((8, y + cell // 2), f"v{view_idx + 1:02d}", fill=(0, 0, 0), font=font)
        paths = [gt_root / cls_id / object_name / f"albedo_{view_idx + 1:03d}.png"]
        paths.extend(Path(r["dir"]) / "rendered_official" / f"albedo_{view_idx + 1:03d}.png" for r in rows[:4])
        for col, path in enumerate(paths):
            image = Image.open(path).convert("RGBA")
            bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
            bg.alpha_composite(image)
            canvas.paste(bg.convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC), (label_w + col * cell, y))
    canvas.save(out_dir / "multisource_surface_memory_preview.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--object-name", required=True)
    parser.add_argument("--cls-id", default="google_scanned_objects")
    parser.add_argument("--gt-root", default="datasets/google_scanned_objects/rendered_imgs")
    parser.add_argument("--out", required=True)
    parser.add_argument("--official-eval-root", default="")
    parser.add_argument("--source", action="append", required=True,
                        help="Comma spec: name=...,dir=...,view_num=...,res=...,camera=...,suffix=...,weight=...,view_power=...")
    parser.add_argument("--variant", action="append", default=[],
                        help="Variant as name:w1,w2,...:conflict_tau. Uses the order of --source.")
    parser.add_argument("--tex-res", type=int, default=1024)
    parser.add_argument("--splat-radius", type=int, default=1)
    parser.add_argument("--min-view-weight", type=float, default=0.02)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for nvdiffrast.")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_root = Path(args.gt_root)
    glctx = dr.RasterizeCudaContext(device=device)
    fixed = load_fixed_inputs(Path(args.source_run), device)
    cfg, _coords, _colors, vertices, faces, _f_normals, xatlas, _camera_info = fixed

    base_sources = [parse_source(s) for s in args.source]
    if not args.variant:
        args.variant = [
            "source20_only:1,0:0.04",
            "source8_only:0,1:0.04",
            "mix20_8_equal:1,1:0.04",
            "mix20_8_detail2:1,2:0.04",
            "mix20_8_detail4:1,4:0.04",
            "mix20weak_8detail4:0.5,4:0.04",
        ]

    rows = []
    for variant_text in args.variant:
        variant_name, weights_text, tau_text = variant_text.split(":")
        weights = [float(x) for x in weights_text.split(",")]
        if len(weights) != len(base_sources):
            raise ValueError(f"{variant_text} has {len(weights)} weights for {len(base_sources)} sources")
        conflict_tau = float(tau_text)
        sources = [
            SourceSpec(
                s.name,
                s.view_dir,
                s.view_num,
                s.res,
                s.camera_distribution,
                s.suffix,
                s.weight * weights[idx],
                s.view_power,
                s.flip_y,
            )
            for idx, s in enumerate(base_sources)
            if weights[idx] > 0
        ]
        variant_dir = out_dir / variant_name
        (variant_dir / "models").mkdir(parents=True, exist_ok=True)
        (variant_dir / "others").mkdir(parents=True, exist_ok=True)
        atlas, painted = fuse_sources(
            sources, fixed, args.tex_res, args.splat_radius, args.min_view_weight, conflict_tau, device, glctx
        )
        save_textured_mesh(
            vertices,
            xatlas["uvs"].to(device),
            faces,
            xatlas["mesh_tex_idx"].to(device),
            atlas,
            xatlas["mask"].to(device),
            str(variant_dir),
        )
        render_dir = render_official(variant_dir, device, glctx)
        row = {
            "variant": variant_name,
            "dir": str(variant_dir),
            "sources": ";".join(f"{s.name}:{s.weight}" for s in sources),
            "conflict_tau": conflict_tau,
            "painted_ratio": float(painted.float().mean().item()),
            "render_gt_mae": render_gt_mae(render_dir, gt_root, args.cls_id, args.object_name),
        }
        rows.append(row)
        print(row, flush=True)
        if args.official_eval_root:
            copy_to_official_eval(variant_dir, Path(args.official_eval_root) / variant_name, args.cls_id, args.object_name)

    rows = sorted(rows, key=lambda r: r["render_gt_mae"])
    with (out_dir / "multisource_surface_memory_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    make_preview(out_dir, rows, gt_root, args.cls_id, args.object_name)
    best = rows[0]
    (out_dir / "summary.json").write_text(json.dumps({"best": best, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "experiment_summary.md").write_text(
        "# Multi-Source Surface Memory Fusion\n\n"
        "No-target fusion of multiple source-view sets into one screen-splat atlas.\n\n"
        f"- object: `{args.object_name}`\n"
        f"- source run: `{args.source_run}`\n"
        f"- best: `{best['variant']}` render MAE `{best['render_gt_mae']:.6f}`\n\n"
        "Variants:\n\n"
        + "\n".join(
            f"- `{r['variant']}`: render MAE `{r['render_gt_mae']:.6f}`, painted `{r['painted_ratio']:.6f}`, sources `{r['sources']}`"
            for r in rows
        )
        + "\n\nArtifacts:\n\n- `multisource_surface_memory_metrics.csv`\n- `multisource_surface_memory_preview.png`\n",
        encoding="utf-8",
    )
    print(json.dumps({"best": best, "rows": rows}, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
