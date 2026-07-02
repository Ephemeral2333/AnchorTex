#!/usr/bin/env python3
"""Train an atlas-space neural surface texture aggregator.

The model is trained with target-view screen-splat atlases as offline labels,
but held-out inference only consumes no-target atlas evidence such as baseline,
candidate, c_prior, and conflict-aware Screen-Splat outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import nvdiffrast.torch as dr  # noqa: E402

from demo import save_textured_mesh  # noqa: E402
from pointdreamer.screen_splat_surface import make_uv_raster_with_faces, screen_splat_fuse  # noqa: E402
from scripts.benchmark_surface_fusion import load_fixed_inputs, render_mesh_views  # noqa: E402
from scripts.multiview_screen_splat_fusion import metric_against_eval_views  # noqa: E402
from scripts.screen_splat_texture_bake import load_views  # noqa: E402
from utils.camera_utils import create_cameras  # noqa: E402


NON_TAG_OBJECTS = [
    "Sushi_Mat",
    "Target_Basket_Medium",
    "Threshold_Textured_Damask_Bath_Towel_Pink",
]


@dataclass
class ObjectSpec:
    name: str
    fusion_dir: Path
    source_run: Path
    views_dir: Path
    standard_dir: Path
    conflict_dir: Path
    best_dir: Path
    target_dir: Path
    avg_dir: Path


@dataclass
class AtlasExample:
    spec: ObjectSpec
    features: torch.Tensor
    anchor: torch.Tensor
    target: torch.Tensor
    valid: torch.Tensor
    feature_names: list[str]


def load_rgb(path: Path, size: int | None = None) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    if size is not None and image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def load_valid_mask(source_run: Path, size: int | None = None) -> torch.Tensor:
    xatlas_files = sorted((source_run / "geo").glob("xatlas_*.pth"))
    if not xatlas_files:
        raise FileNotFoundError(f"Missing xatlas mask under {source_run / 'geo'}")
    xatlas = torch.load(xatlas_files[-1], map_location="cpu")
    mask = xatlas["mask"]
    if mask.dim() == 4:
        mask = mask[0, :, :, 0]
    elif mask.dim() == 3:
        mask = mask[0]
    mask = mask.float()[None]
    if size is not None and mask.shape[-1] != size:
        mask = F.interpolate(mask[None], size=(size, size), mode="nearest")[0]
    return (mask > 0.5).float()


def image_grad(rgb: torch.Tensor) -> torch.Tensor:
    gray = rgb.mean(dim=0, keepdim=True)
    gx = F.pad((gray[:, :, 1:] - gray[:, :, :-1]).abs(), (0, 1, 0, 0))
    gy = F.pad((gray[:, 1:, :] - gray[:, :-1, :]).abs(), (0, 0, 0, 1))
    grad = gx + gy
    scale = grad.flatten().quantile(0.90).clamp_min(1e-4)
    return (grad / scale).clamp(0.0, 2.0) / 2.0


def gradient_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_l1(image_grad_batch(pred), image_grad_batch(target), mask)


def image_grad_batch(rgb: torch.Tensor) -> torch.Tensor:
    gray = rgb.mean(dim=1, keepdim=True)
    gx = F.pad((gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs(), (0, 1, 0, 0))
    gy = F.pad((gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs(), (0, 0, 0, 1))
    return gx + gy


def masked_l1(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 3:
        mask = mask[:, None]
    return ((a - b).abs() * mask).sum() / (mask.sum() * a.shape[1]).clamp_min(1.0)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 3:
        mask = mask[:, None]
    return (x * mask).sum() / (mask.sum() * x.shape[1]).clamp_min(1.0)


class ResBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class NeuralAtlasAggregator(nn.Module):
    def __init__(self, in_channels: int, width: int, max_delta: float) -> None:
        super().__init__()
        self.max_delta = float(max_delta)
        self.stem = nn.Conv2d(in_channels, width, 3, padding=1)
        self.body = nn.Sequential(ResBlock(width), ResBlock(width), ResBlock(width), ResBlock(width))
        self.residual_head = nn.Conv2d(width, 3, 1)
        self.gate_head = nn.Conv2d(width, 1, 1)

    def forward(self, features: torch.Tensor, anchor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body(self.stem(features))
        residual = torch.tanh(self.residual_head(h)) * self.max_delta
        gate = torch.sigmoid(self.gate_head(h))
        pred = (anchor + gate * residual).clamp(0.0, 1.0)
        return pred, gate, residual


def read_specs(summary_path: Path, object_names: list[str]) -> dict[str, ObjectSpec]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    by_name = {row["object"]: row for row in data["per_object"]}
    root78 = Path("output/10_大狠劲视觉补图/78_ScreenSplatFusion_MultiObject")
    root80 = summary_path.parent
    specs: dict[str, ObjectSpec] = {}
    for name in object_names:
        if name not in by_name:
            raise KeyError(f"{name} not found in {summary_path}")
        row = by_name[name]
        fusion_dir = root80 / f"fusion_{name}"
        source_run = root78 / "source_runs" / f"{name}_screen_splat_baseline_recon"
        standard_dir = Path(row["standard_dir"])
        conflict_dir = Path(row["conflict_dir"])
        best_dir = Path(row["best_dir"])
        specs[name] = ObjectSpec(
            name=name,
            fusion_dir=fusion_dir,
            source_run=source_run,
            views_dir=Path(row["views_dir"]),
            standard_dir=standard_dir,
            conflict_dir=conflict_dir,
            best_dir=best_dir,
            target_dir=fusion_dir / "screenSplat_target_weighted",
            avg_dir=fusion_dir / "screenSplat_inpainted_avg",
        )
    return specs


def copy_models(src_models: Path, dst_models: Path) -> None:
    dst_models.mkdir(parents=True, exist_ok=True)
    for name in ["model_normalized.obj", "model_normalized.mtl", "model_normalized.png"]:
        shutil.copy2(src_models / name, dst_models / name)


def build_splat_evidence(spec: ObjectSpec, suffix: str, out_dir: Path, device: torch.device, glctx, conflict_tau: float) -> Path:
    variant_dir = out_dir / "evidence" / spec.name / f"screenSplat_{suffix}_weighted"
    atlas_path = variant_dir / "models" / "model_normalized.png"
    if atlas_path.exists():
        return variant_dir
    fixed = load_fixed_inputs(spec.source_run, device)
    cfg, _coords, _colors, vertices, faces, f_normals, xatlas, _camera_info = fixed
    cams, base_dirs, _eyes, _ups = create_cameras(cfg.view_num, 1.6, cfg.cam_res, cfg.camera_distribution, device)
    uv_map, hard_mask, face_idx = make_uv_raster_with_faces(vertices, faces, xatlas, cams, cfg.res, glctx)
    view_dir = spec.views_dir
    if not (view_dir / f"0_{suffix}.png").exists():
        alt = Path("output/10_大狠劲视觉补图/133_RichResidualCandidates104_Full54") / spec.name / "views"
        if not (alt / f"0_{suffix}.png").exists():
            raise FileNotFoundError(f"Missing {suffix} views in {view_dir} and {alt}")
        view_dir = alt
    images = load_views(view_dir, suffix, cfg.view_num, cfg.res, device)
    atlas, _painted = screen_splat_fuse(
        images,
        vertices,
        faces,
        f_normals,
        xatlas,
        cams,
        base_dirs,
        cfg.res,
        cfg.xatlas_texture_res,
        glctx,
        splat_radius=1,
        conflict_tau=conflict_tau,
        uv_map=uv_map,
        hard_mask=hard_mask,
        face_idx=face_idx,
    )
    (variant_dir / "models").mkdir(parents=True, exist_ok=True)
    (variant_dir / "others").mkdir(parents=True, exist_ok=True)
    save_textured_mesh(
        vertices,
        xatlas["uvs"].to(device),
        faces,
        xatlas["mesh_tex_idx"].to(device),
        atlas,
        xatlas["mask"].to(device),
        str(variant_dir),
    )
    return variant_dir


def make_example(
    spec: ObjectSpec,
    out_dir: Path,
    device: torch.device,
    glctx,
    train_res: int | None,
    evidence_conflict_tau: float,
) -> AtlasExample:
    base_dir = build_splat_evidence(spec, "base", out_dir, device, glctx, evidence_conflict_tau)
    cprior_dir = build_splat_evidence(spec, "c_prior", out_dir, device, glctx, evidence_conflict_tau)

    atlas_sources = [
        ("anchor_best", spec.best_dir),
        ("standard_weighted", spec.standard_dir),
        ("conflict004", spec.conflict_dir),
        ("avg", spec.avg_dir),
        ("base", base_dir),
        ("c_prior", cprior_dir),
    ]
    images = {name: load_rgb(path / "models" / "model_normalized.png", train_res) for name, path in atlas_sources}
    target = load_rgb(spec.target_dir / "models" / "model_normalized.png", train_res)
    valid = load_valid_mask(spec.source_run, train_res)
    anchor = images["anchor_best"]

    feature_tensors: list[torch.Tensor] = []
    feature_names: list[str] = []
    for name, tensor in images.items():
        feature_tensors.append(tensor)
        feature_names.extend([f"{name}_r", f"{name}_g", f"{name}_b"])
    derived = [
        ("anchor_minus_cprior", anchor - images["c_prior"]),
        ("anchor_abs_cprior", (anchor - images["c_prior"]).abs()),
        ("conflict_minus_standard", images["conflict004"] - images["standard_weighted"]),
        ("conflict_abs_standard", (images["conflict004"] - images["standard_weighted"]).abs()),
        ("anchor_grad", image_grad(anchor)),
        ("conflict_grad", image_grad(images["conflict004"])),
        ("cprior_grad", image_grad(images["c_prior"])),
        ("valid", valid),
    ]
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, anchor.shape[1]),
        torch.linspace(-1.0, 1.0, anchor.shape[2]),
        indexing="ij",
    )
    derived.extend([("uv_x", xx[None]), ("uv_y", yy[None])])
    for name, tensor in derived:
        feature_tensors.append(tensor)
        feature_names.extend([name] if tensor.shape[0] == 1 else [f"{name}_{i}" for i in range(tensor.shape[0])])
    features = torch.cat(feature_tensors, dim=0).float()
    return AtlasExample(spec=spec, features=features, anchor=anchor.float(), target=target.float(), valid=valid.float(), feature_names=feature_names)


def sample_patch(example: AtlasExample, patch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, h, w = example.features.shape
    for _ in range(64):
        y = random.randint(0, h - patch)
        x = random.randint(0, w - patch)
        valid = example.valid[:, y : y + patch, x : x + patch]
        if float(valid.mean()) > 0.05:
            break
    return (
        example.features[:, y : y + patch, x : x + patch],
        example.anchor[:, y : y + patch, x : x + patch],
        example.target[:, y : y + patch, x : x + patch],
        example.valid[:, y : y + patch, x : x + patch],
    )


def train_one_loo(
    eval_name: str,
    examples: dict[str, AtlasExample],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    glctx,
) -> dict:
    train_examples = [ex for name, ex in examples.items() if name != eval_name]
    eval_example = examples[eval_name]
    loo_dir = out_dir / f"loo_{eval_name}"
    loo_dir.mkdir(parents=True, exist_ok=True)
    model = NeuralAtlasAggregator(examples[eval_name].features.shape[0], args.width, args.max_delta).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    log_rows = []
    for step in range(1, args.steps + 1):
        feats, anchors, targets, masks = [], [], [], []
        for _ in range(args.batch_size):
            ex = random.choice(train_examples)
            f, a, t, m = sample_patch(ex, args.patch)
            feats.append(f)
            anchors.append(a)
            targets.append(t)
            masks.append(m)
        features = torch.stack(feats).to(device)
        anchor = torch.stack(anchors).to(device)
        target = torch.stack(targets).to(device)
        mask = torch.stack(masks).to(device)
        pred, gate, residual = model(features, anchor)
        anchor_err = (anchor - target).abs()
        pred_err = (pred - target).abs()
        l1 = masked_l1(pred, target, mask)
        no_worse = masked_mean((pred_err - anchor_err + args.no_worse_margin).clamp_min(0.0), mask)
        grad = gradient_l1(pred, target, mask)
        gate_reg = masked_mean(gate, mask)
        residual_reg = masked_mean(residual.abs(), mask)
        loss = (
            l1
            + args.no_worse_weight * no_worse
            + args.grad_weight * grad
            + args.gate_weight * gate_reg
            + args.residual_weight * residual_reg
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.log_every == 0 or step == 1:
            row = {
                "step": step,
                "loss": float(loss.item()),
                "l1": float(l1.item()),
                "no_worse": float(no_worse.item()),
                "grad": float(grad.item()),
                "gate": float(gate_reg.item()),
                "residual": float(residual_reg.item()),
            }
            log_rows.append(row)
            print({"loo": eval_name, **row}, flush=True)
    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "eval_name": eval_name,
            "feature_names": eval_example.feature_names,
        },
        loo_dir / "checkpoint.pt",
    )
    with (loo_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)

    model.eval()
    with torch.no_grad():
        features = eval_example.features[None].to(device)
        anchor = eval_example.anchor[None].to(device)
        target = eval_example.target[None].to(device)
        mask = eval_example.valid[None].to(device)
        pred, gate, residual = model(features, anchor)
        metrics = {
            "object_name": eval_name,
            "atlas_anchor_l1": float(masked_l1(anchor, target, mask).item()),
            "atlas_neural_l1": float(masked_l1(pred, target, mask).item()),
            "atlas_delta": float((masked_l1(pred, target, mask) - masked_l1(anchor, target, mask)).item()),
            "gate_valid_mean": float(masked_mean(gate, mask).item()),
            "residual_valid_mean": float(masked_mean(residual.abs(), mask).item()),
        }
    variant_dir = loo_dir / "neuralAggregator"
    copy_models(eval_example.spec.best_dir / "models", variant_dir / "models")
    Image.fromarray((pred[0].permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255.0 + 0.5).astype(np.uint8)).save(
        variant_dir / "models" / "model_normalized.png"
    )
    Image.fromarray((gate[0, 0].cpu().numpy().clip(0, 1) * 255.0 + 0.5).astype(np.uint8), mode="L").save(
        variant_dir / "neural_gate.png"
    )
    Image.fromarray((residual[0].abs().mean(dim=0).cpu().numpy().clip(0, args.max_delta) / args.max_delta * 255.0 + 0.5).astype(np.uint8), mode="L").save(
        variant_dir / "neural_residual_mag.png"
    )

    fixed = load_fixed_inputs(eval_example.spec.source_run, device)
    cfg = fixed[0]
    anchor_proxy = metric_against_eval_views(eval_example.spec.best_dir, eval_example.spec.views_dir, cfg, device, glctx)
    for key, value in anchor_proxy.items():
        if key not in {"variant", "dir"}:
            metrics[f"anchor_proxy_{key}"] = value
    render_mesh_views(variant_dir / "models", variant_dir / "rendered_albedo", cfg.view_num, cfg.camera_distribution, device, glctx)
    proxy = metric_against_eval_views(variant_dir, eval_example.spec.views_dir, cfg, device, glctx)
    for key, value in proxy.items():
        if key not in {"variant", "dir"}:
            metrics[f"proxy_{key}"] = value
    metrics["proxy_unknown_delta"] = metrics["proxy_render_target_mae_unknownmask"] - metrics["anchor_proxy_render_target_mae_unknownmask"]
    metrics["proxy_obj_delta"] = metrics["proxy_render_target_mae_obj"] - metrics["anchor_proxy_render_target_mae_obj"]
    make_preview(loo_dir, eval_example, variant_dir)
    (loo_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print({"eval": metrics}, flush=True)
    return metrics


def make_preview(loo_dir: Path, example: AtlasExample, variant_dir: Path) -> None:
    atlas_paths = [
        ("anchor", example.spec.best_dir / "models" / "model_normalized.png"),
        ("neural", variant_dir / "models" / "model_normalized.png"),
        ("target label", example.spec.target_dir / "models" / "model_normalized.png"),
        ("gate", variant_dir / "neural_gate.png"),
        ("residual", variant_dir / "neural_residual_mag.png"),
    ]
    w = 220
    h = 250
    canvas = Image.new("RGB", (w * len(atlas_paths), h), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for i, (label, path) in enumerate(atlas_paths):
        draw.text((i * w + 8, 8), label, fill=(0, 0, 0), font=font)
        image = Image.open(path).convert("RGB").resize((w, w), Image.Resampling.BICUBIC)
        canvas.paste(image, (i * w, 30))
    canvas.save(loo_dir / "atlas_preview.png")


def build_official_root(metrics: list[dict], out_dir: Path) -> Path:
    root = out_dir / "official_eval_3nonTag_neuralAggregator"
    for row in metrics:
        name = row["object_name"]
        src = out_dir / f"loo_{name}" / "neuralAggregator" / "models"
        dst = root / "meshes" / "google_scanned_objects" / name / "models"
        copy_models(src, dst)
    return root


def write_summary(out_dir: Path, metrics: list[dict], args: argparse.Namespace, official_root: Path) -> None:
    if metrics:
        with (out_dir / "loo_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
            writer.writeheader()
            writer.writerows(metrics)
    summary = {
        "objects": [m["object_name"] for m in metrics],
        "mean_atlas_anchor_l1": float(np.mean([m["atlas_anchor_l1"] for m in metrics])),
        "mean_atlas_neural_l1": float(np.mean([m["atlas_neural_l1"] for m in metrics])),
        "mean_atlas_delta": float(np.mean([m["atlas_delta"] for m in metrics])),
        "mean_anchor_proxy_unknown": float(np.mean([m["anchor_proxy_render_target_mae_unknownmask"] for m in metrics])),
        "mean_proxy_unknown": float(np.mean([m["proxy_render_target_mae_unknownmask"] for m in metrics])),
        "mean_proxy_unknown_delta": float(np.mean([m["proxy_unknown_delta"] for m in metrics])),
        "mean_anchor_proxy_obj": float(np.mean([m["anchor_proxy_render_target_mae_obj"] for m in metrics])),
        "mean_proxy_obj": float(np.mean([m["proxy_render_target_mae_obj"] for m in metrics])),
        "mean_proxy_obj_delta": float(np.mean([m["proxy_obj_delta"] for m in metrics])),
        "official_root": str(official_root),
        "args": vars(args),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# 158 Neural Surface Texture Aggregator LOO3",
        "",
        "目标：用 atlas-space neural aggregator 替换手工 Screen-Splat source aggregation。训练标签来自 target-view screen-splat oracle atlas；held-out 推理不读取 target / official GT。",
        "",
        "## Proxy Results",
        "",
        "| object | atlas anchor | atlas neural | atlas delta | anchor proxy unk | neural proxy unk | proxy delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics:
        lines.append(
            f"| {m['object_name']} | {m['atlas_anchor_l1']:.6f} | {m['atlas_neural_l1']:.6f} | "
            f"{m['atlas_delta']:.6f} | {m['anchor_proxy_render_target_mae_unknownmask']:.6f} | "
            f"{m['proxy_render_target_mae_unknownmask']:.6f} | {m['proxy_unknown_delta']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            f"- Official eval root: `{official_root}`",
            "- 这个目录只是 neural aggregator 的 LOO 实验产物；是否算突破必须看 official 3 non-Tag / full54 指标。",
        ]
    )
    (out_dir / "experiment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-json", default="output/10_大狠劲视觉补图/80_ScreenSplatAdvancedVariants/advanced_splat_summary.json")
    parser.add_argument("--out", default="output/10_大狠劲视觉补图/158_NeuralSurfaceTextureAggregator_LOO3")
    parser.add_argument("--objects", nargs="*", default=NON_TAG_OBJECTS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-res", type=int, default=512)
    parser.add_argument("--evidence-conflict-tau", type=float, default=0.04)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch", type=int, default=128)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-delta", type=float, default=0.18)
    parser.add_argument("--no-worse-weight", type=float, default=0.8)
    parser.add_argument("--no-worse-margin", type=float, default=0.0)
    parser.add_argument("--grad-weight", type=float, default=0.15)
    parser.add_argument("--gate-weight", type=float, default=0.002)
    parser.add_argument("--residual-weight", type=float, default=0.001)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Neural atlas aggregation uses nvdiffrast evidence generation and requires CUDA.")
    glctx = dr.RasterizeCudaContext(device=device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = read_specs(Path(args.summary_json), args.objects)
    examples = {
        name: make_example(spec, out_dir, device, glctx, args.train_res, args.evidence_conflict_tau)
        for name, spec in specs.items()
    }
    feature_names = next(iter(examples.values())).feature_names
    (out_dir / "feature_names.json").write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    metrics = [train_one_loo(name, examples, args, out_dir, device, glctx) for name in args.objects]
    official_root = build_official_root(metrics, out_dir)
    write_summary(out_dir, metrics, args, official_root)
    print(json.dumps({"official_root": str(official_root), "metrics": metrics}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
