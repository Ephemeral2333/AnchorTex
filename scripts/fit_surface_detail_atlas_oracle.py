#!/usr/bin/env python3
"""Fit a GT-supervised atlas oracle to diagnose the P0 reconstruction ceiling.

This is NOT a deployable reconstruction method or an innovation result. It
optimizes individual atlas texels directly against training-camera ground truth
on one fixed reconstructed mesh. Held-out cameras are evaluated only after the
fixed training budget finishes. Their labels never enter optimization or model
selection. A successful oracle shows capacity/supervision headroom; a failed
finite optimization does not prove a mathematical geometry-limited ceiling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_surface_detail import (
    ObjectData, evaluate, gradient, json_write, masked_l1,
    perceptual_crop, rgb_image,
)


DIAGNOSTIC = "GT_supervised_direct_atlas_oracle_not_deployable_not_generalization"


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relabel_evaluation(directory: Path) -> None:
    """Make the GT-dependent nature visible in the reused evaluator artifacts."""
    metrics_path = directory / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["diagnostic"] = DIAGNOSTIC
    metrics["use"] = "Diagnostic only: atlas parameters are fitted to this object's GT images."
    json_write(metrics_path, metrics)
    comparison = Image.open(directory / "comparison.png").convert("RGB")
    draw = ImageDraw.Draw(comparison)
    draw.rectangle((0, 0, comparison.width, 69), fill=(255, 235, 210))
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    draw.text((12, 8), "GT-SUPERVISED ATLAS ORACLE: diagnostic only; NOT a deployable method", fill=(80, 35, 0), font=font)
    for index, label in enumerate(("GT reference", "195 baseline (same sampling)", "GT-fitted atlas (oracle)")):
        draw.text((index * 420 + 12, 40), label, fill=(80, 35, 0), font=font)
    comparison.save(directory / "comparison.png")


def aggregate(rows, train_views):
    summaries = {}
    for role, selected in (
        ("training_cameras", [row for row in rows if row["view"] in train_views]),
        ("heldout_cameras_same_training_object", [row for row in rows if row["view"] not in train_views]),
    ):
        if not selected:
            continue
        baseline = float(np.mean([row["baseline_mae"] for row in selected]))
        restored = float(np.mean([row["restored_mae"] for row in selected]))
        summaries[role] = {
            "views": [row["view"] for row in selected],
            "baseline_mean_mae": baseline,
            "oracle_mean_mae": restored,
            "relative_mae_improvement": (baseline - restored) / max(baseline, 1e-12),
            "baseline_mean_lpips_crop": float(np.mean([row["baseline_lpips_crop"] for row in selected])),
            "oracle_mean_lpips_crop": float(np.mean([row["restored_lpips_crop"] for row in selected])),
        }
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/surface_detail_v1_p0")
    parser.add_argument("--object", default="Crosley_Alarm_Clock_Vintage_Metal")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--residual-max", type=float, choices=(0.25, 0.5), default=0.25)
    parser.add_argument("--train-views", type=int, nargs="+", default=[0, 4, 9, 14])
    parser.add_argument("--heldout-views", type=int, nargs="+", default=[2, 5])
    parser.add_argument("--render-size", type=int, default=512)
    parser.add_argument("--point-weight", type=float, default=0.2)
    parser.add_argument("--lpips-weight", type=float, default=0.1)
    parser.add_argument("--gradient-weight", type=float, default=0.1)
    parser.add_argument("--residual-weight", type=float, default=1e-4)
    parser.add_argument("--point-distance", type=float, default=0.02)
    parser.add_argument("--depth-tolerance", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    args = parser.parse_args()
    if args.steps < 1 or args.lr <= 0 or args.render_size < 32:
        parser.error("steps and learning rate must be positive; render size must be >= 32")
    if min(args.log_every, args.checkpoint_every) < 1:
        parser.error("logging/checkpoint intervals must be positive")
    if len(set(args.train_views)) != len(args.train_views) or len(set(args.heldout_views)) != len(args.heldout_views):
        parser.error("Camera lists must not contain duplicate IDs")
    if set(args.train_views) & set(args.heldout_views):
        parser.error("Training and held-out camera IDs must be disjoint")
    if min(args.point_weight, args.lpips_weight, args.gradient_weight, args.residual_weight) < 0:
        parser.error("Loss coefficients cannot be negative")
    args.eval_views = list(args.train_views) + list(args.heldout_views)
    # ObjectData's patch metadata is reused for geometry QA/coverage only. The
    # optimizer below directly updates atlas texels and never calls its CNN path.
    args.crop = 256
    args.patches_per_view = 12
    args.sources = 4
    args.amp = False
    object_path = args.dataset / args.object
    manifest_path = object_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("split") == "test":
        parser.error("GT oracle fitting is restricted to development/training objects")
    for view in args.eval_views:
        for directory in ("geometry_cache", "labels_train"):
            required = object_path / directory / f"view_{view:03d}.pt"
            if not required.is_file():
                parser.error(f"Required camera cache is missing: {required}")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a new output directory to preserve earlier diagnostic evidence")
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    data = ObjectData(object_path, args, torch.device("cuda"))
    for view in args.train_views:
        label = data.labels[view]
        if not label.get("accepted", True):
            raise RuntimeError(f"Training camera {view} failed the exporter correspondence gate")
        if min(label["target"].shape[-2:]) < args.render_size:
            raise RuntimeError("Native GT is smaller than the render size; label upsampling is forbidden")
    import lpips

    loss_fn = lpips.LPIPS(net="vgg").to(data.device).eval()
    for parameter in loss_fn.parameters():
        parameter.requires_grad_(False)
    # Direct parameter projection avoids saturating tanh gradients. Pixels stay
    # within both the chosen residual bound and RGB [0, 1] after each update.
    delta = torch.nn.Parameter(torch.zeros_like(data.base))
    optimizer = torch.optim.Adam([delta], lr=args.lr, betas=(0.9, 0.99))
    lower = torch.maximum(torch.full_like(data.base, -args.residual_max), -data.base)
    upper = torch.minimum(torch.full_like(data.base, args.residual_max), 1.0 - data.base)
    valid = data.valid.to(data.base.dtype)
    approximate_visible = torch.zeros_like(data.valid).flatten()
    for view in args.train_views:
        approximate_visible[data.maps[view][0]] = True
    approximate_visible = approximate_visible.reshape_as(data.valid)
    native_target_resolutions = {str(view): list(data.labels[view]["target"].shape[-2:]) for view in args.train_views}
    resolved = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    resolved.update(
        diagnostic=DIAGNOSTIC,
        training_objects=[args.object],
        parameterization="one independent FP32 residual per RGB atlas texel; projected Adam",
        trainable_parameters=delta.numel(),
        atlas_resolution=list(data.base.shape[-2:]),
        native_training_target_resolutions=native_target_resolutions,
        optimization_support="all valid atlas texels; invalid UV area remains exactly baseline",
        training_renders_per_step=1,
        training_camera_schedule="shuffled complete cycles; held-out cameras excluded",
        checkpoint_selection="last fixed-budget step; no held-out-camera model selection",
        geometry_and_point_correspondence="ObjectData shared with P0 CNN diagnostic",
        rendering="native-resolution texture sampling then area downsampling, shared with P0 CNN",
        comparison_limits=[
            "Uses object-specific GT supervision and independent per-texel parameters.",
            "Oracle optimizes all valid texels; CNN predicts a finite set of surface patches.",
            "No claim of novelty, deployability, unseen-object performance, or a proven upper bound.",
        ],
        dataset_manifest_sha256=file_sha(manifest_path),
        script_sha256=file_sha(Path(__file__)),
        shared_trainer_sha256=file_sha(ROOT / "scripts/train_surface_detail.py"),
        gpu=torch.cuda.get_device_name(0),
    )
    json_write(args.out / "resolved_run.json", resolved)
    print(json.dumps({"event": "ready", "diagnostic": DIAGNOSTIC, "parameters": delta.numel(), "load_seconds": time.time() - started}), flush=True)
    cycle = []
    timings = []
    with (args.out / "train_log.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            if not cycle:
                cycle = list(args.train_views)
                random.shuffle(cycle)
            view = cycle.pop()
            torch.cuda.synchronize()
            step_start = time.time()
            atlas = data.base + delta * valid
            prediction = data.render(atlas, view)
            r = data.render_data[view]
            rgb_loss = masked_l1(prediction, r["target"], r["valid"])
            grad_loss = masked_l1(gradient(prediction[None]), gradient(r["target"][None]), r["valid"][None])
            perceptual = perceptual_crop(loss_fn, prediction, r["target"], r["valid"])
            point_loss = data.point_loss(atlas)
            residual_loss = (delta.abs() * valid).sum() / (3 * valid.sum()).clamp_min(1)
            loss = rgb_loss + args.gradient_weight * grad_loss + args.lpips_weight * perceptual + args.point_weight * point_loss + args.residual_weight * residual_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite oracle objective at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if step == 1:
                if delta.grad is None or not torch.isfinite(delta.grad).all() or delta.grad.abs().sum() <= 0:
                    raise RuntimeError("Oracle atlas received no finite nonzero supervision gradient")
                json_write(args.out / "gradient_qa.json", {
                    "step": step, "camera": view,
                    "gradient_abs_sum": float(delta.grad.abs().sum()),
                    "nonzero_gradient_texel_fraction": float((delta.grad.abs().sum(0) > 0).float().sum() / valid.sum()),
                    "invalid_area_gradient_abs_sum": float((delta.grad.abs() * (1 - valid)).sum()),
                })
            torch.nn.utils.clip_grad_norm_([delta], 1.0)
            optimizer.step()
            with torch.no_grad():
                delta.copy_(torch.maximum(torch.minimum(delta, upper), lower) * valid)
            torch.cuda.synchronize()
            timings.append(time.time() - step_start)
            row = {
                "step": step, "training_camera": view, "loss": float(loss.detach()),
                "render_l1": float(rgb_loss.detach()), "lpips": float(perceptual.detach()),
                "render_gradient": float(grad_loss.detach()), "point_mae": float(point_loss.detach()),
                "residual_l1": float(residual_loss.detach()), "seconds": timings[-1],
            }
            log.write(json.dumps(row) + "\n")
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                log.flush()
                print(json.dumps(row), flush=True)
            if step % args.checkpoint_every == 0 or step == args.steps:
                torch.save({
                    "diagnostic": DIAGNOSTIC, "step": step, "delta": delta.detach().cpu(),
                    "training_objects": [args.object], "train_views": args.train_views,
                    "heldout_views": args.heldout_views, "seed": args.seed,
                    "residual_max": args.residual_max,
                }, args.out / "oracle_checkpoint_latest.pt")
    atlas = (data.base + delta.detach() * valid).clamp(0, 1)
    if not torch.equal(atlas[:, ~data.valid[0]], data.base[:, ~data.valid[0]]):
        raise RuntimeError("Oracle changed invalid UV texels")
    rgb_image(atlas).save(args.out / "oracle_atlas.png")
    rgb_image(data.base).save(args.out / "baseline_atlas.png")
    rgb_image(approximate_visible.float().expand(3, -1, -1)).save(args.out / "training_camera_approximate_coverage.png")
    rows = evaluate(data, atlas, data.valid, args.out / "evaluation", loss_fn, args)
    relabel_evaluation(args.out / "evaluation")
    source_obj = Path(manifest["input_fingerprints"]["geometry"]["path"])
    if not source_obj.is_absolute():
        source_obj = ROOT / source_obj
    mesh_directory = args.out / "models"
    mesh_directory.mkdir()
    for extension in (".obj", ".mtl"):
        source_file = source_obj.with_suffix(extension)
        shutil.copy2(source_file, mesh_directory / source_file.name)
    rgb_image(atlas).save(mesh_directory / source_obj.with_suffix(".png").name)
    result = {
        "diagnostic": DIAGNOSTIC, "object": args.object,
        "elapsed_seconds": time.time() - started,
        "mean_step_seconds_after_warmup": float(np.mean(timings[min(20, len(timings) - 1):])),
        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "aggregates": aggregate(rows, args.train_views), "views": rows,
        "optimization_domain_valid_texel_fraction": float(data.valid.float().mean()),
        "approximate_training_camera_coverage_of_valid_atlas": float((approximate_visible & data.valid).sum() / data.valid.sum()),
        "changed_valid_texel_fraction_over_one_rgb_level": float(((delta.detach().abs().amax(0) > 1 / 255) & data.valid[0]).sum() / data.valid.sum()),
        "mesh": str(mesh_directory / source_obj.name),
        "comparison": str(args.out / "evaluation/comparison.png"),
        "interpretation": "GT-fitted per-object diagnostic only. Success indicates recovery headroom; failure at this finite budget is not a proven ceiling.",
    }
    json_write(args.out / "result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
