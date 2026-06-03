#!/usr/bin/env python3
"""Batch Surface-ControlNet view inference with one model load."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.infer_surface_controlnet_views import (  # noqa: E402
    build_preview,
    infer_one,
    make_controlnet,
    mask_to_pil,
    tensor_to_pil,
)
from scripts.train_surface_controlnet import (  # noqa: E402
    CONDITION_CHANNELS,
    SurfaceControlNetDataset,
    masked_l1,
)


def list_names(data_root: Path) -> list[str]:
    return sorted(p.name.removesuffix("_training_buffers") for p in data_root.glob("*_training_buffers"))


@torch.no_grad()
def infer_name(name: str, args, vae, unet, controlnet, scheduler, text_embed, device, dtype) -> dict:
    out_dir = Path(args.out_root) / name
    views_dir = out_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    dataset = SurfaceControlNetDataset(
        Path(args.data_root),
        res=args.res,
        names=[name],
        mask_mode=args.mask_mode,
        condition_mode=args.condition_mode,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No samples found for {name}")

    rows = []
    metrics = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        inferred = infer_one(item, vae, unet, controlnet, scheduler, text_embed, device, dtype, args).cpu()
        c_prior = item["image"].float()
        target = item["target"].float()
        mask = item["mask"].float()
        fg = item["fg"].float()
        error = (inferred - target).abs().amax(dim=0, keepdim=True).repeat(3, 1, 1) * 2.0 - 1.0

        view_idx = int(item["view_idx"])
        tensor_to_pil(inferred, args.res).resize((256, 256), Image.Resampling.BICUBIC).save(views_dir / f"{view_idx}_inpainted.png")
        tensor_to_pil(c_prior, args.res).resize((256, 256), Image.Resampling.BICUBIC).save(views_dir / f"{view_idx}_c_prior.png")
        tensor_to_pil(target, args.res).resize((256, 256), Image.Resampling.BICUBIC).save(views_dir / f"{view_idx}_target.png")
        mask_to_pil(mask, args.res).resize((256, 256), Image.Resampling.NEAREST).save(views_dir / f"{view_idx}_mask.png")

        metrics.append(
            {
                "object_name": name,
                "view_idx": view_idx,
                "mae_cprior_unknown": float(masked_l1(c_prior.unsqueeze(0), target.unsqueeze(0), mask.unsqueeze(0)).item()),
                "mae_inferred_unknown": float(masked_l1(inferred.unsqueeze(0), target.unsqueeze(0), mask.unsqueeze(0)).item()),
                "mae_cprior_fg": float(masked_l1(c_prior.unsqueeze(0), target.unsqueeze(0), fg.unsqueeze(0)).item()),
                "mae_inferred_fg": float(masked_l1(inferred.unsqueeze(0), target.unsqueeze(0), fg.unsqueeze(0)).item()),
            }
        )
        rows.append((f"view {view_idx:02d}", c_prior, mask, inferred, target, error))

    summary = {
        key: float(np.mean([m[key] for m in metrics]))
        for key in metrics[0]
        if key not in {"object_name", "view_idx"}
    }
    summary["object_name"] = name
    summary["views_dir"] = str(views_dir)
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "metadata.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")
    build_preview(rows, out_dir / "surface_controlnet_infer_preview.png")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch infer Surface-ControlNet views.")
    parser.add_argument("--data-root", default="datasets/surface_texture_adapter/04_gso_full")
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--all-names", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--checkpoint", default="output/10_大狠劲视觉补图/45_SurfaceControlNet_surface15_cpriorStart_viewGuard_full54/checkpoints/final")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--base-model-id", default="runwayml/stable-diffusion-inpainting")
    parser.add_argument("--condition-mode", choices=sorted(CONDITION_CHANNELS), default="surface15")
    parser.add_argument("--mask-mode", choices=["foreground", "unknown"], default="unknown")
    parser.add_argument("--res", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--inference-mode", choices=["ddim", "x0"], default="x0")
    parser.add_argument("--x0-t", type=int, default=80)
    parser.add_argument("--control-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    names = list_names(Path(args.data_root)) if args.all_names else list(args.names or [])
    if args.limit > 0:
        names = names[: args.limit]
    if not names:
        raise RuntimeError("No names requested. Pass --all-names or --names.")

    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    tokenizer = CLIPTokenizer.from_pretrained(args.base_model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.base_model_id, subfolder="text_encoder").to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(args.base_model_id, subfolder="vae").to(device, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(args.base_model_id, subfolder="unet").to(device)
    controlnet = make_controlnet(unet, Path(args.checkpoint), args.condition_mode).to(device).eval()
    scheduler = DDIMScheduler.from_pretrained(args.base_model_id, subfolder="scheduler")

    tokens = tokenizer([""], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
    text_embed = text_encoder(tokens)[0].to(dtype=dtype)

    summaries = []
    for name in names:
        summary = infer_name(name, args, vae, unet, controlnet, scheduler, text_embed, device, dtype)
        summaries.append(summary)
        print(summary, flush=True)

    with (out_root / "all_summaries.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    aggregate = {
        key: float(np.mean([s[key] for s in summaries]))
        for key in summaries[0]
        if key not in {"object_name", "views_dir"}
    }
    aggregate["num_objects"] = len(summaries)
    (out_root / "summary.json").write_text(json.dumps({"aggregate": aggregate, "objects": summaries}, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    print(f"[done] wrote {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
