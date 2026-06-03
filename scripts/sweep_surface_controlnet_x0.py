#!/usr/bin/env python3
"""Sweep direct-x0 timesteps for Surface-ControlNet inference."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from scripts.infer_surface_controlnet_views import (
    build_preview,
    infer_one,
    make_controlnet,
    mask_to_pil,
    tensor_to_pil,
)
from scripts.train_surface_controlnet import CONDITION_CHANNELS, SurfaceControlNetDataset, masked_l1


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep Surface-ControlNet direct x0 timesteps.")
    parser.add_argument("--data-root", default="datasets/surface_texture_adapter/04_gso_full")
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-model-id", default="runwayml/stable-diffusion-inpainting")
    parser.add_argument("--condition-mode", choices=sorted(CONDITION_CHANNELS), default="surface15")
    parser.add_argument("--mask-mode", choices=["foreground", "unknown"], default="unknown")
    parser.add_argument("--res", type=int, default=512)
    parser.add_argument("--x0-ts", nargs="+", type=int, default=[20, 40, 60, 80, 100, 120, 160, 200])
    parser.add_argument("--control-scales", nargs="+", type=float, default=[1.0])
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = SurfaceControlNetDataset(
        Path(args.data_root),
        res=args.res,
        names=[args.name],
        mask_mode=args.mask_mode,
        condition_mode=args.condition_mode,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No samples found for {args.name}")

    tokenizer = CLIPTokenizer.from_pretrained(args.base_model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.base_model_id, subfolder="text_encoder").to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(args.base_model_id, subfolder="vae").to(device, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(args.base_model_id, subfolder="unet").to(device)
    controlnet = make_controlnet(unet, Path(args.checkpoint), args.condition_mode).to(device).eval()
    scheduler = DDIMScheduler.from_pretrained(args.base_model_id, subfolder="scheduler")

    tokens = tokenizer([""], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
    text_embed = text_encoder(tokens)[0].to(dtype=dtype)

    rows = []
    best = None
    for control_scale in args.control_scales:
        for x0_t in args.x0_ts:
            run_name = f"x0_t{x0_t:03d}_cs{control_scale:g}".replace(".", "p")
            views_dir = out_dir / run_name / "views"
            views_dir.mkdir(parents=True, exist_ok=True)
            preview_rows = []
            metrics = []
            for idx in range(len(dataset)):
                item = dataset[idx]
                item_args = argparse.Namespace(
                    inference_mode="x0",
                    x0_t=x0_t,
                    control_scale=control_scale,
                    seed=args.seed,
                    steps=20,
                    strength=0.35,
                )
                inferred = infer_one(item, vae, unet, controlnet, scheduler, text_embed, device, dtype, item_args).cpu()
                c_prior = item["image"].float()
                target = item["target"].float()
                mask = item["mask"].float()
                fg = item["fg"].float()
                view_idx = int(item["view_idx"])
                error = (inferred - target).abs().amax(dim=0, keepdim=True).repeat(3, 1, 1) * 2.0 - 1.0

                tensor_to_pil(inferred, args.res).resize((256, 256)).save(views_dir / f"{view_idx}_inpainted.png")
                tensor_to_pil(c_prior, args.res).resize((256, 256)).save(views_dir / f"{view_idx}_c_prior.png")
                tensor_to_pil(target, args.res).resize((256, 256)).save(views_dir / f"{view_idx}_target.png")
                mask_to_pil(mask, args.res).resize((256, 256)).save(views_dir / f"{view_idx}_mask.png")

                metrics.append(
                    {
                        "view_idx": view_idx,
                        "mae_cprior_unknown": float(masked_l1(c_prior.unsqueeze(0), target.unsqueeze(0), mask.unsqueeze(0)).item()),
                        "mae_inferred_unknown": float(masked_l1(inferred.unsqueeze(0), target.unsqueeze(0), mask.unsqueeze(0)).item()),
                        "mae_cprior_fg": float(masked_l1(c_prior.unsqueeze(0), target.unsqueeze(0), fg.unsqueeze(0)).item()),
                        "mae_inferred_fg": float(masked_l1(inferred.unsqueeze(0), target.unsqueeze(0), fg.unsqueeze(0)).item()),
                    }
                )
                if len(preview_rows) < 8:
                    preview_rows.append((f"v{view_idx}", c_prior, mask, inferred, target, error))

            mean_unknown = sum(m["mae_inferred_unknown"] for m in metrics) / len(metrics)
            mean_fg = sum(m["mae_inferred_fg"] for m in metrics) / len(metrics)
            row = {
                "run": run_name,
                "x0_t": x0_t,
                "control_scale": control_scale,
                "mae_inferred_unknown": mean_unknown,
                "mae_inferred_fg": mean_fg,
                "views_dir": str(views_dir),
            }
            rows.append(row)
            if best is None or mean_unknown < best["mae_inferred_unknown"]:
                best = row
            with (out_dir / run_name / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=metrics[0].keys())
                writer.writeheader()
                writer.writerows(metrics)
            build_preview(preview_rows, out_dir / run_name / "preview.png")
            print(row, flush=True)

    with (out_dir / "x0_sweep_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps({"best": best, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps({"best": best}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
