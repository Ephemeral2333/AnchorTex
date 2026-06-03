#!/usr/bin/env python3
"""Run real Surface-ControlNet inpainting inference on exported surface buffers.

Unlike the training x0 eval, this script does not start from GT latents. It
 starts from the c_prior/init image, adds scheduler noise, predicts either a
direct x0 or an img2img denoising trajectory with the trained 15ch ControlNet,
composites unknown pixels back over c_prior, and writes PointDreamer-compatible
`{view}_inpainted.png` files.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file as load_safetensors
from torch import nn

from scripts.train_surface_controlnet import (
    CONDITION_CHANNELS,
    SurfaceControlNetDataset,
    masked_l1,
    predict_x0_from_model_output,
)


def tensor_to_pil(t: torch.Tensor, size: int = 160) -> Image.Image:
    arr = ((t.detach().cpu().float().clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).numpy()
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8)).resize((size, size), Image.Resampling.BICUBIC)


def mask_to_pil(t: torch.Tensor, size: int = 160) -> Image.Image:
    arr = (t.detach().cpu().float().clamp(0, 1)[0].numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr, "L").resize((size, size), Image.Resampling.NEAREST).convert("RGB")


def build_preview(rows: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]], out_path: Path) -> None:
    labels = ["c_prior", "mask", "inferred", "target", "error"]
    cell = 150
    label_h = 24
    left = 86
    canvas = Image.new("RGB", (left + cell * len(labels), label_h + (cell + label_h) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(labels):
        draw.text((left + col * cell + 6, 6), label, fill=(0, 0, 0))
    y = label_h
    for name, c_prior, mask, inferred, target, error in rows:
        draw.text((6, y + label_h + cell // 2 - 8), name, fill=(0, 0, 0))
        images = [tensor_to_pil(c_prior, cell), mask_to_pil(mask, cell), tensor_to_pil(inferred, cell), tensor_to_pil(target, cell), tensor_to_pil(error, cell)]
        for col, image in enumerate(images):
            canvas.paste(image, (left + col * cell, y + label_h))
        y += cell + label_h
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def make_controlnet(unet, checkpoint: Path, condition_mode: str):
    from diffusers import ControlNetModel

    model = ControlNetModel.from_unet(unet)
    old_conv = model.conv_in
    model.conv_in = nn.Conv2d(
        4,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
    )
    nn.init.zeros_(model.conv_in.weight)
    nn.init.zeros_(model.conv_in.bias)
    model.register_to_config(in_channels=4)

    cond_channels = CONDITION_CHANNELS[condition_mode]
    if cond_channels != model.config.conditioning_channels:
        old_cond = model.controlnet_cond_embedding.conv_in
        new_cond = nn.Conv2d(
            cond_channels,
            old_cond.out_channels,
            kernel_size=old_cond.kernel_size,
            stride=old_cond.stride,
            padding=old_cond.padding,
        )
        nn.init.zeros_(new_cond.weight)
        nn.init.zeros_(new_cond.bias)
        copy_channels = min(cond_channels, old_cond.in_channels)
        new_cond.weight.data[:, :copy_channels].copy_(old_cond.weight.data[:, :copy_channels])
        if old_cond.bias is not None:
            new_cond.bias.data.copy_(old_cond.bias.data)
        model.controlnet_cond_embedding.conv_in = new_cond
        model.register_to_config(conditioning_channels=cond_channels)

    state_path = checkpoint / "diffusion_pytorch_model.safetensors"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing checkpoint weights: {state_path}")
    missing, unexpected = model.load_state_dict(load_safetensors(str(state_path)), strict=False)
    if missing or unexpected:
        print(f"[load] checkpoint loaded with missing={len(missing)} unexpected={len(unexpected)}")
    return model


@torch.no_grad()
def infer_one(
    batch: dict,
    vae,
    unet,
    controlnet,
    scheduler,
    text_embed: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    args,
) -> torch.Tensor:
    hint = batch["hint"].unsqueeze(0).to(device=device, dtype=torch.float32)
    image = batch["image"].unsqueeze(0).to(device=device, dtype=dtype)
    mask = batch["mask"].unsqueeze(0).to(device=device, dtype=torch.float32)

    init_latent = (vae.encode(image).latent_dist.sample() * vae.config.scaling_factor).float()
    masked_image = image * (1.0 - mask.to(dtype=image.dtype))
    masked_latent = (vae.encode(masked_image).latent_dist.sample() * vae.config.scaling_factor).float()
    mask_lat = F.interpolate(mask, size=init_latent.shape[-2:], mode="nearest")

    generator = torch.Generator(device=device).manual_seed(args.seed + int(batch["view_idx"]))
    noise = torch.randn(init_latent.shape, device=device, dtype=init_latent.dtype, generator=generator)

    if args.inference_mode == "x0":
        timesteps = torch.full((init_latent.shape[0],), args.x0_t, device=device, dtype=torch.long)
        latents = scheduler.add_noise(init_latent, noise, timesteps)
        down_residuals, mid_residual = controlnet(
            latents.float(),
            timesteps,
            encoder_hidden_states=text_embed.float(),
            controlnet_cond=hint,
            conditioning_scale=args.control_scale,
            return_dict=False,
        )
        unet_input = torch.cat([latents, mask_lat, masked_latent], dim=1)
        noise_pred = unet(
            unet_input.float(),
            timesteps,
            encoder_hidden_states=text_embed.float(),
            down_block_additional_residuals=[r.float() for r in down_residuals],
            mid_block_additional_residual=mid_residual.float(),
        ).sample
        latents = predict_x0_from_model_output(latents, noise_pred, timesteps, scheduler)
    else:
        scheduler.set_timesteps(args.steps, device=device)
        timesteps = scheduler.timesteps
        t_start = min(int(args.strength * len(timesteps)), len(timesteps))
        t_start = max(t_start, 1)
        timesteps = timesteps[-t_start:]
        latents = scheduler.add_noise(init_latent, noise, timesteps[:1])

        for t in timesteps:
            down_residuals, mid_residual = controlnet(
                latents.float(),
                t.repeat(latents.shape[0]),
                encoder_hidden_states=text_embed.float(),
                controlnet_cond=hint,
                conditioning_scale=args.control_scale,
                return_dict=False,
            )
            unet_input = torch.cat([latents, mask_lat, masked_latent], dim=1)
            noise_pred = unet(
                unet_input.float(),
                t.repeat(latents.shape[0]),
                encoder_hidden_states=text_embed.float(),
                down_block_additional_residuals=[r.float() for r in down_residuals],
                mid_block_additional_residual=mid_residual.float(),
            ).sample
            latents = scheduler.step(noise_pred, t, latents).prev_sample

    pred = vae.decode((latents / vae.config.scaling_factor).to(dtype=dtype)).sample.float()
    composite = pred * mask.float() + image.float() * (1.0 - mask.float())
    return composite[0].clamp(-1, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Infer views with trained Surface-ControlNet.")
    parser.add_argument("--data-root", default="datasets/surface_texture_adapter/04_gso_full")
    parser.add_argument("--name", default="Squirrel")
    parser.add_argument("--checkpoint", default="output/10_大狠劲视觉补图/36_SurfaceControlNet_surface15_strongNoWorse_full54/checkpoints/final")
    parser.add_argument("--out", default="output/10_大狠劲视觉补图/37_SurfaceControlNet36_inferViews_Squirrel")
    parser.add_argument("--base-model-id", default="runwayml/stable-diffusion-inpainting")
    parser.add_argument("--condition-mode", choices=sorted(CONDITION_CHANNELS), default="surface15")
    parser.add_argument("--mask-mode", choices=["foreground", "unknown"], default="unknown")
    parser.add_argument("--res", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--inference-mode", choices=["ddim", "x0"], default="ddim")
    parser.add_argument("--x0-t", type=int, default=80,
                        help="Single timestep for direct x0 inference when --inference-mode x0.")
    parser.add_argument("--control-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.out)
    views_dir = out_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)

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
    metrics = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        inferred = infer_one(item, vae, unet, controlnet, scheduler, text_embed, device, dtype, args)
        inferred = inferred.cpu()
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
        if key != "view_idx"
    }
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "metadata.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")
    build_preview(rows, out_dir / "surface_controlnet36_infer_preview.png")
    (out_dir / "experiment_summary.md").write_text(
        (
            "# Surface-ControlNet 36 real inference views\n\n"
            f"Object: `{args.name}`\n\n"
            f"Checkpoint: `{args.checkpoint}`\n\n"
            f"Strength: `{args.strength}`, steps: `{args.steps}`, control_scale: `{args.control_scale}`\n\n"
            f"Unknown MAE: c_prior={summary['mae_cprior_unknown']:.6f}, inferred={summary['mae_inferred_unknown']:.6f}\n"
            f"Foreground MAE: c_prior={summary['mae_cprior_fg']:.6f}, inferred={summary['mae_inferred_fg']:.6f}\n\n"
            "Artifacts:\n"
            "- `views/{i}_inpainted.png`: PointDreamer-compatible inferred views\n"
            "- `surface_controlnet36_infer_preview.png`: c_prior | mask | inferred | target | error\n"
            "- `metrics.csv`, `summary.json`\n"
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"[done] wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
