#!/usr/bin/env python3
"""
Train Surface-ControlNet: inject surface color prior (c_prior) into
Stable Diffusion Inpainting so the model fills unknown regions while
respecting the 3D surface color prior.

Architecture:
  Base:        runwayml/stable-diffusion-inpainting  (frozen UNet)
  ControlNet:  copy of SD UNet encoder              (trained)
  Hint image:  c_prior  (3ch RGB surface color prior)
  Mask:        foreground × (1 − known_mask)         (unknown fg pixels)
  Target:      dense_rgb_gt                          (GT texture render)

Usage:
  # Overfit sanity on 1 object (fast check)
  python scripts/train_surface_controlnet.py --overfit --overfit-name Squirrel

  # Full training on all 54 objects
  python scripts/train_surface_controlnet.py

  # Resume from checkpoint
  python scripts/train_surface_controlnet.py --resume output/surface_controlnet/checkpoints/step_001000
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image


CONDITION_CHANNELS = {
    "cprior": 3,
    "surface15": 15,
}

# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

class SurfaceControlNetDataset(Dataset):
    """
    Each sample = one (c_prior, mask, target) triplet from a single view.

    hint     = c_prior or packed surface buffers  (ControlNet conditioning)
    image    = c_prior  [3, H, W]  float [-1, 1]  (SD inpaint init image)
    mask     = fg * (1 - known)  [1, H, W]  float {0, 1}  (1 = inpaint)
    target   = dense_rgb_gt  [3, H, W]  float [-1, 1]  (supervision)
    """

    def __init__(
        self,
        data_root: Path,
        res: int = 512,
        names: list[str] | None = None,
        mask_mode: str = "foreground",
        condition_mode: str = "cprior",
    ):
        self.res = res
        self.mask_mode = mask_mode
        self.condition_mode = condition_mode
        self.samples: list[dict] = []

        for buf_dir in sorted(data_root.glob("*_training_buffers")):
            obj_name = buf_dir.name.replace("_training_buffers", "")
            if names is not None:
                if obj_name not in names:
                    continue
            npz_path = buf_dir / "adapter_training_buffers.npz"
            if not npz_path.exists():
                continue
            data = np.load(str(npz_path))
            V = data["dense_rgb_gt"].shape[0]
            for v in range(V):
                self.samples.append({
                    "c_prior":     data["c_prior"][v],          # (3, H, W) float32 [0,1]
                    "sparse_rgb":   data["sparse_rgb"][v],       # (3, H, W) float32 [0,1]
                    "known_mask":  data["known_mask"][v],        # (1, H, W) float32 {0,1}
                    "fg_mask":     data["foreground_mask"][v],   # (1, H, W) float32 {0,1}
                    "depth":       data["depth"][v],             # (1, H, W) float32
                    "normal":      data["normal"][v],            # (3, H, W) float32
                    "visibility":  data["visibility"][v],        # (1, H, W) float32
                    "surface_confidence": data["surface_confidence"][v], # (1, H, W) float32
                    "target":      data["dense_rgb_gt"][v],      # (3, H, W) float32 [0,1]
                    "name":        obj_name,
                    "view_idx":    v,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def _to_tensor(self, arr: np.ndarray, normalize: bool = True) -> torch.Tensor:
        t = torch.from_numpy(arr).float()
        if normalize:
            t = t * 2.0 - 1.0  # [0,1] → [-1,1]
        if t.shape[-1] != self.res or t.shape[-2] != self.res:
            t = F.interpolate(t.unsqueeze(0), size=(self.res, self.res), mode="bilinear",
                              align_corners=False).squeeze(0)
        return t

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        c_prior = self._to_tensor(s["c_prior"])       # [3, H, W] in [-1,1]
        target  = self._to_tensor(s["target"])        # [3, H, W] in [-1,1]

        fg   = torch.from_numpy(s["fg_mask"]).float()  # [1, H, W]
        if self.mask_mode == "foreground":
            # Inpaint the whole object: clean mask, but asks SD to redraw heavily.
            mask = (fg > 0.5).float()
        elif self.mask_mode == "unknown":
            # Inpaint only pixels not anchored by the input point projection.
            known = torch.from_numpy(s["known_mask"]).float()
            mask = ((fg > 0.5) & (known <= 0.5)).float()
        else:
            raise ValueError(f"Unknown mask_mode={self.mask_mode!r}")
        if mask.shape[-1] != self.res or mask.shape[-2] != self.res:
            mask = F.interpolate(mask.unsqueeze(0), size=(self.res, self.res), mode="nearest"
                                 ).squeeze(0)

        if self.condition_mode == "cprior":
            hint = c_prior
        elif self.condition_mode == "surface15":
            known = torch.from_numpy(s["known_mask"]).float()
            if known.shape[-1] != self.res or known.shape[-2] != self.res:
                known = F.interpolate(known.unsqueeze(0), size=(self.res, self.res), mode="nearest").squeeze(0)
            fg = torch.from_numpy(s["fg_mask"]).float()
            if fg.shape[-1] != self.res or fg.shape[-2] != self.res:
                fg = F.interpolate(fg.unsqueeze(0), size=(self.res, self.res), mode="nearest").squeeze(0)
            hint = torch.cat(
                [
                    c_prior,
                    self._to_tensor(s["sparse_rgb"]),
                    known * 2.0 - 1.0,
                    mask * 2.0 - 1.0,
                    fg * 2.0 - 1.0,
                    self._to_tensor(s["depth"], normalize=False) * 2.0 - 1.0,
                    self._to_tensor(s["normal"], normalize=False) * 2.0 - 1.0,
                    self._to_tensor(s["visibility"], normalize=False) * 2.0 - 1.0,
                    self._to_tensor(s["surface_confidence"], normalize=False) * 2.0 - 1.0,
                ],
                dim=0,
            )
        else:
            raise ValueError(f"Unknown condition_mode={self.condition_mode!r}")

        return {
            "hint":   hint,      # ControlNet condition image / surface buffer pack
            "image":  c_prior,   # SD inpainting init (dilated surface prior)
            "mask":   mask,      # 1 = inpaint
            "fg":     fg,        # foreground support
            "target": target,    # GT to reconstruct
            "name":   s["name"],
            "view_idx": s["view_idx"],
        }


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def predict_x0_from_model_output(noisy_latent: torch.Tensor, model_output: torch.Tensor, timesteps: torch.Tensor, scheduler) -> torch.Tensor:
    alphas = scheduler.alphas_cumprod.to(noisy_latent.device)
    alpha_t = alphas[timesteps].float().view(noisy_latent.shape[0], 1, 1, 1)
    beta_t = (1.0 - alpha_t).clamp_min(0.0)
    prediction_type = getattr(scheduler.config, "prediction_type", "epsilon")
    if prediction_type == "epsilon":
        return (noisy_latent.float() - beta_t.sqrt() * model_output.float()) / alpha_t.sqrt().clamp_min(1e-8)
    if prediction_type == "v_prediction":
        return alpha_t.sqrt() * noisy_latent.float() - beta_t.sqrt() * model_output.float()
    if prediction_type == "sample":
        return model_output.float()
    raise ValueError(f"Unsupported scheduler prediction_type={prediction_type!r}")


def epsilon_target_for_x0(noisy_latent: torch.Tensor, target_x0: torch.Tensor, timesteps: torch.Tensor, scheduler) -> torch.Tensor:
    """Return the epsilon that would denoise noisy_latent to target_x0."""
    prediction_type = getattr(scheduler.config, "prediction_type", "epsilon")
    if prediction_type != "epsilon":
        raise ValueError(f"--latent-start cprior currently supports epsilon schedulers only, got {prediction_type!r}")
    alphas = scheduler.alphas_cumprod.to(noisy_latent.device)
    alpha_t = alphas[timesteps].float().view(noisy_latent.shape[0], 1, 1, 1)
    beta_t = (1.0 - alpha_t).clamp_min(1e-8)
    return (noisy_latent.float() - alpha_t.sqrt() * target_x0.float()) / beta_t.sqrt()


def masked_l1(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((a - b).abs() * mask).sum() / (mask.sum() * a.shape[1]).clamp_min(1.0)


def masked_mse(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((a - b).pow(2) * mask).sum() / (mask.sum() * a.shape[1]).clamp_min(1.0)


def sobel_gray(images: torch.Tensor) -> torch.Tensor:
    gray = images.mean(dim=1, keepdim=True)
    kx = torch.tensor(
        [[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]],
        device=images.device,
        dtype=images.dtype,
    ).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor(
        [[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]],
        device=images.device,
        dtype=images.dtype,
    ).view(1, 1, 3, 3) / 4.0
    return torch.cat([F.conv2d(gray, kx, padding=1), F.conv2d(gray, ky, padding=1)], dim=1)


def masked_gradient_l1(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    grad_mask = F.max_pool2d(mask.float(), kernel_size=3, stride=1, padding=1)
    return masked_l1(sobel_gray(a), sobel_gray(b), grad_mask)


def no_worse_l1(pred: torch.Tensor, c_prior: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    pred_err = (pred - target).abs()
    prior_err = (c_prior - target).abs()
    return (F.relu(pred_err - prior_err - margin) * mask).sum() / (mask.sum() * pred.shape[1]).clamp_min(1.0)


def view_no_worse_l1(pred: torch.Tensor, c_prior: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    denom = (mask.sum(dim=(1, 2, 3)) * pred.shape[1]).clamp_min(1.0)
    pred_err = ((pred - target).abs() * mask).sum(dim=(1, 2, 3)) / denom
    prior_err = ((c_prior - target).abs() * mask).sum(dim=(1, 2, 3)) / denom
    return F.relu(pred_err - prior_err - margin).mean()


def cprior_from_hint(hint: torch.Tensor) -> torch.Tensor:
    return hint[:, :3]


def train(args: argparse.Namespace) -> None:
    import accelerate
    from accelerate import Accelerator
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        DDPMScheduler,
        StableDiffusionControlNetInpaintPipeline,
        UNet2DConditionModel,
    )
    from diffusers.optimization import get_scheduler
    from transformers import CLIPTextModel, CLIPTokenizer

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with="tensorboard" if args.log_tb else None,
        project_dir=str(Path(args.output_dir) / "tb_logs"),
    )

    out_dir   = Path(args.output_dir)
    ckpt_dir  = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    # ── Load pretrained components ──────────────────────────────────────────
    print(f"[init] loading base model: {args.base_model_id}")
    tokenizer    = CLIPTokenizer.from_pretrained(args.base_model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.base_model_id, subfolder="text_encoder")
    vae          = AutoencoderKL.from_pretrained(args.base_model_id, subfolder="vae")
    unet         = UNet2DConditionModel.from_pretrained(args.base_model_id, subfolder="unet")
    noise_sched  = DDPMScheduler.from_pretrained(args.base_model_id, subfolder="scheduler")

    # ── ControlNet: initialise from UNet encoder ────────────────────────────
    # The base UNet is the SD-inpainting UNet (9ch conv_in).
    # ControlNetModel.from_unet copies it, producing a 9ch ControlNet.
    # But StableDiffusionControlNetInpaintPipeline passes only 4ch (noisy latent)
    # to ControlNet, so we must replace conv_in with a 4ch version.
    def _make_controlnet() -> ControlNetModel:
        model = ControlNetModel.from_unet(unet)
        old_conv = model.conv_in
        model.conv_in = nn.Conv2d(
            4, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
        )
        nn.init.zeros_(model.conv_in.weight)
        nn.init.zeros_(model.conv_in.bias)
        model.register_to_config(in_channels=4)

        cond_channels = CONDITION_CHANNELS[args.condition_mode]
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
        return model

    if args.resume:
        print(f"[init] resuming ControlNet from {args.resume}")
        controlnet = _make_controlnet()
        resume_path = Path(args.resume)
        state_path = resume_path / "diffusion_pytorch_model.safetensors"
        if not state_path.exists():
            raise FileNotFoundError(f"Missing ControlNet weights: {state_path}")
        missing, unexpected = controlnet.load_state_dict(load_safetensors(str(state_path)), strict=False)
        if missing or unexpected:
            print(f"[init] resume loaded with missing={len(missing)} unexpected={len(unexpected)}")
    else:
        print(f"[init] initialising ControlNet from UNet encoder weights (4ch latent, {CONDITION_CHANNELS[args.condition_mode]}ch condition)")
        # Replace 9ch conv_in → 4ch, zero-initialised (standard ControlNet convention)
        controlnet = _make_controlnet()

    # ── Freeze everything except ControlNet ─────────────────────────────────
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    controlnet.train()

    # ── Dataset ─────────────────────────────────────────────────────────────
    data_root = Path(args.data_root)
    names = args.names if args.names else ([args.overfit_name] if args.overfit else None)
    eval_names = args.eval_names if args.eval_names else names
    dataset = SurfaceControlNetDataset(
        data_root,
        res=args.res,
        names=names,
        mask_mode=args.mask_mode,
        condition_mode=args.condition_mode,
    )
    assert len(dataset) > 0, f"No samples found in {data_root}"
    eval_dataset = dataset if eval_names == names else SurfaceControlNetDataset(
        data_root,
        res=args.res,
        names=eval_names,
        mask_mode=args.mask_mode,
        condition_mode=args.condition_mode,
    )
    print(f"[data] train={len(dataset)} view samples, eval={len(eval_dataset)} view samples")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=not args.eval_only,
        num_workers=args.num_workers,
        drop_last=True,
    )

    # ── Optimiser ───────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(controlnet.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.warmup_steps * args.gradient_accumulation_steps,
        num_training_steps=args.max_steps * args.gradient_accumulation_steps,
    )

    controlnet, optimizer, loader, lr_scheduler = accelerator.prepare(
        controlnet, optimizer, loader, lr_scheduler
    )
    vae          = vae.to(accelerator.device)
    text_encoder = text_encoder.to(accelerator.device)
    unet         = unet.to(accelerator.device)

    weight_dtype = torch.float32
    if args.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif args.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    # Keep frozen UNet in float32: GroupNorm is unstable in fp16
    unet.to(accelerator.device)

    if args.eval_only:
        batch = next(iter(loader))
        _save_preview(batch, controlnet, unet, vae, text_encoder,
                      tokenizer, noise_sched, accelerator, weight_dtype,
                      preview_dir / "eval_preview.png", args)
        if accelerator.is_main_process:
            eval_result = _evaluate_x0(
                eval_dataset, controlnet, unet, vae, text_encoder, tokenizer,
                noise_sched, accelerator, weight_dtype, out_dir, args
            )
            _write_experiment_summary(out_dir, args, eval_result["summary"], names, eval_names)
        return

    # Empty text embedding (unconditional; no text prompt)
    with torch.no_grad():
        empty_tokens = tokenizer(
            [""] * args.batch_size,
            padding="max_length", max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt"
        ).input_ids.to(accelerator.device)
        empty_embed = text_encoder(empty_tokens)[0].to(dtype=weight_dtype)  # [B, 77, 768]

    # ── Training loop ────────────────────────────────────────────────────────
    global_step = 0
    epoch       = 0
    start_time  = time.time()

    print(f"[train] starting, max_steps={args.max_steps}")

    while global_step < args.max_steps:
        epoch += 1
        for batch in loader:
            if global_step >= args.max_steps:
                break

            with accelerator.accumulate(controlnet):
                hint   = batch["hint"].to(accelerator.device, dtype=weight_dtype)   # [B,3,H,W]
                image  = batch["image"].to(accelerator.device, dtype=weight_dtype)  # [B,3,H,W]
                mask   = batch["mask"].to(accelerator.device, dtype=weight_dtype)   # [B,1,H,W]
                target = batch["target"].to(accelerator.device, dtype=weight_dtype) # [B,3,H,W]

                B = target.shape[0]
                text_embed = empty_embed[:B]

                # Encode target to latent space
                with torch.no_grad():
                    target_latent = vae.encode(target).latent_dist.sample() * vae.config.scaling_factor
                    image_latent = vae.encode(image).latent_dist.sample() * vae.config.scaling_factor

                    # Masked image (only known pixels, unknown set to 0)
                    masked_image = image * (1.0 - mask)
                    masked_latent = vae.encode(masked_image).latent_dist.sample() * vae.config.scaling_factor

                    # Downsample mask to latent spatial size
                    H_lat = target_latent.shape[-2]
                    W_lat = target_latent.shape[-1]
                    mask_lat = F.interpolate(mask, size=(H_lat, W_lat), mode="nearest")

                # Sample noise and timesteps
                noise = torch.randn_like(target_latent)
                t_high_exclusive = noise_sched.config.num_train_timesteps
                if args.t_max is not None:
                    t_high_exclusive = min(t_high_exclusive, args.t_max + 1)
                timesteps = torch.randint(
                    args.t_min, t_high_exclusive,
                    (B,), device=accelerator.device
                ).long()
                start_latent = image_latent if args.latent_start == "cprior" else target_latent
                noisy_latent = noise_sched.add_noise(start_latent, noise, timesteps)
                noise_target = (
                    epsilon_target_for_x0(noisy_latent, target_latent, timesteps, noise_sched)
                    if args.latent_start == "cprior"
                    else noise.float()
                )

                # SD inpainting UNet input: [noisy(4ch), mask(1ch), masked_image(4ch)]
                unet_input = torch.cat([noisy_latent, mask_lat, masked_latent], dim=1)  # [B, 9, H, W]

                # ControlNet forward: receives only the noisy latent (4ch).
                # The mask + masked image stay in unet_input (9ch) for the UNet only.
                down_residuals, mid_residual = controlnet(
                    noisy_latent,          # 4ch: standard ControlNet input
                    timesteps,
                    encoder_hidden_states=text_embed,
                    controlnet_cond=hint,  # our surface color prior (3ch)
                    return_dict=False,
                )

                # UNet forward with ControlNet residuals.
                # Cast everything to float32 since frozen UNet stays in float32.
                noise_pred = unet(
                    unet_input.float(),
                    timesteps,
                    encoder_hidden_states=text_embed.float(),
                    down_block_additional_residuals=[r.float() for r in down_residuals],
                    mid_block_additional_residual=mid_residual.float(),
                ).sample

                noise_err = (noise_pred.float() - noise_target.float()).pow(2)
                if args.unknown_loss_weight != 1.0:
                    noise_weight = 1.0 + (args.unknown_loss_weight - 1.0) * mask_lat.float()
                    loss_noise = (noise_err * noise_weight).sum() / (
                        noise_weight.sum() * noise_err.shape[1]
                    ).clamp_min(1.0)
                else:
                    loss_noise = noise_err.mean()

                loss_known = noise_pred.new_tensor(0.0, dtype=torch.float32)
                loss_x0_unknown = noise_pred.new_tensor(0.0, dtype=torch.float32)
                pred_x0 = None
                if (
                    args.lambda_known_latent > 0
                    or args.lambda_x0_unknown > 0
                    or args.lambda_rgb_unknown > 0
                    or args.lambda_grad_unknown > 0
                    or args.lambda_no_worse_unknown > 0
                    or args.lambda_view_no_worse_unknown > 0
                ):
                    pred_x0 = predict_x0_from_model_output(noisy_latent, noise_pred, timesteps, noise_sched)

                if args.lambda_known_latent > 0:
                    known_lat = (1.0 - mask_lat.float())
                    known_anchor = image_latent.float() if args.latent_start == "cprior" else target_latent.float()
                    loss_known = masked_mse(pred_x0, known_anchor, known_lat)

                if args.lambda_x0_unknown > 0:
                    loss_x0_unknown = masked_l1(pred_x0, target_latent.float(), mask_lat.float())

                loss_rgb_unknown = noise_pred.new_tensor(0.0, dtype=torch.float32)
                loss_grad_unknown = noise_pred.new_tensor(0.0, dtype=torch.float32)
                loss_no_worse = noise_pred.new_tensor(0.0, dtype=torch.float32)
                loss_view_no_worse = noise_pred.new_tensor(0.0, dtype=torch.float32)
                if args.lambda_rgb_unknown > 0 or args.lambda_grad_unknown > 0 or args.lambda_no_worse_unknown > 0 or args.lambda_view_no_worse_unknown > 0:
                    pred_rgb = vae.decode((pred_x0 / vae.config.scaling_factor).to(dtype=weight_dtype)).sample.float()
                if args.lambda_rgb_unknown > 0:
                    loss_rgb_unknown = masked_l1(pred_rgb, target.float(), mask.float())
                if args.lambda_grad_unknown > 0:
                    loss_grad_unknown = masked_gradient_l1(pred_rgb, target.float(), mask.float())
                if args.lambda_no_worse_unknown > 0:
                    loss_no_worse = no_worse_l1(
                        pred_rgb,
                        image.float(),
                        target.float(),
                        mask.float(),
                        margin=args.no_worse_margin,
                    )
                if args.lambda_view_no_worse_unknown > 0:
                    loss_view_no_worse = view_no_worse_l1(
                        pred_rgb,
                        image.float(),
                        target.float(),
                        mask.float(),
                        margin=args.no_worse_margin,
                    )

                loss = (
                    loss_noise
                    + args.lambda_known_latent * loss_known
                    + args.lambda_x0_unknown * loss_x0_unknown
                    + args.lambda_rgb_unknown * loss_rgb_unknown
                    + args.lambda_grad_unknown * loss_grad_unknown
                    + args.lambda_no_worse_unknown * loss_no_worse
                    + args.lambda_view_no_worse_unknown * loss_view_no_worse
                )

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(controlnet.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                elapsed = time.time() - start_time

                if global_step % args.log_every == 0 and accelerator.is_main_process:
                    print(f"step {global_step:>6}  loss={loss.item():.6f}  "
                          f"noise={loss_noise.item():.6f}  "
                          f"known={loss_known.item():.6f}  "
                          f"x0u={loss_x0_unknown.item():.6f}  "
                          f"rgbu={loss_rgb_unknown.item():.6f}  "
                          f"gradu={loss_grad_unknown.item():.6f}  "
                          f"nw={loss_no_worse.item():.6f}  "
                          f"vnw={loss_view_no_worse.item():.6f}  "
                          f"lr={lr_scheduler.get_last_lr()[0]:.2e}  "
                          f"elapsed={elapsed/60:.1f}min")

                if global_step % args.save_every == 0 and accelerator.is_main_process:
                    save_path = ckpt_dir / f"step_{global_step:06d}"
                    accelerator.unwrap_model(controlnet).save_pretrained(str(save_path))
                    print(f"[ckpt] saved to {save_path}")

                if global_step % args.preview_every == 0 and accelerator.is_main_process:
                    _save_preview(batch, controlnet, unet, vae, text_encoder,
                                  tokenizer, noise_sched, accelerator, weight_dtype,
                                  preview_dir / f"step_{global_step:06d}.png", args)

    # Final save
    if accelerator.is_main_process:
        final_path = ckpt_dir / "final"
        accelerator.unwrap_model(controlnet).save_pretrained(str(final_path))
        eval_result = _evaluate_x0(
            eval_dataset, controlnet, unet, vae, text_encoder, tokenizer,
            noise_sched, accelerator, weight_dtype, out_dir, args
        )
        _write_experiment_summary(out_dir, args, eval_result["summary"], names, eval_names)
        print(f"[done] final checkpoint saved to {final_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Preview helper
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _save_preview(
    batch, controlnet, unet, vae, text_encoder, tokenizer,
    noise_sched, accelerator, weight_dtype, out_path: Path, args
) -> None:
    try:
        if args.condition_mode == "cprior":
            _save_preview_impl(batch, controlnet, unet, vae, text_encoder,
                               tokenizer, noise_sched, accelerator, weight_dtype,
                               out_path, args)
        else:
            _save_x0_preview_impl(batch, controlnet, unet, vae, text_encoder,
                                  tokenizer, noise_sched, accelerator, weight_dtype,
                                  out_path, args)
    except Exception as exc:
        print(f"[preview] WARNING: failed ({exc}), skipping preview.")


@torch.no_grad()
def _predict_x0_batch(
    batch, controlnet, unet, text_embed, noise_sched, accelerator, weight_dtype, args
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hint = batch["hint"].to(accelerator.device, dtype=weight_dtype)
    image = batch["image"].to(accelerator.device, dtype=weight_dtype)
    mask = batch["mask"].to(accelerator.device, dtype=weight_dtype)
    target = batch["target"].to(accelerator.device, dtype=weight_dtype)

    target_latent = args._vae.encode(target).latent_dist.sample() * args._vae.config.scaling_factor
    image_latent = args._vae.encode(image).latent_dist.sample() * args._vae.config.scaling_factor
    masked_image = image * (1.0 - mask)
    masked_latent = args._vae.encode(masked_image).latent_dist.sample() * args._vae.config.scaling_factor
    mask_lat = F.interpolate(mask, size=target_latent.shape[-2:], mode="nearest")

    B = target.shape[0]
    noise = torch.randn(
        target_latent.shape,
        device=target_latent.device,
        dtype=target_latent.dtype,
        generator=torch.Generator(device=accelerator.device).manual_seed(args.preview_seed),
    )
    t_value = min(args.preview_x0_t, noise_sched.config.num_train_timesteps - 1)
    timesteps = torch.full((B,), t_value, device=accelerator.device, dtype=torch.long)
    start_latent = image_latent if args.latent_start == "cprior" else target_latent
    noisy_latent = noise_sched.add_noise(start_latent, noise, timesteps)
    unet_input = torch.cat([noisy_latent, mask_lat, masked_latent], dim=1)

    down_residuals, mid_residual = controlnet(
        noisy_latent,
        timesteps,
        encoder_hidden_states=text_embed[:B],
        controlnet_cond=hint,
        return_dict=False,
    )
    noise_pred = unet(
        unet_input.float(),
        timesteps,
        encoder_hidden_states=text_embed[:B].float(),
        down_block_additional_residuals=[r.float() for r in down_residuals],
        mid_block_additional_residual=mid_residual.float(),
    ).sample
    pred_x0 = predict_x0_from_model_output(noisy_latent, noise_pred, timesteps, noise_sched)
    return pred_x0, target_latent.float(), mask_lat.float(), target.float()


@torch.no_grad()
def _save_x0_preview_impl(
    batch, controlnet, unet, vae, text_encoder, tokenizer,
    noise_sched, accelerator, weight_dtype, out_path: Path, args
) -> None:
    controlnet_unwrapped = accelerator.unwrap_model(controlnet).float()
    with torch.no_grad():
        tokens = tokenizer(
            [""] * batch["target"].shape[0],
            padding="max_length", max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt"
        ).input_ids.to(accelerator.device)
        text_embed = text_encoder(tokens)[0].to(dtype=weight_dtype)
    args._vae = vae
    pred_x0, _, _, target = _predict_x0_batch(
        batch, controlnet_unwrapped, unet, text_embed, noise_sched, accelerator, weight_dtype, args
    )
    pred_rgb = vae.decode((pred_x0 / vae.config.scaling_factor).to(dtype=weight_dtype)).sample.float()
    image = batch["image"].to(accelerator.device).float()
    mask = batch["mask"].to(accelerator.device).float()
    comp_rgb = pred_rgb * mask + image * (1.0 - mask)

    c_prior_np = ((image[0].cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    mask_np = (mask[0, 0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    pred_np = ((comp_rgb[0].cpu().clamp(-1, 1).numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    target_np = ((target[0].cpu().clamp(-1, 1).numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    err_np = (np.abs(pred_np.astype(np.int16) - target_np.astype(np.int16)).max(axis=0)).clip(0, 255).astype(np.uint8)

    hint_pil = Image.fromarray(np.transpose(c_prior_np, (1, 2, 0)))
    mask_pil = Image.fromarray(mask_np, mode="L")
    pred_pil = Image.fromarray(np.transpose(pred_np, (1, 2, 0)))
    target_pil = Image.fromarray(np.transpose(target_np, (1, 2, 0)))
    err_pil = Image.fromarray(err_np, mode="L").convert("RGB")

    W, H = hint_pil.size
    canvas = Image.new("RGB", (W * 5, H))
    canvas.paste(hint_pil, (0, 0))
    canvas.paste(mask_pil.convert("RGB"), (W, 0))
    canvas.paste(pred_pil, (W * 2, 0))
    canvas.paste(target_pil, (W * 3, 0))
    canvas.paste(err_pil, (W * 4, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))
    print(f"[preview] saved to {out_path}  (c_prior | mask | composite_x0_rgb | target | error)")


@torch.no_grad()
def _save_preview_impl(
    batch, controlnet, unet, vae, text_encoder, tokenizer,
    noise_sched, accelerator, weight_dtype, out_path: Path, args
) -> None:
    from diffusers import StableDiffusionControlNetInpaintPipeline, UniPCMultistepScheduler

    controlnet_unwrapped = accelerator.unwrap_model(controlnet).float()

    # Load the pipeline in float32 to avoid fp16 GroupNorm issues on frozen UNet.
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        args.base_model_id,
        controlnet=controlnet_unwrapped,
        torch_dtype=torch.float32,
        safety_checker=None,
    )
    pipe = pipe.to(accelerator.device)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    # Use first sample of batch
    c_prior_np = ((batch["hint"][0].cpu().float().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    mask_np    = (batch["mask"][0, 0].cpu().float().numpy() * 255).clip(0, 255).astype(np.uint8)
    target_np  = ((batch["target"][0].cpu().float().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)

    hint_pil   = Image.fromarray(np.transpose(c_prior_np, (1, 2, 0)))
    mask_pil   = Image.fromarray(mask_np, mode="L")
    target_pil = Image.fromarray(np.transpose(target_np, (1, 2, 0)))

    result = pipe(
        prompt=args.preview_prompt,
        negative_prompt=args.preview_negative_prompt,
        image=hint_pil,
        mask_image=mask_pil,
        control_image=hint_pil,
        height=args.res, width=args.res,
        num_inference_steps=args.preview_steps,
        guidance_scale=args.preview_guidance_scale,
        strength=args.preview_strength,
        controlnet_conditioning_scale=args.preview_control_scale,
        generator=torch.Generator(device=accelerator.device).manual_seed(42),
    ).images[0]

    del pipe
    torch.cuda.empty_cache()

    # Stitch: c_prior | mask | result | target
    W, H = hint_pil.size
    canvas = Image.new("RGB", (W * 4, H))
    canvas.paste(hint_pil, (0, 0))
    canvas.paste(mask_pil.convert("RGB"), (W, 0))
    canvas.paste(result, (W * 2, 0))
    canvas.paste(target_pil, (W * 3, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))
    print(f"[preview] saved to {out_path}  (c_prior | mask | result | target)")


@torch.no_grad()
def _evaluate_x0(
    dataset, controlnet, unet, vae, text_encoder, tokenizer,
    noise_sched, accelerator, weight_dtype, out_dir: Path, args
) -> dict:
    eval_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
    controlnet_unwrapped = accelerator.unwrap_model(controlnet).float()
    controlnet_unwrapped.eval()
    rows: list[dict] = []
    args._vae = vae

    for batch_idx, batch in enumerate(eval_loader):
        B = batch["target"].shape[0]
        tokens = tokenizer(
            [""] * B,
            padding="max_length", max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt"
        ).input_ids.to(accelerator.device)
        text_embed = text_encoder(tokens)[0].to(dtype=weight_dtype)
        pred_x0, target_latent, mask_lat, target = _predict_x0_batch(
            batch, controlnet_unwrapped, unet, text_embed, noise_sched, accelerator, weight_dtype, args
        )
        pred_rgb = vae.decode((pred_x0 / vae.config.scaling_factor).to(dtype=weight_dtype)).sample.float()
        c_prior = batch["image"].to(accelerator.device).float()
        mask = batch["mask"].to(accelerator.device).float()
        comp_rgb = pred_rgb * mask + c_prior * (1.0 - mask)
        fg = batch["fg"].to(accelerator.device).float()
        pred_err = (comp_rgb - target).abs()
        prior_err = (c_prior - target).abs()

        for i in range(B):
            worse_unknown = (pred_err[i:i+1] > prior_err[i:i+1] + args.no_worse_margin).float()
            row = {
                "index": batch_idx * args.batch_size + i,
                "name": batch["name"][i],
                "view_idx": int(batch["view_idx"][i]),
                "mae_cprior_unknown": float(masked_l1(c_prior[i:i+1], target[i:i+1], mask[i:i+1]).item()),
                "mae_pred_unknown": float(masked_l1(comp_rgb[i:i+1], target[i:i+1], mask[i:i+1]).item()),
                "mae_cprior_fg": float(masked_l1(c_prior[i:i+1], target[i:i+1], fg[i:i+1]).item()),
                "mae_pred_fg": float(masked_l1(comp_rgb[i:i+1], target[i:i+1], fg[i:i+1]).item()),
                "mae_raw_pred_fg": float(masked_l1(pred_rgb[i:i+1], target[i:i+1], fg[i:i+1]).item()),
                "worse_frac_unknown": float((worse_unknown * mask[i:i+1]).sum().item() / (mask[i:i+1].sum().item() * 3.0 + 1e-8)),
                "latent_l1_unknown": float(masked_l1(pred_x0[i:i+1], target_latent[i:i+1], mask_lat[i:i+1]).item()),
            }
            rows.append(row)

    summary = {
        key: float(np.mean([r[key] for r in rows]))
        for key in rows[0]
        if key not in {"index", "name", "view_idx"}
    }
    summary["preview_x0_t"] = args.preview_x0_t
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "x0_eval_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "x0_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    controlnet_unwrapped.train()
    print(f"[eval] x0 summary: {summary}")
    return {"summary": summary, "rows": rows}


def _write_experiment_summary(out_dir: Path, args, summary: dict, train_names, eval_names) -> None:
    train_label = "all" if train_names is None else ", ".join(train_names)
    eval_label = train_label if eval_names is None else ", ".join(eval_names)
    (out_dir / "experiment_summary.md").write_text(
        (
            "# Surface-ControlNet surface15 x0 reconstruction\n\n"
            f"Train names: `{train_label}`\n\n"
            f"Eval names: `{eval_label}`\n\n"
            f"Condition mode: `{args.condition_mode}`\n\n"
            f"Mask mode: `{args.mask_mode}`\n\n"
            f"Timestep range: `{args.t_min}..{args.t_max if args.t_max is not None else 'end'}`\n\n"
            "Loss:\n"
            f"- unknown noise weight: `{args.unknown_loss_weight}`\n"
            f"- lambda known latent: `{args.lambda_known_latent}`\n"
            f"- lambda x0 unknown: `{args.lambda_x0_unknown}`\n"
            f"- lambda RGB unknown: `{args.lambda_rgb_unknown}`\n"
            f"- lambda gradient unknown: `{args.lambda_grad_unknown}`\n\n"
            f"- lambda no-worse unknown: `{args.lambda_no_worse_unknown}`\n"
            f"- lambda view no-worse unknown: `{args.lambda_view_no_worse_unknown}`\n"
            f"- no-worse margin: `{args.no_worse_margin}`\n\n"
            "Final x0 eval:\n"
            f"- unknown MAE: c_prior={summary['mae_cprior_unknown']:.6f}, pred={summary['mae_pred_unknown']:.6f}\n"
            f"- foreground MAE: c_prior={summary['mae_cprior_fg']:.6f}, composite_pred={summary['mae_pred_fg']:.6f}\n"
            f"- raw foreground MAE before known-region composite: {summary.get('mae_raw_pred_fg', 0.0):.6f}\n"
            f"- worse fraction in unknown: {summary.get('worse_frac_unknown', 0.0):.6f}\n"
            f"- latent unknown L1: {summary['latent_l1_unknown']:.6f}\n\n"
            "Artifacts:\n"
            "- `previews/step_*.png`: c_prior | mask | pred_x0_rgb or pipeline result | target | optional error\n"
            "- `x0_eval_metrics.csv`: final per-view x0 reconstruction metrics\n"
            "- `x0_eval_summary.json`: final aggregate x0 reconstruction metrics\n"
            "- `checkpoints/final/`: final ControlNet checkpoint\n"
        ),
        encoding="utf-8",
    )


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Train Surface-ControlNet for texture inpainting.")

    # Data
    parser.add_argument("--data-root", default="datasets/surface_texture_adapter/04_gso_full",
                        help="Directory containing *_training_buffers/ subdirs.")
    parser.add_argument("--res",       type=int, default=512,
                        help="Training / inference resolution.")
    parser.add_argument("--mask-mode", choices=["foreground", "unknown"], default="foreground",
                        help="foreground = repaint whole object; unknown = repaint only non-known foreground pixels.")
    parser.add_argument("--condition-mode", choices=sorted(CONDITION_CHANNELS), default="cprior",
                        help="cprior = 3ch condition; surface15 = c_prior+sparse/masks/depth/normal/visibility/confidence.")
    parser.add_argument("--names", nargs="*", default=None,
                        help="Optional object names for training. Overrides --overfit-name when provided.")
    parser.add_argument("--eval-names", nargs="*", default=None,
                        help="Optional object names for final x0 eval / held-out eval.")

    # Overfit mode
    parser.add_argument("--overfit",      action="store_true",
                        help="Overfit on a single object (sanity check).")
    parser.add_argument("--overfit-name", default="Squirrel",
                        help="Object name to use for overfit sanity check.")

    # Model
    parser.add_argument("--base-model-id", default="runwayml/stable-diffusion-inpainting")
    parser.add_argument("--resume", default=None,
                        help="Path to a saved ControlNet checkpoint directory to resume from.")

    # Training
    parser.add_argument("--max-steps",     type=int,   default=10000)
    parser.add_argument("--batch-size",    type=int,   default=2)
    parser.add_argument("--lr",            type=float, default=1e-5)
    parser.add_argument("--weight-decay",  type=float, default=1e-2)
    parser.add_argument("--lr-scheduler",  default="constant_with_warmup")
    parser.add_argument("--warmup-steps",  type=int,   default=200)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--mixed-precision", default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--num-workers",   type=int,   default=4)
    parser.add_argument("--latent-start", choices=["target", "cprior"], default="target",
                        help="target = standard diffusion training; cprior = train the real img2img path from c_prior latent to target x0.")
    parser.add_argument("--t-min", type=int, default=0,
                        help="Smallest diffusion timestep sampled during training.")
    parser.add_argument("--t-max", type=int, default=None,
                        help="Largest diffusion timestep sampled during training. Default uses all timesteps.")
    parser.add_argument("--unknown-loss-weight", type=float, default=1.0,
                        help="Noise-prediction loss multiplier inside the inpaint/unknown mask.")
    parser.add_argument("--lambda-known-latent", type=float, default=0.0,
                        help="Latent x0 anchor on known pixels to discourage overwriting c_prior/known texture.")
    parser.add_argument("--lambda-x0-unknown", type=float, default=0.0,
                        help="Latent x0 L1 reconstruction loss inside unknown mask.")
    parser.add_argument("--lambda-rgb-unknown", type=float, default=0.0,
                        help="Decoded RGB L1 reconstruction loss inside unknown mask. More expensive than latent x0 loss.")
    parser.add_argument("--lambda-grad-unknown", type=float, default=0.0,
                        help="Decoded RGB Sobel-gradient L1 loss inside unknown mask to preserve stripes and fabric detail.")
    parser.add_argument("--lambda-no-worse-unknown", type=float, default=0.0,
                        help="Penalize unknown pixels where decoded RGB is worse than c_prior against GT.")
    parser.add_argument("--lambda-view-no-worse-unknown", type=float, default=0.0,
                        help="Penalize a view when its mean unknown RGB error is worse than c_prior.")
    parser.add_argument("--no-worse-margin", type=float, default=0.0,
                        help="Tolerance margin for no-worse-than-cprior loss in RGB [-1,1] space.")

    # Output & logging
    parser.add_argument("--output-dir",   default="output/surface_controlnet_v2")
    parser.add_argument("--log-every",    type=int, default=50)
    parser.add_argument("--save-every",   type=int, default=1000)
    parser.add_argument("--preview-every",type=int, default=500)
    parser.add_argument("--preview-strength", type=float, default=1.0)
    parser.add_argument("--preview-steps", type=int, default=20)
    parser.add_argument("--preview-guidance-scale", type=float, default=7.5)
    parser.add_argument("--preview-control-scale", type=float, default=1.0)
    parser.add_argument("--preview-prompt", default="")
    parser.add_argument("--preview-negative-prompt", default="")
    parser.add_argument("--preview-x0-t", type=int, default=50,
                        help="Timestep used for x0 reconstruction previews/eval when condition_mode is surface15.")
    parser.add_argument("--preview-seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true",
                        help="Load model/data and save one preview without training.")
    parser.add_argument("--log-tb",       action="store_true")

    args = parser.parse_args()

    # Adjust defaults for overfit mode
    if args.overfit:
        args.output_dir   = args.output_dir.rstrip("/") + "_overfit"
        args.max_steps    = args.max_steps if args.max_steps != 10000 else 500
        args.log_every    = 10
        args.save_every   = 100
        args.preview_every= 50

    print("=" * 60)
    print("Surface-ControlNet Training")
    print(f"  data_root  : {args.data_root}")
    print(f"  output_dir : {args.output_dir}")
    print(f"  resolution : {args.res}")
    print(f"  max_steps  : {args.max_steps}")
    print(f"  batch_size : {args.batch_size}  (effective: {args.batch_size * args.gradient_accumulation_steps})")
    print(f"  lr         : {args.lr}")
    print(f"  t_range    : {args.t_min}..{args.t_max if args.t_max is not None else 'end'}")
    print(f"  loss       : unknown_weight={args.unknown_loss_weight}, "
          f"lambda_known_latent={args.lambda_known_latent}, "
          f"lambda_x0_unknown={args.lambda_x0_unknown}, "
          f"lambda_rgb_unknown={args.lambda_rgb_unknown}, "
          f"lambda_grad_unknown={args.lambda_grad_unknown}, "
          f"lambda_no_worse_unknown={args.lambda_no_worse_unknown}, "
          f"lambda_view_no_worse_unknown={args.lambda_view_no_worse_unknown}")
    print(f"  overfit    : {args.overfit}" + (f" ({args.overfit_name})" if args.overfit else ""))
    print(f"  mask_mode  : {args.mask_mode}")
    print(f"  condition  : {args.condition_mode} ({CONDITION_CHANNELS[args.condition_mode]}ch)")
    print("=" * 60)

    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
