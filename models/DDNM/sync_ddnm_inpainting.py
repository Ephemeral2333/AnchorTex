"""Synchronized multi-view DDNM inpainting (SyncMVD-style, pixel space).

Instead of inpainting each view independently and fusing afterwards, all views
are denoised together: at every denoising step the per-view x0 predictions are
splatted onto a shared UV texture (weighted by normal-view cosine), aggregated,
and sampled back to each view. This forces cross-view consensus during
generation. Synchronization is strong in early (high-noise) steps and decays in
late steps to preserve high-frequency detail. DDNM data consistency (known
point-cloud pixels) is applied per view after synchronization, so the projected
point colors always stay anchored.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from models.DDNM.datasets import data_transform, inverse_data_transform
from models.DDNM.guided_diffusion.diffusion import compute_alpha, get_schedule_jump


def _splat_offsets(radius: int) -> list[tuple[int, int]]:
    offsets = [(0, 0)]
    for d in range(1, radius + 1):
        offsets.extend([(d, 0), (-d, 0), (0, d), (0, -d), (d, d), (d, -d), (-d, d), (-d, -d)])
    return offsets


@torch.no_grad()
def build_sync_context(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    f_normals: torch.Tensor,
    xatlas_dict: dict,
    cams,
    base_dirs: torch.Tensor,
    res: int,
    glctx,
    cfg: dict | None = None,
) -> dict:
    """Precompute per-view screen->UV scatter/gather indices and view weights.

    Raster maps from nvdiffrast are y-up while the sparse/inpainted images are
    y-down, so all raster-derived maps are flipped vertically once here; the
    denoising loop then operates purely in image orientation.
    """
    from pointdreamer.screen_splat_surface import make_uv_raster_with_faces

    cfg = dict(cfg or {})
    tex_res = int(cfg.get("tex_res", 512))
    splat_radius = int(cfg.get("splat_radius", 1))
    view_weight_power = float(cfg.get("view_weight_power", 1.5))
    min_view_weight = float(cfg.get("min_view_weight", 0.02))

    device = vertices.device
    uv_map, hard_mask, face_idx = make_uv_raster_with_faces(vertices, faces, xatlas_dict, cams, res, glctx)
    uv_map = torch.flip(uv_map, [1])
    hard_mask = torch.flip(hard_mask, [1])
    face_idx = torch.flip(face_idx, [1])

    normals = F.normalize(f_normals.float().to(device), dim=1)
    dirs = F.normalize(base_dirs.float().to(device), dim=1)

    pix_index = []
    tex_x = []
    tex_y = []
    weights = []
    for v in range(len(cams)):
        idx = hard_mask[v].reshape(-1).nonzero(as_tuple=False).squeeze(1)
        uv = uv_map[v].reshape(-1, 2)[idx] % 1.0
        x = (uv[:, 0] * (tex_res - 1)).round().long().clamp(0, tex_res - 1)
        y = ((1.0 - uv[:, 1]) * (tex_res - 1)).round().long().clamp(0, tex_res - 1)
        fi = face_idx[v].reshape(-1)[idx].clamp_min(0)
        w = (normals[fi] @ dirs[v]).clamp_min(min_view_weight).pow(view_weight_power)
        pix_index.append(idx + v * res * res)
        tex_x.append(x)
        tex_y.append(y)
        weights.append(w)

    tex_x = torch.cat(tex_x)
    tex_y = torch.cat(tex_y)
    tex_indices = []
    for dy, dx in _splat_offsets(splat_radius):
        xx = (tex_x + dx).clamp(0, tex_res - 1)
        yy = (tex_y + dy).clamp(0, tex_res - 1)
        tex_indices.append((yy * tex_res + xx).contiguous())

    return {
        "pix_index": torch.cat(pix_index).contiguous(),
        "tex_indices": tex_indices,  # tex_indices[0] is the center texel per pixel
        "weights": torch.cat(weights).unsqueeze(1).contiguous(),
        "tex_res": tex_res,
        "num_views": len(cams),
        "res": res,
        "strength": float(cfg.get("strength", 1.0)),
        "decay_start": float(cfg.get("decay_start", 0.7)),
        "s_end": float(cfg.get("s_end", 0.0)),
        "hard_mask": hard_mask,  # [N,res,res] bool, image orientation (for callers)
    }


def sync_strength(timestep: int, total_timesteps: int, ctx: dict) -> float:
    """Sync weight for the current (scaled) diffusion timestep.

    progress runs 0 -> 1 over the reverse trajectory. Full strength until
    `decay_start`, then cosine decay to `s_end` to let per-view high-frequency
    detail survive the final steps.
    """
    import math

    progress = 1.0 - timestep / float(total_timesteps)
    strength = ctx["strength"]
    decay_start = ctx["decay_start"]
    s_end = ctx["s_end"]
    if progress <= decay_start:
        return strength
    span = max(1.0 - decay_start, 1e-6)
    ramp = (progress - decay_start) / span  # 0 -> 1
    return s_end + (strength - s_end) * 0.5 * (1.0 + math.cos(math.pi * min(ramp, 1.0)))


@torch.no_grad()
def sync_aggregate(x0: torch.Tensor, ctx: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Splat per-view x0 to the shared UV texture and gather back per pixel.

    Returns (synced_pixel_colors [M,3], texture [T*T,3]). Every gathered texel
    is guaranteed painted because each pixel's own center texel is part of its
    splat footprint.
    """
    tex_res = ctx["tex_res"]
    weights = ctx["weights"]
    cols = x0.permute(0, 2, 3, 1).reshape(-1, 3)[ctx["pix_index"]]
    accum = torch.zeros((tex_res * tex_res, 3), device=x0.device, dtype=x0.dtype)
    counts = torch.zeros((tex_res * tex_res, 1), device=x0.device, dtype=x0.dtype)
    wcols = cols * weights
    for tex_idx in ctx["tex_indices"]:
        accum.index_add_(0, tex_idx, wcols)
        counts.index_add_(0, tex_idx, weights)
    tex = accum / counts.clamp_min(1e-8)
    return tex[ctx["tex_indices"][0]], tex


def _apply_sync(x0: torch.Tensor, ctx: dict, s: float) -> tuple[torch.Tensor, torch.Tensor]:
    synced, tex = sync_aggregate(x0, ctx)
    flat = x0.permute(0, 2, 3, 1).reshape(-1, 3)
    fg = ctx["pix_index"]
    flat[fg] = (1.0 - s) * flat[fg] + s * synced
    out = flat.reshape(x0.shape[0], x0.shape[2], x0.shape[3], 3).permute(0, 3, 1, 2)
    return out, tex


def _model_forward(model, xt, t, adapter, adapter_conditions, adapter_strength, micro_batch):
    ets = []
    for k in range(0, xt.shape[0], micro_batch):
        et = model(xt[k:k + micro_batch], t[k:k + micro_batch])
        if et.size(1) == 6:
            et = et[:, :3]
        ets.append(et.float())
    et = torch.cat(ets, dim=0)
    if adapter is not None and adapter_conditions is not None:
        et = et + float(adapter_strength) * adapter(xt.float(), t.long(), adapter_conditions.float())
    return et


def _save_debug_texture(tex: torch.Tensor, tex_res: int, step: int, debug_dir: str) -> None:
    import numpy as np
    import PIL.Image

    img = ((tex.reshape(tex_res, tex_res, 3) + 1.0) / 2.0).clamp(0, 1)
    arr = (img.detach().cpu().numpy() * 255).astype(np.uint8)
    os.makedirs(debug_dir, exist_ok=True)
    PIL.Image.fromarray(arr, "RGB").save(os.path.join(debug_dir, f"sync_tex_t{step:04d}.png"))


@torch.no_grad()
def synchronized_ddnm_inpainting(
    runner,
    model,
    masked_imgs: torch.Tensor,
    masks: torch.Tensor,
    sync_ctx: dict,
    adapter=None,
    adapter_conditions: torch.Tensor | None = None,
    adapter_strength: float = 1.0,
    micro_batch: int = 8,
    debug_dir: str | None = None,
    debug_every: int = 0,
) -> torch.Tensor:
    """DDNM inpainting over all views jointly with per-step UV synchronization.

    :param runner: models.DDNM.guided_diffusion.diffusion.Diffusion instance
    :param masked_imgs: [N,3,H,W] float in [0,1] (sparse projected images)
    :param masks: [N,1,H,W] or [N,3,H,W] float, 1 = known pixel
    :return: [N,3,H,W] float in [0,1]
    """
    args, config = runner.args, runner.config
    device = runner.device

    n_views = masked_imgs.shape[0]
    x_orig = data_transform(config, masked_imgs.to(device).float())
    mask = masks.to(device).float()
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    mask = mask[:, :1]

    y = x_orig * mask
    sigma_y = 2 * args.sigma_y

    x = torch.randn_like(x_orig)
    total_timesteps = config.diffusion.num_diffusion_timesteps
    skip = total_timesteps // config.time_travel.T_sampling
    times = get_schedule_jump(
        config.time_travel.T_sampling,
        config.time_travel.travel_length,
        config.time_travel.travel_repeat,
    )
    time_pairs = list(zip(times[:-1], times[1:]))

    xs = [x]
    x0_preds = []
    step_count = 0
    for i, j in time_pairs:
        i, j = i * skip, j * skip
        if j < 0:
            j = -1

        if j < i:  # normal sampling
            t = (torch.ones(n_views) * i).to(device)
            next_t = (torch.ones(n_views) * j).to(device)
            at = compute_alpha(runner.betas, t.long())
            at_next = compute_alpha(runner.betas, next_t.long())
            sigma_t = (1 - at_next ** 2).sqrt()
            xt = xs[-1].to(device)

            et = _model_forward(model, xt, t, adapter, adapter_conditions, adapter_strength, micro_batch)

            # Eq. 12
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()

            # cross-view synchronization on the x0 prediction
            s = sync_strength(i, total_timesteps, sync_ctx)
            if s > 0:
                x0_t, tex = _apply_sync(x0_t, sync_ctx, s)
                if debug_dir and debug_every > 0 and step_count % debug_every == 0:
                    _save_debug_texture(tex, sync_ctx["tex_res"], i, debug_dir)

            # Eq. 19
            if (sigma_t >= at_next * sigma_y).all():
                lambda_t = 1.0
                gamma_t = (sigma_t ** 2 - (at_next * sigma_y) ** 2).sqrt()
            else:
                lambda_t = sigma_t / (at_next * sigma_y)
                gamma_t = 0.0

            # Eq. 17 (A = Ap = multiply by known mask)
            x0_t_hat = x0_t - lambda_t * ((x0_t * mask) - y)

            eta = args.eta
            c1 = (1 - at_next).sqrt() * eta
            c2 = (1 - at_next).sqrt() * ((1 - eta ** 2) ** 0.5)
            xt_next = at_next.sqrt() * x0_t_hat + gamma_t * (c1 * torch.randn_like(x0_t) + c2 * et)

            x0_preds.append(x0_t.to("cpu"))
            xs.append(xt_next.to("cpu"))
            step_count += 1
        else:  # time-travel back
            next_t = (torch.ones(n_views) * j).to(device)
            at_next = compute_alpha(runner.betas, next_t.long())
            x0_t = x0_preds[-1].to(device)
            xt_next = at_next.sqrt() * x0_t + torch.randn_like(x0_t) * (1 - at_next).sqrt()
            xs.append(xt_next.to("cpu"))

    out = inverse_data_transform(config, xs[-1].to(device))
    return out
