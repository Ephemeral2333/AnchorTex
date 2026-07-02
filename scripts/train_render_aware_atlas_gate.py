#!/usr/bin/env python3
"""Train a no-target render-aware atlas gate.

This is a larger experiment than the earlier view-level write gate: training
uses official 20-view camera renders as the loss, while held-out inference only
uses no-target atlas evidence for that object.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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

import kaolin as kal  # noqa: E402
import nvdiffrast.torch as dr  # noqa: E402

from demo import save_textured_mesh  # noqa: E402
from pointdreamer.screen_splat_surface import make_uv_raster_with_faces, screen_splat_fuse  # noqa: E402
from scripts.benchmark_surface_fusion import load_fixed_inputs  # noqa: E402
from scripts.screen_splat_texture_bake import load_views  # noqa: E402
from utils.camera_utils import create_cameras, render_textured_mesh  # noqa: E402

try:
    import lpips  # type: ignore
except Exception:  # pragma: no cover - optional experiment dependency
    lpips = None


DEFAULT_OUT = "output/10_大狠劲视觉补图/165_RenderAwareAtlasGateFull54"
DEFAULT_SOURCE_BATCH = "output/10_大狠劲视觉补图/163_SurfaceWriteGateFull54Official/screen_splat_full54_288_writegate_s1200_size256_dual_bce100"
DEFAULT_BASELINE_BATCH = "output/10_大狠劲视觉补图/161_ScreenSplatFull54MipmapOfficial/screen_splat_full54_1024"
DEFAULT_ANCHOR_ROOT = "output/10_大狠劲视觉补图/164_WriteGateBlendSweep/official_eval_full54_writegate_s1200_size256_dual_bce100_168_bicubic"
DEFAULT_VIEW_ROOT = "output/10_大狠劲视觉补图/98_SCN45DirectX0_Full54Views"
DEFAULT_GT_RENDER_ROOT = "datasets/google_scanned_objects/rendered_imgs/google_scanned_objects"


@dataclass
class ObjectPaths:
    name: str
    source_run: Path
    baseline_run: Path | None
    anchor_models: Path
    views_dir: Path
    gt_render_dir: Path


@dataclass
class ObjectExample:
    paths: ObjectPaths
    features: torch.Tensor
    candidates: torch.Tensor
    anchor: torch.Tensor
    valid: torch.Tensor
    uv_map: torch.Tensor
    render_mask: torch.Tensor
    target: torch.Tensor
    target_grad: torch.Tensor
    anchor_render: torch.Tensor
    anchor_grad: torch.Tensor
    fixed: tuple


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


class RenderAwareAtlasGate(nn.Module):
    def __init__(self, in_channels: int, candidate_count: int, width: int, max_delta: float) -> None:
        super().__init__()
        self.max_delta = float(max_delta)
        self.candidate_count = int(candidate_count)
        self.stem = nn.Conv2d(in_channels, width, 3, padding=1)
        self.body = nn.Sequential(
            ResBlock(width),
            ResBlock(width),
            ResBlock(width),
            ResBlock(width),
            nn.GroupNorm(8, width),
            nn.SiLU(),
        )
        self.mix_head = nn.Conv2d(width, candidate_count, 1)
        self.residual_head = nn.Conv2d(width, 3, 1)
        self.residual_gate_head = nn.Conv2d(width, 1, 1)

    def forward(self, features: torch.Tensor, candidates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body(self.stem(features))
        mix = torch.softmax(self.mix_head(h), dim=1)
        mixed = (mix[:, :, None] * candidates).sum(dim=1)
        residual = torch.tanh(self.residual_head(h)) * self.max_delta
        residual_gate = torch.sigmoid(self.residual_gate_head(h))
        pred = (mixed + residual_gate * residual).clamp(0.0, 1.0)
        return pred, mix, residual_gate, residual


def find_run(batch_root: Path, object_name: str) -> Path | None:
    exact = [p for p in batch_root.iterdir() if p.is_dir() and p.name.startswith(f"{object_name}_")]
    if not exact:
        return None
    exact.sort(key=lambda p: len(p.name))
    return exact[0]


def list_objects(source_batch: Path, anchor_root: Path, names: list[str] | None) -> list[str]:
    anchor_cls = anchor_root / "meshes" / "google_scanned_objects"
    if not anchor_cls.exists():
        raise FileNotFoundError(f"Missing anchor class root: {anchor_cls}")
    available = []
    requested = set(names) if names else None
    for obj_dir in sorted(anchor_cls.iterdir()):
        if not obj_dir.is_dir():
            continue
        name = obj_dir.name
        if requested is not None and name not in requested:
            continue
        if find_run(source_batch, name) is None:
            continue
        available.append(name)
    return available


def load_rgb(path: Path, size: int | None, background: tuple[int, int, int] | None = None) -> torch.Tensor:
    rgba = Image.open(path).convert("RGBA")
    arr = np.asarray(rgba).astype(np.uint8)
    rgb = arr[..., :3].copy()
    if background is not None:
        alpha = arr[..., 3] == 0
        rgb[alpha] = np.array(background, dtype=np.uint8)
    image = Image.fromarray(rgb, mode="RGB")
    if size is not None and image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    data = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(data).permute(2, 0, 1)


def load_atlas_internal(path: Path, size: int, device: torch.device) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(image).astype(np.float32) / 255.0
    # Project save_textured_mesh writes the atlas vertically flipped for viewers.
    arr = np.flipud(arr).copy()
    return torch.from_numpy(arr).to(device).permute(2, 0, 1)


def save_internal_atlas(atlas_chw: torch.Tensor, path: Path) -> None:
    arr = atlas_chw.detach().cpu().permute(1, 2, 0).numpy().clip(0.0, 1.0)
    arr = np.flipud(arr).copy()
    Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(path)


def resize_chw(t: torch.Tensor, size: int, mode: str = "bilinear") -> torch.Tensor:
    if t.shape[-2:] == (size, size):
        return t.float()
    kwargs = {"mode": mode}
    if mode != "nearest":
        kwargs["align_corners"] = False
    return F.interpolate(t.float().unsqueeze(0), size=(size, size), **kwargs).squeeze(0)


def image_grad_chw(rgb: torch.Tensor) -> torch.Tensor:
    gray = rgb.mean(dim=0, keepdim=True)
    gx = F.pad((gray[:, :, 1:] - gray[:, :, :-1]).abs(), (0, 1, 0, 0))
    gy = F.pad((gray[:, 1:, :] - gray[:, :-1, :]).abs(), (0, 0, 0, 1))
    grad = gx + gy
    scale = grad.flatten().quantile(0.90).clamp_min(1e-4)
    return (grad / scale).clamp(0.0, 2.0) / 2.0


def sobel_batch(images: torch.Tensor) -> torch.Tensor:
    gray = images.mean(dim=1, keepdim=True)
    kx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=images.device).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=images.device).view(1, 1, 3, 3) / 4.0
    return torch.cat([F.conv2d(gray, kx, padding=1), F.conv2d(gray, ky, padding=1)], dim=1)


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def ssim_loss(rendered: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = F.avg_pool2d(rendered, kernel_size=11, stride=1, padding=5)
    mu_y = F.avg_pool2d(target, kernel_size=11, stride=1, padding=5)
    sigma_x = F.avg_pool2d(rendered * rendered, kernel_size=11, stride=1, padding=5) - mu_x * mu_x
    sigma_y = F.avg_pool2d(target * target, kernel_size=11, stride=1, padding=5) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(rendered * target, kernel_size=11, stride=1, padding=5) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)).clamp_min(1e-6)
    loss = (1.0 - score).mean(dim=1, keepdim=True)
    if mask is None:
        return loss.mean()
    return masked_mean(loss, mask)


def render_atlas(atlas_bchw: torch.Tensor, uv_map: torch.Tensor, render_mask: torch.Tensor | None = None) -> torch.Tensor:
    rendered = []
    for i in range(uv_map.shape[0]):
        grid = (uv_map[i].unsqueeze(0) % 1.0) * 2.0 - 1.0
        grid[..., 1] = -grid[..., 1]
        image = F.grid_sample(atlas_bchw, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
        image = torch.flip(image, dims=[1])
        rendered.append(image)
    out = torch.stack(rendered)
    if render_mask is not None:
        green = torch.tensor([0.0, 1.0, 0.0], device=out.device).view(1, 3, 1, 1)
        out = torch.where(render_mask > 0.5, out, green)
    return out


def make_official_uv_maps(vertices, faces, uvs, face_uvs_idx, res: int, device: torch.device, glctx):
    cams, _base_dirs, _eyes, _ups = create_cameras(num_views=20, distance=1.6, res=res, distribution="self_defined", device=device)
    uvs_pad = F.pad(uvs.unsqueeze(0).to(device), (0, 0, 0, 1))
    face_uvs_idx = face_uvs_idx.to(device).long().clone()
    face_uvs_idx[face_uvs_idx == -1] = uvs_pad.shape[1] - 1
    pos = torch.zeros((len(cams), vertices.shape[0], 4), device=device)
    for i, cam in enumerate(cams):
        pos[i] = F.pad(cam.transform(vertices.unsqueeze(0)), (0, 1), value=1.0).contiguous()
    rast = dr.rasterize(glctx, pos, faces.int(), resolution=[res, res], grad_db=False)[0]
    hard_mask = (rast[..., -1:] != 0).float()
    uv_map = dr.interpolate(uvs_pad, rast, face_uvs_idx.int())[0]
    return uv_map.detach(), torch.flip(hard_mask.permute(0, 3, 1, 2), dims=[2]).detach()


def load_gt_official_views(gt_render_dir: Path, res: int, device: torch.device) -> torch.Tensor:
    views = []
    for i in range(20):
        path = gt_render_dir / f"albedo_{i + 1:03d}.png"
        views.append(load_rgb(path, res, background=(0, 255, 0)))
    return torch.stack(views).to(device)


def load_valid_mask(source_run: Path, train_res: int, device: torch.device) -> torch.Tensor:
    xatlas_files = sorted((source_run / "geo").glob("xatlas_*.pth"))
    if not xatlas_files:
        raise FileNotFoundError(f"Missing xatlas under {source_run / 'geo'}")
    xatlas = torch.load(xatlas_files[-1], map_location=device)
    mask = xatlas["mask"]
    if mask.dim() == 4:
        mask = mask[0, :, :, 0]
    elif mask.dim() == 3:
        mask = mask[0]
    mask = mask.float()[None].to(device)
    return resize_chw(mask, train_res, "nearest").clamp(0, 1)


def copy_obj_files(src_models: Path, dst_models: Path) -> None:
    dst_models.mkdir(parents=True, exist_ok=True)
    for name in ["model_normalized.obj", "model_normalized.mtl"]:
        shutil.copy2(src_models / name, dst_models / name)


def render_official_lowres(mesh_dir: Path, out_dir: Path, device: torch.device, glctx, res: int = 512) -> None:
    cams, _base_dirs, _eyes, _ups = create_cameras(num_views=20, distance=1.6, res=res, distribution="self_defined", device=device)
    out_dir.mkdir(parents=True, exist_ok=True)
    render_textured_mesh(
        str(mesh_dir / "model_normalized.obj"),
        cams,
        device,
        str(out_dir),
        glctx,
        save=True,
        normalize_mesh=True,
        light_dirs=None,
    )


def build_splat_evidence(paths: ObjectPaths, out_dir: Path, train_res: int, device: torch.device, glctx) -> torch.Tensor:
    cache = out_dir / "evidence" / paths.name / f"cprior_screen_splat_{train_res}.png"
    if cache.exists():
        return load_atlas_internal(cache, train_res, device)
    fixed = load_fixed_inputs(paths.source_run, device)
    cfg, _coords, _colors, vertices, faces, f_normals, xatlas, _camera_info = fixed
    cams, base_dirs, _eyes, _ups = create_cameras(cfg.view_num, 1.6, cfg.cam_res, cfg.camera_distribution, device)
    uv_map, hard_mask, face_idx = make_uv_raster_with_faces(vertices, faces, xatlas, cams, cfg.res, glctx)
    images = load_views(paths.views_dir, "c_prior", cfg.view_num, cfg.res, device)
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
        conflict_tau=0.04,
        uv_map=uv_map,
        hard_mask=hard_mask,
        face_idx=face_idx,
    )
    atlas_chw = atlas.permute(2, 0, 1)
    atlas_chw = resize_chw(atlas_chw, train_res, "bilinear")
    cache.parent.mkdir(parents=True, exist_ok=True)
    save_internal_atlas(atlas_chw, cache)
    return atlas_chw


def object_paths(args: argparse.Namespace, name: str) -> ObjectPaths:
    source_batch = Path(args.source_batch)
    baseline_batch = Path(args.baseline_batch)
    anchor_root = Path(args.anchor_root)
    view_root = Path(args.view_root)
    gt_root = Path(args.gt_render_root)
    source_run = find_run(source_batch, name)
    if source_run is None:
        raise FileNotFoundError(f"Missing source run for {name} in {source_batch}")
    baseline_run = find_run(baseline_batch, name) if baseline_batch.exists() else None
    anchor_models = anchor_root / "meshes" / "google_scanned_objects" / name / "models"
    views_dir = view_root / name / "views"
    gt_render_dir = gt_root / name
    for path in [anchor_models, views_dir, gt_render_dir]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
    return ObjectPaths(name, source_run, baseline_run, anchor_models, views_dir, gt_render_dir)


def make_example(paths: ObjectPaths, args: argparse.Namespace, out_dir: Path, device: torch.device, glctx) -> ObjectExample:
    fixed = load_fixed_inputs(paths.source_run, device)
    cfg, _coords, _colors, vertices, faces, _f_normals, xatlas, _camera_info = fixed
    uv_map, render_mask = make_official_uv_maps(
        vertices,
        faces,
        xatlas["uvs"].to(device),
        xatlas["mesh_tex_idx"].to(device),
        args.render_res,
        device,
        glctx,
    )
    target = load_gt_official_views(paths.gt_render_dir, args.render_res, device)
    target_grad = sobel_batch(target).detach()
    valid = load_valid_mask(paths.source_run, args.train_res, device)

    atlas_items: list[tuple[str, torch.Tensor]] = []
    anchor = load_atlas_internal(paths.anchor_models / "model_normalized.png", args.train_res, device)
    atlas_items.append(("anchor", anchor))

    source_png = paths.source_run / "models" / "model_normalized_before_mipmap.png"
    if not source_png.exists():
        source_png = paths.source_run / "models" / "model_normalized.png"
    writegate_hi = load_atlas_internal(source_png, args.train_res, device)
    atlas_items.append(("writegate_hi", writegate_hi))

    if paths.baseline_run is not None:
        baseline = load_atlas_internal(paths.baseline_run / "models" / "model_normalized.png", args.train_res, device)
        atlas_items.append(("screen_splat_hi", baseline))

    cprior = build_splat_evidence(paths, out_dir, args.train_res, device, glctx)
    atlas_items.append(("cprior", cprior))

    candidates = torch.stack([t for _name, t in atlas_items], dim=0)
    derived: list[torch.Tensor] = []
    derived.append((writegate_hi - anchor).abs())
    derived.append((cprior - anchor).abs())
    if paths.baseline_run is not None:
        derived.append((atlas_items[2][1] - anchor).abs())
    derived.append(image_grad_chw(anchor))
    derived.append(image_grad_chw(writegate_hi))
    derived.append(image_grad_chw(cprior))
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, args.train_res, device=device),
        torch.linspace(-1.0, 1.0, args.train_res, device=device),
        indexing="ij",
    )
    derived.extend([xx[None], yy[None], valid])
    features = torch.cat([candidates.flatten(0, 1), *derived], dim=0)
    anchor_render = render_atlas(anchor[None], uv_map, render_mask).detach()
    anchor_grad = sobel_batch(anchor_render).detach()
    return ObjectExample(
        paths=paths,
        features=features.detach(),
        candidates=candidates.detach(),
        anchor=anchor.detach(),
        valid=valid.detach(),
        uv_map=uv_map.detach(),
        render_mask=render_mask.detach(),
        target=target.detach(),
        target_grad=target_grad.detach(),
        anchor_render=anchor_render.detach(),
        anchor_grad=anchor_grad.detach(),
        fixed=fixed,
    )


def render_metrics(rendered: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    err = (rendered - target).abs().mean(dim=1, keepdim=True)
    obj_l1 = masked_mean(err, mask)
    mse = masked_mean((rendered - target).pow(2).mean(dim=1, keepdim=True), mask)
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-10))
    grad = masked_mean((sobel_batch(rendered) - sobel_batch(target)).abs().mean(dim=1, keepdim=True), mask)
    return {"render_obj_l1": float(obj_l1.item()), "render_obj_psnr": float(psnr.item()), "render_grad_l1": float(grad.item())}


def train_one_loo(
    eval_name: str,
    examples: dict[str, ObjectExample],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    glctx,
) -> dict:
    train_names = [name for name in examples if name != eval_name]
    eval_example = examples[eval_name]
    loo_dir = out_dir / f"loo_{eval_name}"
    loo_dir.mkdir(parents=True, exist_ok=True)
    model = RenderAwareAtlasGate(
        in_channels=eval_example.features.shape[0],
        candidate_count=eval_example.candidates.shape[0],
        width=args.width,
        max_delta=args.max_delta,
    ).to(device)
    lpips_loss_fn = None
    if args.lpips_weight > 0:
        if lpips is None:
            raise RuntimeError("lpips is not available but --lpips-weight > 0.")
        lpips_loss_fn = lpips.LPIPS(net="vgg").to(device).eval()
        for param in lpips_loss_fn.parameters():
            param.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rows = []
    for step in range(1, args.steps + 1):
        name = random.choice(train_names)
        ex = examples[name]
        features = ex.features[None].to(device)
        candidates = ex.candidates[None].to(device)
        pred, mix, residual_gate, residual = model(features, candidates)
        pred = pred * ex.valid[None] + ex.anchor[None] * (1.0 - ex.valid[None])
        rendered = render_atlas(pred, ex.uv_map, ex.render_mask)
        err = (rendered - ex.target).abs().mean(dim=1, keepdim=True)
        anchor_err = (ex.anchor_render - ex.target).abs().mean(dim=1, keepdim=True)
        photo = masked_mean(err, ex.render_mask)
        no_worse = masked_mean((err - anchor_err + args.no_worse_margin).clamp_min(0.0), ex.render_mask)
        grad = masked_mean((sobel_batch(rendered) - ex.target_grad).abs().mean(dim=1, keepdim=True), ex.render_mask)
        structural = ssim_loss(rendered, ex.target, ex.render_mask) if args.ssim_weight > 0 else rendered.new_tensor(0.0)
        perceptual = rendered.new_tensor(0.0)
        if lpips_loss_fn is not None:
            if args.lpips_views > 0 and args.lpips_views < rendered.shape[0]:
                view_idx = torch.randperm(rendered.shape[0], device=device)[: args.lpips_views]
                lpips_rendered = rendered.index_select(0, view_idx)
                lpips_target = ex.target.index_select(0, view_idx)
            else:
                lpips_rendered = rendered
                lpips_target = ex.target
            perceptual = lpips_loss_fn(lpips_rendered * 2.0 - 1.0, lpips_target * 2.0 - 1.0).mean()
        anchor_delta = ((pred - ex.anchor[None]).abs() * ex.valid[None]).sum() / (ex.valid.sum() * 3).clamp_min(1.0)
        tv = (pred[:, :, 1:] - pred[:, :, :-1]).abs().mean() + (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs().mean()
        gate = (residual_gate * ex.valid[None]).sum() / ex.valid.sum().clamp_min(1.0)
        entropy = -(mix.clamp_min(1e-6) * mix.clamp_min(1e-6).log()).sum(dim=1, keepdim=True)
        entropy = (entropy * ex.valid[None]).sum() / ex.valid.sum().clamp_min(1.0)
        loss = (
            photo
            + args.no_worse_weight * no_worse
            + args.grad_weight * grad
            + args.ssim_weight * structural
            + args.lpips_weight * perceptual
            + args.anchor_weight * anchor_delta
            + args.tv_weight * tv
            + args.gate_weight * gate
            - args.entropy_weight * entropy
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.log_every == 0 or step == 1:
            with torch.no_grad():
                ev_pred, ev_mix, ev_gate, ev_residual = model(eval_example.features[None].to(device), eval_example.candidates[None].to(device))
                ev_pred = ev_pred * eval_example.valid[None] + eval_example.anchor[None] * (1.0 - eval_example.valid[None])
                ev_render = render_atlas(ev_pred, eval_example.uv_map, eval_example.render_mask)
                ev = render_metrics(ev_render, eval_example.target, eval_example.render_mask)
                anchor_ev = render_metrics(eval_example.anchor_render, eval_example.target, eval_example.render_mask)
            row = {
                "step": step,
                "train_object": name,
                "loss": float(loss.item()),
                "photo": float(photo.item()),
                "no_worse": float(no_worse.item()),
                "grad": float(grad.item()),
                "ssim_loss": float(structural.item()),
                "lpips_loss": float(perceptual.item()),
                "anchor_delta": float(anchor_delta.item()),
                "gate": float(gate.item()),
                "entropy": float(entropy.item()),
                "eval_l1": ev["render_obj_l1"],
                "eval_psnr": ev["render_obj_psnr"],
                "eval_grad": ev["render_grad_l1"],
                "anchor_l1": anchor_ev["render_obj_l1"],
                "anchor_psnr": anchor_ev["render_obj_psnr"],
                "eval_l1_delta": ev["render_obj_l1"] - anchor_ev["render_obj_l1"],
                "eval_psnr_delta": ev["render_obj_psnr"] - anchor_ev["render_obj_psnr"],
            }
            rows.append(row)
            print({"loo": eval_name, **row}, flush=True)

    with torch.no_grad():
        pred, mix, residual_gate, residual = model(eval_example.features[None].to(device), eval_example.candidates[None].to(device))
        pred = pred * eval_example.valid[None] + eval_example.anchor[None] * (1.0 - eval_example.valid[None])
        rendered = render_atlas(pred, eval_example.uv_map, eval_example.render_mask)
        final = render_metrics(rendered, eval_example.target, eval_example.render_mask)
        anchor_final = render_metrics(eval_example.anchor_render, eval_example.target, eval_example.render_mask)
        final.update({f"anchor_{k}": v for k, v in anchor_final.items()})
        final["render_obj_l1_delta"] = final["render_obj_l1"] - anchor_final["render_obj_l1"]
        final["render_obj_psnr_delta"] = final["render_obj_psnr"] - anchor_final["render_obj_psnr"]
        final["gate_mean"] = float(((residual_gate * eval_example.valid[None]).sum() / eval_example.valid.sum().clamp_min(1.0)).item())
        final["residual_mean"] = float(((residual.abs() * eval_example.valid[None]).sum() / (eval_example.valid.sum() * 3).clamp_min(1.0)).item())
        mix_mean = (mix * eval_example.valid[None]).sum(dim=(0, 2, 3)) / eval_example.valid.sum().clamp_min(1.0)
        final["mix_mean"] = [float(v) for v in mix_mean.detach().cpu()]

    variant_dir = loo_dir / "renderAwareAtlasGate"
    copy_obj_files(eval_example.paths.anchor_models, variant_dir / "models")
    save_internal_atlas(pred[0], variant_dir / "models" / "model_normalized.png")
    Image.fromarray((residual_gate[0, 0].detach().cpu().numpy().clip(0, 1) * 255.0 + 0.5).astype(np.uint8), mode="L").save(
        variant_dir / "residual_gate.png"
    )
    torch.save({"model": model.state_dict(), "args": vars(args), "eval_name": eval_name}, loo_dir / "checkpoint.pt")
    if rows:
        with (loo_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    render_official_lowres(variant_dir / "models", variant_dir / "official20_rendered_lowres", device, glctx, res=args.official_preview_res)
    make_preview(loo_dir, eval_example, variant_dir)
    final.update({"object_name": eval_name, "variant_dir": str(variant_dir)})
    (loo_dir / "metrics.json").write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print({"eval_final": final}, flush=True)
    return final


def make_preview(loo_dir: Path, example: ObjectExample, variant_dir: Path) -> None:
    labels = [
        ("anchor", example.paths.anchor_models / "model_normalized.png"),
        ("render-aware", variant_dir / "models" / "model_normalized.png"),
        ("writegate-hi", example.paths.source_run / "models" / "model_normalized_before_mipmap.png"),
        ("gate", variant_dir / "residual_gate.png"),
    ]
    cell = 220
    canvas = Image.new("RGB", (cell * len(labels), cell + 28), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for i, (label, path) in enumerate(labels):
        draw.text((i * cell + 8, 8), label, fill=(0, 0, 0), font=font)
        if path.exists():
            image = Image.open(path).convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(image, (i * cell, 28))
    canvas.save(loo_dir / "atlas_preview.png")


def build_official_root(metrics: list[dict], out_dir: Path) -> Path:
    root = out_dir / "official_eval_renderAwareAtlasGate_subset"
    for row in metrics:
        name = row["object_name"]
        src = Path(row["variant_dir"]) / "models"
        dst = root / "meshes" / "google_scanned_objects" / name / "models"
        dst.mkdir(parents=True, exist_ok=True)
        for file_name in ["model_normalized.obj", "model_normalized.mtl", "model_normalized.png"]:
            shutil.copy2(src / file_name, dst / file_name)
    return root


def write_summary(out_dir: Path, metrics: list[dict], args: argparse.Namespace, official_root: Path) -> None:
    if metrics:
        with (out_dir / "loo_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
            writer.writeheader()
            writer.writerows(metrics)
    mean_l1_delta = float(np.mean([m["render_obj_l1_delta"] for m in metrics])) if metrics else math.nan
    mean_psnr_delta = float(np.mean([m["render_obj_psnr_delta"] for m in metrics])) if metrics else math.nan
    lines = [
        "# 165 Render-Aware Atlas Gate",
        "",
        "目标：把网络监督从 view-level gate / atlas-label L1 挪到官方 20-view render-space。LOO 推理不读取 held-out object 的 target/official GT。",
        "",
        "## Proxy Results",
        "",
        "| object | anchor L1 | ours L1 | L1 delta | anchor PSNR | ours PSNR | PSNR delta | gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics:
        lines.append(
            f"| {m['object_name']} | {m['anchor_render_obj_l1']:.6f} | {m['render_obj_l1']:.6f} | "
            f"{m['render_obj_l1_delta']:.6f} | {m['anchor_render_obj_psnr']:.3f} | {m['render_obj_psnr']:.3f} | "
            f"{m['render_obj_psnr_delta']:.3f} | {m['gate_mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"- mean L1 delta: `{mean_l1_delta:.6f}`",
            f"- mean PSNR delta: `{mean_psnr_delta:.3f}`",
            f"- official subset root: `{official_root}`",
            "",
            "只有 official render_meshes.py + run_evaluation.py 过线，才算真实突破。",
        ]
    )
    (out_dir / "experiment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "mean_l1_delta": mean_l1_delta,
                "mean_psnr_delta": mean_psnr_delta,
                "official_root": str(official_root),
                "metrics": metrics,
                "args": vars(args),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-batch", default=DEFAULT_SOURCE_BATCH)
    parser.add_argument("--baseline-batch", default=DEFAULT_BASELINE_BATCH)
    parser.add_argument("--anchor-root", default=DEFAULT_ANCHOR_ROOT)
    parser.add_argument("--view-root", default=DEFAULT_VIEW_ROOT)
    parser.add_argument("--gt-render-root", default=DEFAULT_GT_RENDER_ROOT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--max-objects", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-res", type=int, default=256)
    parser.add_argument("--render-res", type=int, default=192)
    parser.add_argument("--official-preview-res", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-delta", type=float, default=0.08)
    parser.add_argument("--no-worse-weight", type=float, default=1.0)
    parser.add_argument("--no-worse-margin", type=float, default=0.0)
    parser.add_argument("--grad-weight", type=float, default=0.15)
    parser.add_argument("--ssim-weight", type=float, default=0.0)
    parser.add_argument("--lpips-weight", type=float, default=0.0)
    parser.add_argument("--lpips-views", type=int, default=4)
    parser.add_argument("--anchor-weight", type=float, default=0.35)
    parser.add_argument("--tv-weight", type=float, default=0.002)
    parser.add_argument("--gate-weight", type=float, default=0.002)
    parser.add_argument("--entropy-weight", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Render-aware atlas gate requires CUDA/nvdiffrast.")
    glctx = dr.RasterizeCudaContext(device=device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    names = list_objects(Path(args.source_batch), Path(args.anchor_root), args.objects)
    if args.max_objects > 0:
        names = names[: args.max_objects]
    if len(names) < 2:
        raise ValueError("Need at least two objects for LOO training.")
    (out_dir / "objects.json").write_text(json.dumps(names, indent=2), encoding="utf-8")
    print({"objects": len(names), "names": names}, flush=True)

    examples = {}
    for name in names:
        print({"build_example": name}, flush=True)
        paths = object_paths(args, name)
        examples[name] = make_example(paths, args, out_dir, device, glctx)

    metrics = [train_one_loo(name, examples, args, out_dir, device, glctx) for name in names]
    official_root = build_official_root(metrics, out_dir)
    write_summary(out_dir, metrics, args, official_root)
    print(json.dumps({"official_root": str(official_root), "metrics": metrics}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
