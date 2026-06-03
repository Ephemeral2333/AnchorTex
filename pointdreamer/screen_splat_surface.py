"""Screen-pixel-to-UV texture fusion utilities."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr
from scipy import ndimage


def nearest_fill(atlas: torch.Tensor, painted: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    atlas_np = atlas.detach().cpu().numpy()
    painted_np = painted.detach().cpu().numpy().astype(bool)
    valid_np = valid.detach().cpu().numpy().astype(bool)
    out = atlas_np.copy()
    if painted_np.any():
        _, idx = ndimage.distance_transform_edt(~painted_np, return_indices=True)
        nearest = atlas_np[idx[0], idx[1]]
        out[valid_np & ~painted_np] = nearest[valid_np & ~painted_np]
    return torch.from_numpy(out).to(atlas.device).float()


def make_uv_raster_with_faces(vertices, faces, xatlas, cams, res, glctx):
    device = vertices.device
    pos = torch.zeros((len(cams), vertices.shape[0], 4), device=device)
    for i, cam in enumerate(cams):
        pos[i] = F.pad(cam.transform(vertices.unsqueeze(0)), (0, 1), value=1.0).contiguous()
    rast = dr.rasterize(glctx, pos, faces.int(), resolution=[res, res], grad_db=False)[0]
    hard_mask = rast[..., -1] != 0
    face_idx = (rast[..., -1].long() - 1).contiguous()
    uvs = F.pad(xatlas["uvs"].unsqueeze(0).to(device), (0, 0, 0, 1))
    face_uvs_idx = xatlas["mesh_tex_idx"].to(device).long().clone()
    face_uvs_idx[face_uvs_idx == -1] = uvs.shape[1] - 1
    uv_map = dr.interpolate(uvs, rast, face_uvs_idx.int())[0]
    return uv_map, hard_mask, face_idx


def _offsets(splat_radius: int) -> list[tuple[int, int]]:
    offsets = [(0, 0)]
    for d in range(1, splat_radius + 1):
        offsets.extend([(d, 0), (-d, 0), (0, d), (0, -d), (d, d), (d, -d), (-d, d), (-d, -d)])
    return offsets


def _edge_weight(source_hwc: torch.Tensor, strength: float) -> torch.Tensor:
    if strength <= 0:
        return torch.ones(source_hwc.shape[:2] + (1,), device=source_hwc.device)
    gray = source_hwc.mean(dim=-1, keepdim=True)
    gx = F.pad((gray[:, 1:] - gray[:, :-1]).abs(), (0, 0, 0, 1, 0, 0))
    gy = F.pad((gray[1:] - gray[:-1]).abs(), (0, 0, 0, 0, 0, 1))
    grad = gx + gy
    scale = torch.quantile(grad.flatten(), 0.90).clamp_min(1e-4)
    grad = (grad / scale).clamp(0.0, 2.0) / 2.0
    return 1.0 + strength * grad


def make_source_confidence(
    images: torch.Tensor,
    c_prior: torch.Tensor | None = None,
    unknown_mask: torch.Tensor | None = None,
    sharpness_strength: float = 0.0,
    prior_tau: float = 0.0,
    known_preserve_tau: float = 0.0,
    unknown_base: float = 1.0,
) -> torch.Tensor:
    """Build per-source-pixel confidence maps for screen splatting.

    All tensors use the unflipped source-view orientation, matching `images`.
    The confidence is deliberately simple and local:
    - high local contrast can be boosted to preserve stripes/details;
    - generated colors that drift too far from the color prior can be softened;
    - known regions can be used as a per-view sanity check.
    """
    confidence = torch.ones((images.shape[0], 1, images.shape[2], images.shape[3]), device=images.device)

    if unknown_mask is not None:
        unknown = unknown_mask.float()
        if unknown.dim() == 3:
            unknown = unknown[:, None]
        confidence = confidence * torch.where(unknown > 0.5, torch.full_like(confidence, float(unknown_base)), confidence)
    else:
        unknown = None

    if sharpness_strength > 0:
        gray = images.mean(dim=1, keepdim=True)
        gx = F.pad((gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs(), (0, 1, 0, 0))
        gy = F.pad((gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs(), (0, 0, 0, 1))
        grad = gx + gy
        scale = torch.quantile(grad.flatten(), 0.90).clamp_min(1e-4)
        detail = (grad / scale).clamp(0.0, 2.0) / 2.0
        confidence = confidence * (1.0 + float(sharpness_strength) * detail)

    if c_prior is not None and prior_tau > 0:
        diff = (images - c_prior).abs().mean(dim=1, keepdim=True)
        prior_weight = torch.exp(-diff / max(float(prior_tau), 1e-6))
        if unknown is not None:
            confidence = torch.where(unknown > 0.5, confidence * prior_weight, confidence)
        else:
            confidence = confidence * prior_weight

    if c_prior is not None and known_preserve_tau > 0 and unknown is not None:
        known = unknown <= 0.5
        diff = (images - c_prior).abs().mean(dim=1, keepdim=True)
        known_weight = torch.exp(-diff / max(float(known_preserve_tau), 1e-6))
        view_weight = torch.where(known, known_weight, torch.ones_like(known_weight))
        denom = known.float().flatten(1).sum(dim=1).clamp_min(1.0)
        view_weight = (view_weight * known.float()).flatten(1).sum(dim=1) / denom
        confidence = confidence * view_weight.view(-1, 1, 1, 1).clamp(0.25, 1.0)

    return confidence.clamp_min(1e-4)


def screen_splat_fuse(
    images: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    f_normals: torch.Tensor,
    xatlas: dict,
    cams,
    base_dirs: torch.Tensor,
    res: int,
    tex_res: int,
    glctx,
    splat_radius: int = 1,
    view_weight_power: float = 1.5,
    min_view_weight: float = 0.02,
    edge_weight_strength: float = 0.0,
    conflict_tau: float = 0.0,
    source_confidence: torch.Tensor | None = None,
    confidence_power: float = 1.0,
    final_weight_power: float = 1.0,
    uv_map: torch.Tensor | None = None,
    hard_mask: torch.Tensor | None = None,
    face_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse visible screen pixels into the xatlas texture.

    Orientation matches the verified screen-splat convention:
    source image is flipped vertically, and atlas V is inverted.
    """
    device = images.device
    if uv_map is None or hard_mask is None or face_idx is None:
        uv_map, hard_mask, face_idx = make_uv_raster_with_faces(vertices, faces, xatlas, cams, res, glctx)

    offsets = _offsets(splat_radius)
    base_dirs = F.normalize(base_dirs.float().to(device), dim=1)
    normals = F.normalize(f_normals.float().to(device), dim=1)

    def accumulate(reference: torch.Tensor | None = None):
        accum = torch.zeros((tex_res, tex_res, 3), device=device)
        counts = torch.zeros((tex_res, tex_res, 1), device=device)
        for view_idx in range(images.shape[0]):
            source = torch.flip(images[view_idx], [1]).permute(1, 2, 0)
            confidence_hwc = None
            if source_confidence is not None:
                conf = source_confidence[view_idx]
                if conf.dim() == 3:
                    conf = conf[:1]
                confidence_hwc = torch.flip(conf, [1]).permute(1, 2, 0)
            mask = hard_mask[view_idx]
            uv = uv_map[view_idx][mask] % 1.0
            colors = source[mask]
            x = (uv[:, 0] * (tex_res - 1)).round().long().clamp(0, tex_res - 1)
            y = ((1.0 - uv[:, 1]) * (tex_res - 1)).round().long().clamp(0, tex_res - 1)

            fi = face_idx[view_idx][mask].clamp_min(0)
            w = (normals[fi] @ base_dirs[view_idx]).clamp_min(min_view_weight).pow(view_weight_power).unsqueeze(1)
            if edge_weight_strength > 0:
                edge = _edge_weight(source, edge_weight_strength)[mask]
                w = w * edge
            if confidence_hwc is not None:
                w = w * confidence_hwc[mask].clamp_min(1e-4).pow(float(confidence_power))
            if final_weight_power != 1.0:
                w = w.clamp_min(1e-8).pow(float(final_weight_power))

            for dy, dx in offsets:
                yy = (y + dy).clamp(0, tex_res - 1)
                xx = (x + dx).clamp(0, tex_res - 1)
                ww = w
                if reference is not None and conflict_tau > 0:
                    ref = reference[yy, xx]
                    diff = (colors - ref).abs().mean(dim=1, keepdim=True)
                    ww = ww * torch.exp(-diff / conflict_tau)
                accum.index_put_((yy, xx), colors * ww, accumulate=True)
                counts.index_put_((yy, xx), ww, accumulate=True)
        return accum, counts

    accum, counts = accumulate(None)
    atlas = accum / counts.clamp_min(1e-6)
    if conflict_tau > 0:
        accum, counts = accumulate(atlas)
        atlas = accum / counts.clamp_min(1e-6)

    painted = counts[..., 0] > 0
    valid = xatlas["mask"][0, :, :, 0].bool().to(device)
    atlas = nearest_fill(atlas, painted, valid)
    return atlas, painted
