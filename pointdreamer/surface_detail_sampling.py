"""Differentiable pull sampling for fixed-geometry surface detail recovery.

Conventions are deliberately explicit:

* Images, atlas tensors, UV maps, masks and depth buffers have top-down rows.
* Mesh UVs are normally bottom-left (V increases upward). ``sample_atlas``
  converts V once. Convert raw nvdiffrast raster maps to top-down rows before
  calling these helpers; do not flip the rendered result again.
* Camera NDC has X right/Y up. Depth is the unmodified third coordinate of the
  same camera transform used to rasterize ``reference_depth``.
* Crop boxes are [x0, y0, x1, y1] in full-image pixel-edge coordinates; the first
  pixel center is (0.5, 0.5). All interpolation uses ``align_corners=False``.

Geometry and correspondence maps are fixed. Gradients pass from rendered RGB
through atlas values and patch residuals, without optimizing mesh geometry.
This module needs only PyTorch and can be numerically checked on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F


@dataclass
class AtlasPatchMap:
    """Fixed atlas-texel -> patch sampling map for P reference patches.

    ``grid`` is [P, Ha, Wa, 2], ``weight`` and ``visible`` are [P, 1, Ha, Wa].
    A patch's grid can be used at any residual resolution spanning its complete
    crop. ``depth_error`` uses the reference camera's depth units. Invisible
    texels have zero weight, including crop borders where the Hann window is 0.
    """

    grid: torch.Tensor
    weight: torch.Tensor
    visible: torch.Tensor | None = None
    depth_error: torch.Tensor | None = None

    @property
    def coverage(self) -> torch.Tensor:
        return self.weight.sum(dim=0) > 0

    def to(self, device: torch.device | str) -> "AtlasPatchMap":
        return AtlasPatchMap(
            self.grid.to(device),
            self.weight.to(device),
            None if self.visible is None else self.visible.to(device),
            None if self.depth_error is None else self.depth_error.to(device),
        )

    def as_dict(self) -> dict[str, torch.Tensor | None]:
        """Return plain tensors suitable for ``torch.save`` cache payloads."""
        return {
            "grid": self.grid,
            "weight": self.weight,
            "visible": self.visible,
            "depth_error": self.depth_error,
        }


def _single_channel(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim == 3:
        tensor = tensor[:, None]
    if tensor.ndim != 4 or tensor.shape[1] != 1:
        raise ValueError(f"{name} must be [P, 1, H, W] or [P, H, W]")
    return tensor


def uv_to_grid(uv: torch.Tensor, *, uv_origin: str = "bottom_left", wrap_uv: bool = False) -> torch.Tensor:
    """Convert mesh UVs to a top-down ``grid_sample`` grid.

    Default clamped/border sampling preserves exact UV endpoints (V=1 is the
    top atlas edge). ``wrap_uv=True`` explicitly reproduces the modulo behavior
    used by historical official rendering helpers; it maps exact 1 back to 0.
    """
    if uv.shape[-1] != 2:
        raise ValueError("UV coordinates must have trailing dimension 2")
    if uv_origin not in {"bottom_left", "top_left"}:
        raise ValueError("uv_origin must be 'bottom_left' or 'top_left'")
    values = torch.remainder(uv, 1.0) if wrap_uv else uv
    x = 2.0 * values[..., 0] - 1.0
    y = 2.0 * values[..., 1] - 1.0
    if uv_origin == "bottom_left":
        y = -y
    return torch.stack((x, y), dim=-1)


def sample_atlas(
    atlas: torch.Tensor,
    uv_map: torch.Tensor,
    render_mask: torch.Tensor | None = None,
    *,
    uv_origin: str = "bottom_left",
    background: float | Sequence[float] = (0.0, 1.0, 0.0),
    wrap_uv: bool = False,
) -> torch.Tensor:
    """Pull top-down [V,C,H,W] renders from a top-down atlas and UV maps.

    Atlas is [C,Ha,Wa] or [B,C,Ha,Wa], where B is 1 or V. UV maps may be
    [H,W,2] or [V,H,W,2]. The return value always includes the view dimension.
    Nonfinite UVs receive background; finite out-of-range UVs use border
    sampling unless wrapping was explicitly requested.
    """
    if atlas.ndim == 3:
        atlas = atlas[None]
    if uv_map.ndim == 3:
        uv_map = uv_map[None]
    if atlas.ndim != 4 or uv_map.ndim != 4 or uv_map.shape[-1] != 2:
        raise ValueError("Expected atlas BCHW and UV map VHW2")
    view_count = uv_map.shape[0]
    if atlas.shape[0] not in (1, view_count):
        raise ValueError("Atlas batch must be 1 or the number of UV maps")
    # FP32 grid sampling also works when the restoration network uses bf16.
    work_dtype = torch.float64 if atlas.dtype == torch.float64 else torch.float32
    source = atlas.to(dtype=work_dtype)
    grid = uv_to_grid(uv_map.to(device=atlas.device, dtype=work_dtype), uv_origin=uv_origin, wrap_uv=wrap_uv)
    finite = torch.isfinite(grid).all(dim=-1)[:, None]
    grid = torch.nan_to_num(grid, nan=2.0, posinf=2.0, neginf=-2.0)
    output = F.grid_sample(source.expand(view_count, -1, -1, -1), grid, mode="bilinear", padding_mode="border", align_corners=False)
    if render_mask is None:
        valid = finite
    else:
        valid = _single_channel(render_mask, "render_mask").to(device=atlas.device) > 0.5
        if valid.shape != finite.shape:
            raise ValueError("render_mask must match the UV map view/spatial shape")
        valid = valid & finite
    color = torch.as_tensor(background, dtype=output.dtype, device=output.device).flatten()
    if color.numel() not in (1, output.shape[1]):
        raise ValueError("background must be scalar or have one value per atlas channel")
    return torch.where(valid, output, color.view(1, -1, 1, 1))


@torch.no_grad()
def make_atlas_patch_map(
    projected_ndc: torch.Tensor,
    reference_depth: torch.Tensor,
    crop_boxes: torch.Tensor | Sequence[Sequence[float]],
    atlas_valid: torch.Tensor,
    reference_mask: torch.Tensor,
    *,
    depth_tolerance: float = 0.01,
    relative_depth_tolerance: float = 0.0,
    atlas_face_ids: torch.Tensor | None = None,
    reference_face_ids: torch.Tensor | None = None,
    view_weights: torch.Tensor | None = None,
    edge_window: str = "hann",
) -> AtlasPatchMap:
    """Build deterministic pull maps using only reconstructed geometry.

    ``projected_ndc`` is [P,Ha,Wa,3]; each patch has its own full reference
    depth/mask of shape [P,1,H,W]. Crop boxes need not have equal pixel sizes,
    although residual images in a fusion call share an output resolution.

    Visibility uses nearest depth and optional exact zero-based triangle ID
    agreement. This is intentionally conservative at triangle boundaries;
    omit both face-ID arguments if depth-only visibility is desired. Reference
    masks remain mandatory so background depth can never count as visibility.
    ``view_weights`` is a nonnegative fixed scalar per patch [P], or an atlas
    map [P,Ha,Wa]/[P,1,Ha,Wa], e.g. a normal/view cosine. Geometry maps are
    detached by construction. Depth tolerance is in camera depth units, not
    automatically in world-space units.
    """
    if projected_ndc.ndim != 4 or projected_ndc.shape[-1] != 3:
        raise ValueError("projected_ndc must be [P, Ha, Wa, 3]")
    if not projected_ndc.is_floating_point():
        raise ValueError("projected_ndc must be floating point")
    if depth_tolerance < 0 or relative_depth_tolerance < 0:
        raise ValueError("Depth tolerances must be nonnegative")
    if edge_window not in {"hann", "none"}:
        raise ValueError("edge_window must be 'hann' or 'none'")
    device = projected_ndc.device
    dtype = torch.float64 if projected_ndc.dtype == torch.float64 else torch.float32
    ndc = projected_ndc.to(dtype=dtype)
    patches, atlas_h, atlas_w, _ = ndc.shape
    depth = _single_channel(reference_depth, "reference_depth").to(device=device, dtype=dtype)
    ref_valid = _single_channel(reference_mask, "reference_mask").to(device=device, dtype=dtype)
    if depth.shape != ref_valid.shape or depth.shape[0] != patches:
        raise ValueError("Reference depth/mask must match each other and the patch count")
    image_h, image_w = depth.shape[-2:]
    boxes = torch.as_tensor(crop_boxes, dtype=dtype, device=device)
    if boxes.shape != (patches, 4) or not torch.isfinite(boxes).all():
        raise ValueError("crop_boxes must be finite [P, 4] values")
    if (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("Crop boxes must have positive width and height")
    if ((boxes[:, :2] < 0).any() or (boxes[:, 2] > image_w).any() or (boxes[:, 3] > image_h).any()):
        raise ValueError("Crop boxes must lie inside their reference image")
    valid_atlas = atlas_valid.to(device=device).bool()
    if valid_atlas.numel() != atlas_h * atlas_w:
        raise ValueError("atlas_valid must contain one mask value per atlas texel")
    valid_atlas = valid_atlas.reshape(1, 1, atlas_h, atlas_w)

    # One conversion from y-up NDC to top-down raster coordinates.
    full_grid = torch.stack((ndc[..., 0], -ndc[..., 1]), dim=-1)
    finite = torch.isfinite(ndc).all(dim=-1)[:, None]
    safe_grid = torch.nan_to_num(full_grid, nan=2.0, posinf=2.0, neginf=-2.0)
    full_uv = (safe_grid + 1.0) * 0.5
    image_xy = full_uv * ndc.new_tensor([image_w, image_h])
    origin = boxes[:, None, None, :2]
    span = (boxes[:, 2:] - boxes[:, :2])[:, None, None]
    crop_uv = (image_xy - origin) / span
    grid = crop_uv * 2.0 - 1.0
    in_image = ((full_uv >= 0.0) & (full_uv <= 1.0)).all(dim=-1)[:, None]
    in_crop = ((crop_uv >= 0.0) & (crop_uv <= 1.0)).all(dim=-1)[:, None]
    sampled_depth = F.grid_sample(depth, safe_grid, mode="nearest", padding_mode="border", align_corners=False)
    sampled_mask = F.grid_sample(ref_valid, safe_grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5
    depth_error = (sampled_depth - ndc[..., 2][:, None]).abs()
    tolerance = depth_tolerance + relative_depth_tolerance * sampled_depth.abs()
    visible = finite & in_image & in_crop & valid_atlas & sampled_mask & torch.isfinite(sampled_depth) & (depth_error <= tolerance)

    if (atlas_face_ids is None) != (reference_face_ids is None):
        raise ValueError("Provide both atlas_face_ids and reference_face_ids, or neither")
    if atlas_face_ids is not None:
        atlas_faces = atlas_face_ids.to(device=device)
        if atlas_faces.numel() != atlas_h * atlas_w:
            raise ValueError("atlas_face_ids must contain one face ID per texel")
        atlas_faces = atlas_faces.reshape(1, 1, atlas_h, atlas_w)
        ref_faces = _single_channel(reference_face_ids, "reference_face_ids").to(device=device, dtype=dtype)
        if ref_faces.shape != depth.shape:
            raise ValueError("reference_face_ids must match reference_depth")
        sampled_faces = F.grid_sample(ref_faces, safe_grid, mode="nearest", padding_mode="border", align_corners=False).round().long()
        visible = visible & (atlas_faces >= 0) & (sampled_faces == atlas_faces)

    if edge_window == "hann":
        inside = crop_uv.clamp(0.0, 1.0)
        # A continuous window (rather than a resized discrete image) makes the
        # cached weights independent of the network output resolution.
        window = torch.sin(torch.pi * inside).square().prod(dim=-1)[:, None]
        # sin(pi) is only approximately zero in FP32; make exact edges zero.
        interior = ((crop_uv > 0.0) & (crop_uv < 1.0)).all(dim=-1)[:, None]
        window = window * interior
    else:
        window = torch.ones_like(depth_error)
    weight = visible.to(dtype) * window
    if view_weights is not None:
        fixed = view_weights.to(device=device, dtype=dtype)
        if fixed.shape == (patches,):
            fixed = fixed[:, None, None, None]
        elif fixed.shape == (patches, atlas_h, atlas_w):
            fixed = fixed[:, None]
        if fixed.shape not in {(patches, 1, 1, 1), (patches, 1, atlas_h, atlas_w)}:
            raise ValueError("view_weights must be [P], [P,Ha,Wa], or [P,1,Ha,Wa]")
        if not torch.isfinite(fixed).all() or (fixed < 0).any():
            raise ValueError("view_weights must be finite and nonnegative")
        weight = weight * fixed
    return AtlasPatchMap(grid.contiguous(), weight.contiguous(), visible, depth_error)


def fuse_patch_residuals(
    base_atlas: torch.Tensor,
    patch_residuals: torch.Tensor,
    mapping: AtlasPatchMap | Mapping[str, torch.Tensor],
    *,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pull, overlap-average and add patch residuals to one fixed base atlas.

    Returns ``(updated_atlas, coverage)``. Atlas has the same CHW/1CHW rank as
    the input; coverage is bool [1,Ha,Wa]. No color clamp is applied. Uncovered
    texels preserve the base exactly. Weight normalization is fixed per texel
    and all residual gradients remain differentiable. Half/bfloat16 residuals
    accumulate in FP32; double precision is retained for numerical checks.
    A plain cache dictionary with ``grid`` and ``weight`` also works.
    """
    unbatched = base_atlas.ndim == 3
    base = base_atlas[None] if unbatched else base_atlas
    if base.ndim != 4 or base.shape[0] != 1 or patch_residuals.ndim != 4:
        raise ValueError("Expected one base atlas CHW/1CHW and residuals PCHW")
    if eps <= 0:
        raise ValueError("eps must be positive")
    grid = mapping.grid if isinstance(mapping, AtlasPatchMap) else mapping["grid"]
    weight = mapping.weight if isinstance(mapping, AtlasPatchMap) else mapping["weight"]
    patches, channels = patch_residuals.shape[:2]
    atlas_h, atlas_w = base.shape[-2:]
    if channels != base.shape[1] or grid.shape != (patches, atlas_h, atlas_w, 2) or weight.shape != (patches, 1, atlas_h, atlas_w):
        raise ValueError("Residuals, mapping and atlas shapes are inconsistent")
    dtype = torch.float64 if base.dtype == torch.float64 or patch_residuals.dtype == torch.float64 else torch.float32
    device = base.device
    grid = grid.detach().to(device=device, dtype=dtype)
    weight = weight.detach().to(device=device, dtype=dtype)
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("Mapping weights must be finite and nonnegative")
    if not torch.isfinite(grid).all():
        raise ValueError("Mapping grids must be finite")
    residuals = patch_residuals.to(device=device, dtype=dtype)
    numerator = torch.zeros_like(base, dtype=dtype)
    # Loop over patches to avoid materializing P*C*Ha*Wa in one tensor. The
    # graph retains only the samples required for differentiating each patch.
    for patch in range(patches):
        pulled = F.grid_sample(residuals[patch:patch + 1], grid[patch:patch + 1], mode="bilinear", padding_mode="border", align_corners=False)
        numerator = numerator + pulled * weight[patch:patch + 1]
    denominator = weight.sum(dim=0, keepdim=True)
    covered = denominator > eps
    delta = numerator / torch.where(covered, denominator, torch.ones_like(denominator))
    delta = torch.where(covered, delta, torch.zeros_like(delta))
    updated = base.to(dtype=dtype) + delta
    return (updated[0] if unbatched else updated), covered[0]
