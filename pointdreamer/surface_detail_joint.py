"""Differentiable sparse patch fusion matching P0 inference atlas writeback.

Geometry is fixed. Each patch provides independent RGB residual predictions and
a sparse map ``(atlas_indices, patch_sampling_grid, confidence_weights)``. This
module samples each prediction, confidence-averages overlapping atlas writes,
and optionally compares the *independent predictions* in shared surface texels.

Preparation caches sparse unions and overlap correspondences, never a full
atlas-sized tensor per patch pair. Batched residual tensors use one grid_sample
call with padded grids; lists support differently sized charts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class SparsePatchMap:
    index: Tensor
    grid: Tensor
    weight: Tensor


@dataclass(frozen=True)
class _OverlapPair:
    left_patch: int
    right_patch: int
    left_positions: Tensor
    right_positions: Tensor
    weight: Tensor


@dataclass(frozen=True)
class SparsePatchFusionPlan:
    """Immutable cached geometry. Keep its device/dtype aligned with the atlas."""

    atlas_shape: tuple[int, int]
    maps: tuple[SparsePatchMap, ...]
    atlas_indices: Tensor
    union_positions: Tensor
    weight_sum: Tensor
    packed_grid: Tensor
    overlap_pairs: tuple[_OverlapPair, ...]
    with_overlap: bool

    @property
    def device(self):
        return self.weight_sum.device

    @property
    def dtype(self):
        return self.weight_sum.dtype


def _sanitize_map(value, atlas_elements: int, device, dtype) -> SparsePatchMap:
    if isinstance(value, SparsePatchMap):
        index, grid, weight = value.index, value.grid, value.weight
    else:
        if len(value) != 3:
            raise ValueError("A sparse patch map must contain (index, grid, weight)")
        index, grid, weight = value
    if not all(torch.is_tensor(item) for item in (index, grid, weight)):
        raise TypeError("Sparse map entries must be tensors")
    if index.dtype not in (torch.int32, torch.int64) or index.ndim != 1:
        raise ValueError("Atlas indices must be a one-dimensional integer tensor")
    if grid.requires_grad or weight.requires_grad:
        raise ValueError("Sparse geometry/weights must be fixed; detach before preparing maps")
    if grid.numel() != 2 * index.numel() or grid.shape[-1] != 2:
        raise ValueError("Sampling grid must contain one XY pair per atlas index")
    if weight.numel() != index.numel():
        raise ValueError("Confidence weights must contain one value per atlas index")
    index = index.detach().to(device=device, dtype=torch.long)
    grid = grid.detach().to(device=device, dtype=dtype).reshape(-1, 2)
    weight = weight.detach().to(device=device, dtype=dtype).reshape(-1)
    keep = (index >= 0) & (index < atlas_elements)
    keep &= torch.isfinite(grid).all(-1) & (grid.abs() <= 1).all(-1)
    keep &= torch.isfinite(weight) & (weight > 0)
    index, grid, weight = index[keep], grid[keep], weight[keep]
    if index.numel() != torch.unique(index).numel():
        raise ValueError("Each patch needs unique atlas indices; coalesce duplicate writes first")
    return SparsePatchMap(index.contiguous(), grid[None, None].contiguous(), weight.contiguous())


def prepare_sparse_patch_fusion(
    sparse_maps: Sequence,
    atlas_shape: Sequence[int],
    *,
    device=None,
    dtype: torch.dtype = torch.float32,
    with_overlap: bool = False,
) -> SparsePatchFusionPlan:
    """Precompute fixed sparse geometry for repeated residual predictions.

    ``atlas_shape`` is ``(height, width)``. Grids use grid_sample's normalized
    coordinates, align_corners=False and border padding. NaN/Inf, nonpositive
    confidence, out-of-atlas indices and grids outside [-1,1] are excluded.
    Exact grid endpoints remain valid border samples. Each patch must contain
    unique valid atlas indices; otherwise one patch could count as its own
    independent overlap observation.

    ``with_overlap=False`` avoids pairwise correspondence work. Enable it for
    overlap-regularized training; the plan can then be reused without rebuilding
    intersections. Plans only cache sparse support, not full atlas tensors.
    """
    if len(atlas_shape) != 2 or min(atlas_shape) < 1:
        raise ValueError("atlas_shape must contain two positive spatial dimensions")
    if not sparse_maps:
        raise ValueError("At least one sparse patch map is required")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Use FP32 or FP64 for atlas geometry and fusion")
    if device is None:
        first = sparse_maps[0]
        device = first.index.device if isinstance(first, SparsePatchMap) else first[0].device
    atlas_shape = tuple(int(value) for value in atlas_shape)
    maps = tuple(_sanitize_map(value, atlas_shape[0] * atlas_shape[1], device, dtype) for value in sparse_maps)
    indices = torch.cat([item.index for item in maps])
    atlas_indices, union_positions = torch.unique(indices, sorted=True, return_inverse=True)
    weights = torch.cat([item.weight for item in maps])
    weight_sum = weights.new_zeros(atlas_indices.numel()).index_add(0, union_positions, weights)
    longest = max(1, max(item.index.numel() for item in maps))
    packed_grid = weights.new_zeros((len(maps), 1, longest, 2))
    for patch, mapping in enumerate(maps):
        packed_grid[patch, 0, :mapping.index.numel()] = mapping.grid[0, 0]
    pairs = []
    if with_overlap:
        for left, mapping in enumerate(maps):
            if mapping.index.numel() == 0:
                continue
            sorted_indices, order = mapping.index.sort()
            for right in range(left + 1, len(maps)):
                other = maps[right]
                location = torch.searchsorted(sorted_indices, other.index)
                location_safe = location.clamp_max(sorted_indices.numel() - 1)
                hit = (location < sorted_indices.numel()) & (sorted_indices[location_safe] == other.index)
                right_positions = torch.where(hit)[0]
                left_positions = order[location_safe[hit]]
                pair_weight = mapping.weight[left_positions] * other.weight[right_positions]
                positive = torch.isfinite(pair_weight) & (pair_weight > 0)
                if positive.any():
                    pairs.append(_OverlapPair(left, right, left_positions[positive], right_positions[positive], pair_weight[positive]))
    return SparsePatchFusionPlan(
        atlas_shape, maps, atlas_indices, union_positions, weight_sum,
        packed_grid, tuple(pairs), with_overlap,
    )


def fuse_sparse_patch_residuals(
    base_atlas: Tensor,
    residuals: Tensor | Sequence[Tensor],
    sparse_maps: SparsePatchFusionPlan | Sequence,
    *,
    return_overlap_loss: bool = False,
    eps: float = 1e-8,
):
    """Return ``(atlas, support)`` or ``(atlas, support, overlap_loss)``.

    Base atlas is ``[3,Ha,Wa]``; residuals are ``[P,3,H,W]`` or a list of
    ``[3,H,W]`` / ``[1,3,H,W]`` tensors. Residuals must be finite. A residual
    tensor batches all sampling; a list permits unequal patch resolutions.
    Geometry and accumulation use the base atlas FP32/FP64 dtype, so BF16
    network residuals safely cast to FP32 without breaking their gradients.

    Fusion is exactly the inference rule: sum(w_i * residual_i) / max(sum(w_i),
    eps), added to the base. ``support`` is a boolean ``[1,Ha,Wa]`` with summed
    confidence > eps. No clamping of colors or residuals is applied here.

    Optional consistency is pairwise RGB L1 on independently predicted shared
    texels, weighted by w_i*w_j and normalized by 3*sum(pair_weights). Comparing
    final atlas projections would yield a vacuous zero and is deliberately
    avoided. No overlap returns a differentiable zero.
    """
    if base_atlas.ndim != 3 or base_atlas.shape[0] != 3:
        raise ValueError("base_atlas must have shape [3, height, width]")
    if base_atlas.dtype not in (torch.float32, torch.float64):
        raise ValueError("Base atlas must be FP32 or FP64")
    if eps <= 0:
        raise ValueError("eps must be positive")
    if isinstance(sparse_maps, SparsePatchFusionPlan):
        plan = sparse_maps
        if plan.atlas_shape != tuple(base_atlas.shape[-2:]) or plan.device != base_atlas.device or plan.dtype != base_atlas.dtype:
            raise ValueError("Prepared plan shape/device/dtype must match the base atlas")
        if return_overlap_loss and not plan.with_overlap:
            raise ValueError("Prepare with with_overlap=True to request consistency loss")
    else:
        plan = prepare_sparse_patch_fusion(sparse_maps, base_atlas.shape[-2:], device=base_atlas.device, dtype=base_atlas.dtype, with_overlap=return_overlap_loss)
    if isinstance(residuals, Tensor):
        if residuals.ndim != 4 or residuals.shape[:2] != (len(plan.maps), 3):
            raise ValueError("Batched residuals must have shape [number_of_maps,3,H,W]")
        if residuals.device != base_atlas.device:
            raise ValueError("Residuals and base atlas must be on the same device")
        sampled = F.grid_sample(residuals.to(base_atlas.dtype), plan.packed_grid, align_corners=False, padding_mode="border")
        predictions = [sampled[index, :, 0, :mapping.index.numel()] for index, mapping in enumerate(plan.maps)]
        differentiable_zero = residuals.sum() * 0
    else:
        if len(residuals) != len(plan.maps):
            raise ValueError("Number of residuals must equal number of sparse maps")
        predictions = []
        differentiable_zero = base_atlas.sum() * 0
        for residual, mapping in zip(residuals, plan.maps):
            if residual.ndim == 3:
                residual = residual[None]
            if residual.ndim != 4 or residual.shape[:2] != (1, 3):
                raise ValueError("Each residual must have shape [3,H,W] or [1,3,H,W]")
            if residual.device != base_atlas.device:
                raise ValueError("Residuals and base atlas must be on the same device")
            differentiable_zero = differentiable_zero + residual.sum() * 0
            if mapping.index.numel():
                prediction = F.grid_sample(residual.to(base_atlas.dtype), mapping.grid, align_corners=False, padding_mode="border")[0, :, 0]
            else:
                prediction = residual.to(base_atlas.dtype).reshape(3, -1)[:, :0]
            predictions.append(prediction)
    weighted_predictions = torch.cat([prediction * mapping.weight[None] for prediction, mapping in zip(predictions, plan.maps)], dim=1)
    numerator = base_atlas.new_zeros((3, plan.atlas_indices.numel())).index_add(1, plan.union_positions, weighted_predictions)
    average = numerator / plan.weight_sum.clamp_min(eps)[None]
    atlas_delta = torch.zeros_like(base_atlas.reshape(3, -1)).index_add(1, plan.atlas_indices, average)
    atlas = base_atlas + atlas_delta.reshape_as(base_atlas)
    support = torch.zeros(base_atlas.shape[-2] * base_atlas.shape[-1], device=base_atlas.device, dtype=torch.bool)
    support[plan.atlas_indices] = plan.weight_sum > eps
    support = support.reshape(1, *base_atlas.shape[-2:])
    if not return_overlap_loss:
        return atlas, support
    overlap_numerator = differentiable_zero.to(base_atlas.dtype)
    overlap_denominator = base_atlas.new_zeros(())
    for pair in plan.overlap_pairs:
        difference = predictions[pair.left_patch][:, pair.left_positions] - predictions[pair.right_patch][:, pair.right_positions]
        overlap_numerator = overlap_numerator + (difference.abs() * pair.weight[None]).sum()
        overlap_denominator = overlap_denominator + 3 * pair.weight.sum()
    overlap_loss = overlap_numerator / overlap_denominator.clamp_min(eps)
    return atlas, support, overlap_loss
