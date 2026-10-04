"""Deterministic patch selection from reconstructed surface coverage only.

This module never reads images, labels, checkpoints, files, or random state.
Selection runs on CPU from detached geometry; callers retain ownership of all
inputs. A candidate gains the real mesh area of atlas texels not yet covered.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch


@torch.no_grad()
def atlas_texel_surface_area(
    atlas_face_ids: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    *,
    atlas_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return flattened CPU FP32 world-area weights for atlas texels.

    Each represented triangle's world area is divided equally among its valid
    atlas texels. Triangles without atlas samples contribute no weight. IDs are
    zero-based and background IDs are negative. ``atlas_valid`` optionally
    excludes additional texels without changing geometry or any input tensor.
    """
    vertex = vertices.detach().to(device='cpu', dtype=torch.float32)
    face = faces.detach().to(device='cpu', dtype=torch.long)
    ids = atlas_face_ids.detach().to(device='cpu', dtype=torch.long).reshape(-1)
    if vertex.ndim != 2 or vertex.shape[1] != 3 or face.ndim != 2 or face.shape[1] != 3:
        raise ValueError('Expected vertices [Nv,3] and faces [Nf,3]')
    if not torch.isfinite(vertex).all():
        raise ValueError('Vertices must be finite')
    if face.numel() and ((face < 0).any() or (face >= len(vertex)).any()):
        raise ValueError('Face vertex indices are out of range')
    valid = (ids >= 0) & (ids < len(face))
    if atlas_valid is not None:
        provided = atlas_valid.detach().to(device='cpu', dtype=torch.bool).reshape(-1)
        if provided.numel() != ids.numel():
            raise ValueError('atlas_valid must contain one value per atlas texel')
        valid &= provided
    output = torch.zeros(ids.numel(), dtype=torch.float32)
    if not valid.any():
        return output
    triangles = vertex[face]
    face_area = torch.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=-1).norm(dim=-1) / 2
    counts = torch.bincount(ids[valid], minlength=len(face)).float()
    per_texel = face_area / counts.clamp_min(1)
    output[valid] = per_texel[ids[valid]]
    return output


@torch.no_grad()
def select_geometry_patches(
    patches: Sequence,
    patch_maps: Sequence,
    atlas_face_ids: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    *,
    per_view_budget: int = 12,
    atlas_valid: torch.Tensor | None = None,
    weight_threshold: float = 1e-8,
) -> list[int]:
    """Select original candidate indices by incremental real surface area.

    ``patches`` uses ObjectData's ``[(view_id, (x0,y0,x1,y1)), ...]`` format.
    ``patch_maps`` contains matching ``(atlas_idx, grid, weight)`` tuples, or
    objects exposing ``index`` and ``weight`` tensors. Grids are deliberately
    unused: atlas indices and their fixed positive support suffice for coverage.

    Pass ALL candidates before applying a budget. At each step choose the patch
    with greatest currently-uncovered area, while selecting at most
    ``per_view_budget`` patches from each view. Stop when no positive new area
    remains. Equal gains prefer lower view ID, then lexicographically lower crop
    box, then original candidate index. Returned indices follow selection order
    and may use fewer patches than the cap. Duplicate texels within one map are
    counted only once. Invalid indices and nonfinite/nonpositive weights are
    ignored; no inputs are modified and no gradients are recorded.
    """
    if len(patches) != len(patch_maps):
        raise ValueError('patches and patch_maps must have equal length')
    if not isinstance(per_view_budget, int) or per_view_budget < 0:
        raise ValueError('per_view_budget must be a nonnegative integer')
    if weight_threshold < 0:
        raise ValueError('weight_threshold must be nonnegative')
    if not patches or per_view_budget == 0:
        return []
    area = atlas_texel_surface_area(atlas_face_ids, vertices, faces, atlas_valid=atlas_valid)
    candidates = []
    for original_index, (patch, mapping) in enumerate(zip(patches, patch_maps)):
        view, box = patch
        if len(box) != 4:
            raise ValueError('Each patch box must contain x0,y0,x1,y1')
        if hasattr(mapping, 'weight') and hasattr(mapping, 'index'):
            indices, weights = mapping.index, mapping.weight
        else:
            if len(mapping) != 3:
                raise ValueError('Each patch map must be (indices, grid, weights)')
            indices, _, weights = mapping
        indices = indices.detach().to(device='cpu', dtype=torch.long).reshape(-1)
        weights = weights.detach().to(device='cpu', dtype=torch.float32).reshape(-1)
        if weights.numel() != indices.numel():
            raise ValueError('Map weights and indices must have equal length')
        supported = (indices >= 0) & (indices < area.numel()) & torch.isfinite(weights) & (weights > weight_threshold)
        indices = torch.unique(indices[supported], sorted=True)
        candidates.append({'id': original_index, 'view': int(view), 'box': tuple(box), 'indices': indices, 'area': area[indices]})
    candidates.sort(key=lambda value: (value['view'], value['box'], value['id']))
    selected = []
    covered = torch.zeros_like(area, dtype=torch.bool)
    counts = {candidate['view']: 0 for candidate in candidates}
    while candidates:
        best = None
        best_gain = 0.0
        for position, candidate in enumerate(candidates):
            if counts[candidate['view']] >= per_view_budget:
                continue
            gain = float(candidate['area'][~covered[candidate['indices']]].sum())
            if gain > best_gain:
                best, best_gain = position, gain
        if best is None:
            break
        candidate = candidates.pop(best)
        covered[candidate['indices']] = True
        counts[candidate['view']] += 1
        selected.append(candidate['id'])
    return selected
