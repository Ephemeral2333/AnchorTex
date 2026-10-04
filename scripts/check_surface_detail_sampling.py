#!/usr/bin/env python3
"""Numerical P0 checks for the differentiable atlas/patch sampling chain.

Runs on CPU by default, or ``--device cuda``. No mesh assets or training labels
are required: analytic asymmetric colors, depth discontinuities, duplicate UV
seams and finite differences isolate coordinate/gradient errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointdreamer.surface_detail_sampling import AtlasPatchMap, fuse_patch_residuals, make_atlas_patch_map, sample_atlas, uv_to_grid


def pixel_uv(height: int, width: int, device: str, dtype=torch.float32) -> torch.Tensor:
    y, x = torch.meshgrid(
        (torch.arange(height, device=device, dtype=dtype) + 0.5) / height,
        (torch.arange(width, device=device, dtype=dtype) + 0.5) / width,
        indexing="ij",
    )
    return torch.stack((x, 1.0 - y), dim=-1)


def coordinates(height: int, width: int, device: str, dtype=torch.float32) -> torch.Tensor:
    uv = pixel_uv(height, width, device, dtype)
    return torch.cat((uv * 2.0 - 1.0, torch.zeros(height, width, 1, device=device, dtype=dtype)), dim=-1)


def run_checks(device: str) -> dict:
    torch.manual_seed(20260906)
    result = {"device": device, "torch_version": torch.__version__, "checks": {}}
    uv = pixel_uv(8, 10, device)
    # Different horizontal and vertical patterns detect a hidden V flip.
    atlas = torch.stack((uv[..., 0], 1.0 - uv[..., 1], uv[..., 0] * (1.0 - uv[..., 1])))
    render = sample_atlas(atlas, uv)[0]
    identity_error = float((render - atlas).abs().max())
    assert identity_error < 1e-6, identity_error
    result["checks"]["pixel_center_identity_max_error"] = identity_error

    corners = torch.tensor([[[[0.0, 1.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 0.0]]]], device=device)
    corner_render = sample_atlas(atlas, corners)[0]
    expected = atlas[:, [0, -1]][:, :, [0, -1]]
    assert torch.equal(corner_render, expected)
    assert torch.equal(uv_to_grid(corners, wrap_uv=True), uv_to_grid(corners % 1.0))
    result["checks"]["uv_endpoints_and_explicit_wrap"] = True

    # Match the existing raw-nvdiffrast-row helper when wrapping is enabled.
    raw_uv = uv.flip(0)[None]
    old_grid = (raw_uv % 1.0) * 2.0 - 1.0
    old_grid[..., 1] = -old_grid[..., 1]
    old_render = torch.nn.functional.grid_sample(atlas[None], old_grid, mode="bilinear", padding_mode="border", align_corners=False).flip(2)
    assert torch.equal(old_render, sample_atlas(atlas, uv, wrap_uv=True))
    result["checks"]["historical_render_convention_equivalence"] = True

    p, h, w = 2, 8, 10
    ndc = coordinates(h, w, device)[None].expand(p, -1, -1, -1).clone()
    depth = torch.zeros(p, 1, h, w, device=device)
    mask = torch.ones_like(depth)
    atlas_valid = torch.ones(h, w, device=device, dtype=torch.bool)
    atlas_valid[0, 0] = False
    mapping = make_atlas_patch_map(ndc, depth, [[0, 0, w, h]] * p, atlas_valid, mask, view_weights=torch.tensor([1.0, 3.0], device=device))
    zero_atlas, coverage = fuse_patch_residuals(atlas, torch.zeros(p, 3, h, w, device=device), mapping)
    assert torch.equal(zero_atlas, atlas)
    assert torch.equal(sample_atlas(zero_atlas, uv), sample_atlas(atlas, uv))
    assert not coverage[0, 0, 0]
    result["checks"]["zero_residual_exact_baseline"] = True

    residuals = torch.stack((torch.full((3, h, w), 0.1, device=device), torch.full((3, h, w), 0.3, device=device)))
    updated, coverage = fuse_patch_residuals(atlas, residuals, mapping.as_dict())
    errors = ((updated - atlas) - 0.25).abs()[:, coverage[0]]
    constant_error = float(errors.max())
    assert constant_error < 1e-6, constant_error
    assert torch.equal(updated[:, ~coverage[0]], atlas[:, ~coverage[0]])
    result["checks"]["weighted_overlap_constant_max_error"] = constant_error

    # Different occlusion mechanisms must all suppress a write.
    depth[0, 0, 2, 3] = 0.5
    mask[0, 0, 4, 6] = 0
    face_atlas = torch.ones(h, w, device=device, dtype=torch.long)
    face_ref = torch.ones(p, 1, h, w, device=device, dtype=torch.long)
    face_ref[0, 0, 5, 7] = 2
    ndc[0, 6, 8, 0] = 2.0
    ndc[0, 1, 2, 0] = float("nan")
    occluded = make_atlas_patch_map(ndc, depth, [[0, 0, w, h]] * p, atlas_valid, mask, atlas_face_ids=face_atlas, reference_face_ids=face_ref)
    for y, x in [(2, 3), (4, 6), (5, 7), (6, 8), (1, 2), (0, 0)]:
        assert not occluded.visible[0, 0, y, x], (y, x)
        assert occluded.weight[0, 0, y, x] == 0
    assert torch.isfinite(occluded.grid).all()
    assert occluded.visible[1, 0, 2, 3]
    result["checks"]["depth_mask_triangle_bounds_nan_visibility"] = True

    # A cropped color gradient must land at original full-image pixel centers.
    clean_ndc = coordinates(h, w, device)[None]
    crop = make_atlas_patch_map(clean_ndc, depth[1:2], [[2, 1, 8, 7]], torch.ones_like(atlas_valid), mask[1:2], edge_window="none")
    crop_residual = atlas[:, 1:7, 2:8][None]
    cropped_atlas, crop_coverage = fuse_patch_residuals(torch.zeros_like(atlas), crop_residual, crop)
    crop_error = float((cropped_atlas[:, 1:7, 2:8] - atlas[:, 1:7, 2:8]).abs().max())
    assert crop_error < 1e-6, crop_error
    assert crop_coverage.sum() == 36
    result["checks"]["crop_pixel_center_roundtrip_max_error"] = crop_error

    # Duplicate physical surface samples on disjoint atlas islands must agree.
    seam_ndc = coordinates(2, 2, device).repeat(1, 2, 1)[None]
    seam_map = make_atlas_patch_map(seam_ndc, torch.zeros(1, 1, 4, 4, device=device), [[0, 0, 4, 4]], torch.ones(2, 4, device=device, dtype=torch.bool), torch.ones(1, 1, 4, 4, device=device))
    seam_residual = torch.rand(1, 3, 4, 4, device=device)
    seam_atlas, _ = fuse_patch_residuals(torch.zeros(3, 2, 4, device=device), seam_residual, seam_map)
    assert torch.equal(seam_atlas[:, :, :2], seam_atlas[:, :, 2:])
    result["checks"]["same_surface_uv_seam_equality"] = True

    # Check the complete residual -> atlas -> novel UV render chain, rather
    # than differentiating an identity or testing only the network head.
    dtype = torch.float64
    small_grid = uv_to_grid(pixel_uv(3, 3, device, dtype))[None].repeat(2, 1, 1, 1)
    small_grid[1] = small_grid[1] * 0.7 + 0.08
    weights = torch.rand(2, 1, 3, 3, device=device, dtype=dtype) + 0.2
    differentiable_map = AtlasPatchMap(small_grid, weights)
    base = torch.rand(3, 3, 3, device=device, dtype=dtype)
    residual = (torch.rand(2, 3, 3, 3, device=device, dtype=dtype) * 0.1).requires_grad_()
    novel_uv = pixel_uv(2, 4, device, dtype)[None] * 0.8 + 0.1
    target = torch.rand(1, 3, 2, 4, device=device, dtype=dtype)

    def loss(values):
        fused, _ = fuse_patch_residuals(base, values, differentiable_map)
        rendered = sample_atlas(fused, novel_uv)
        return (rendered - target).square().mean()

    analytical = torch.autograd.grad(loss(residual), residual)[0]
    index = (1, 1, 1, 1)
    epsilon = 1e-5
    positive = residual.detach().clone()
    negative = residual.detach().clone()
    positive[index] += epsilon
    negative[index] -= epsilon
    numerical = (loss(positive) - loss(negative)) / (2.0 * epsilon)
    abs_error = float((analytical[index] - numerical).abs())
    assert abs_error < 1e-8, abs_error
    assert analytical.abs().sum() > 0
    passed = torch.autograd.gradcheck(loss, (residual,), eps=1e-5, atol=1e-6, rtol=1e-4, nondet_tol=1e-8)
    assert passed
    result["checks"]["complete_chain_gradcheck"] = passed
    result["checks"]["finite_difference_absolute_error"] = abs_error
    result["checks"]["finite_difference_analytic"] = float(analytical[index])
    result["checks"]["finite_difference_numeric"] = float(numerical)
    result["passed"] = True
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run_checks(args.device)
    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
