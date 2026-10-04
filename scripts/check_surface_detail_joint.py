#!/usr/bin/env python3
"""CPU contract checks for joint patch writeback and independent overlap loss."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointdreamer.surface_detail_joint import (
    fuse_sparse_patch_residuals, prepare_sparse_patch_fusion,
)
from pointdreamer.surface_detail_sampling import sample_atlas


def center_grid(height, width, dtype=torch.float32):
    y, x = torch.meshgrid(
        (torch.arange(height, dtype=dtype) + 0.5) / height,
        (torch.arange(width, dtype=dtype) + 0.5) / width,
        indexing="ij",
    )
    return torch.stack((2 * x - 1, 2 * y - 1), dim=-1).reshape(1, 1, -1, 2)


def legacy_fusion(base, residuals, maps):
    """Literal infer_atlas accumulation, independent of the new preparation."""
    total = torch.zeros_like(base.reshape(3, -1))
    weights = torch.zeros_like(total[:1])
    for residual, (index, grid, weight) in zip(residuals, maps):
        prediction = F.grid_sample(residual[None], grid, align_corners=False, padding_mode="border")[0, :, 0]
        total.index_add_(1, index, prediction * weight[None])
        weights.index_add_(1, index, weight[None])
    return base + (total / weights.clamp_min(1e-8)).reshape_as(base), (weights > 1e-8).reshape(1, *base.shape[-2:])


def run_checks():
    torch.manual_seed(20260906)
    torch.set_num_threads(2)
    report = {"device": "cpu", "torch_version": str(torch.__version__), "checks": {}}
    base = torch.rand(3, 4, 4)
    index = torch.arange(16)
    grid = center_grid(4, 4)
    maps = [(index, grid, torch.ones(16)), (index, grid, 3 * torch.ones(16))]
    plan = prepare_sparse_patch_fusion(maps, (4, 4), with_overlap=True)
    zero = torch.zeros(2, 3, 4, 4, requires_grad=True)
    atlas, support, overlap = fuse_sparse_patch_residuals(base, zero, plan, return_overlap_loss=True)
    assert torch.equal(atlas, base)
    assert support.all() and overlap == 0
    report["checks"]["zero_residual_exact_baseline"] = True

    residuals = torch.randn(2, 3, 4, 4) * 0.05
    fused, coverage = fuse_sparse_patch_residuals(base, residuals, plan)
    expected, expected_coverage = legacy_fusion(base, residuals, maps)
    assert torch.allclose(fused, expected, atol=1e-7)
    assert torch.equal(coverage, expected_coverage)
    report["checks"]["legacy_inference_max_error"] = float((fused - expected).abs().max())
    single, _ = fuse_sparse_patch_residuals(base, residuals[:1], maps[:1])
    assert torch.allclose(single, base + residuals[0], atol=1e-7)
    report["checks"]["single_patch_normalized_writeback"] = True

    constants = torch.stack((torch.full((3, 4, 4), 0.1), torch.full((3, 4, 4), 0.3)))
    constant_atlas, _, constant_overlap = fuse_sparse_patch_residuals(base, constants, plan, return_overlap_loss=True)
    assert torch.allclose(constant_atlas - base, torch.full_like(base, 0.25), atol=1e-7)
    assert torch.allclose(constant_overlap, torch.tensor(0.2), atol=1e-7)
    report["checks"]["weighted_constant_fusion_and_pairwise_l1"] = True
    reversed_atlas, reversed_support, reversed_overlap = fuse_sparse_patch_residuals(base, constants.flip(0), maps[::-1], return_overlap_loss=True)
    assert torch.equal(reversed_support, support)
    assert torch.allclose(reversed_atlas, constant_atlas, atol=1e-7)
    assert torch.allclose(reversed_overlap, constant_overlap, atol=1e-7)
    report["checks"]["patch_order_invariance"] = True

    as_list, _, list_overlap = fuse_sparse_patch_residuals(base, list(residuals), plan, return_overlap_loss=True)
    as_batch, _, batch_overlap = fuse_sparse_patch_residuals(base, residuals, plan, return_overlap_loss=True)
    assert torch.equal(as_list, as_batch) and torch.equal(list_overlap, batch_overlap)
    different_sizes = [constants[0, :, :2, :2], constants[1:2]]
    variable_atlas, _, variable_overlap = fuse_sparse_patch_residuals(base, different_sizes, plan, return_overlap_loss=True)
    assert torch.allclose(variable_atlas, constant_atlas, atol=1e-7)
    assert torch.allclose(variable_overlap, constant_overlap, atol=1e-7)
    report["checks"]["batched_list_and_variable_patch_size_equivalence"] = True

    # Different predictions must be pulled toward one another, not compared
    # after fusion (which would compare a shared tensor with itself).
    independent = constants.clone().requires_grad_()
    _, _, consistency = fuse_sparse_patch_residuals(base, independent, plan, return_overlap_loss=True)
    consistency.backward()
    assert (independent.grad[0] < 0).all()
    assert (independent.grad[1] > 0).all()
    assert torch.allclose(independent.grad.sum(), torch.tensor(0.0), atol=1e-7)
    report["checks"]["independent_prediction_gradient_directions"] = True

    # Invalid entries never write, and normalized grid endpoints sample the
    # image border using exactly grid_sample's align_corners=False semantics.
    invalid_index = torch.tensor([-1, 0, 1, 2, 3, 4, 5, 6, 16, 7])
    invalid_grid = torch.zeros(1, 1, 10, 2)
    invalid_grid[0, 0, 1] = torch.tensor([-1.0, -1.0])
    invalid_grid[0, 0, 2, 0] = float("nan")
    invalid_grid[0, 0, 3, 1] = float("inf")
    invalid_grid[0, 0, 4, 0] = 1.01
    invalid_grid[0, 0, 9] = torch.tensor([1.0, 1.0])
    invalid_weight = torch.ones(10)
    invalid_weight[5] = float("nan")
    invalid_weight[6] = -1
    invalid_weight[7] = 0
    pixels = torch.arange(16).float().reshape(1, 1, 4, 4).expand(1, 3, -1, -1) / 16
    sanitized, valid_support = fuse_sparse_patch_residuals(torch.zeros_like(base), pixels, [(invalid_index, invalid_grid, invalid_weight)])
    assert torch.isfinite(sanitized).all() and valid_support.sum() == 2
    assert sanitized[:, 0, 0].eq(0).all() and sanitized[:, 1, 3].eq(15 / 16).all()
    assert torch.count_nonzero(sanitized[:, ~valid_support[0]]) == 0
    report["checks"]["nan_inf_indices_confidence_and_grid_endpoints"] = True

    empty_maps = [(torch.tensor([-1]), torch.zeros(1, 1, 1, 2), torch.ones(1))]
    empty_input = torch.rand(1, 3, 4, 4, requires_grad=True)
    empty, empty_support, empty_loss = fuse_sparse_patch_residuals(base, empty_input, empty_maps, return_overlap_loss=True)
    assert torch.equal(empty, base) and not empty_support.any() and empty_loss == 0
    empty_loss.backward()
    assert empty_input.grad is not None and torch.count_nonzero(empty_input.grad) == 0
    disjoint_maps = [(torch.tensor([0]), torch.zeros(1, 1, 1, 2), torch.ones(1)), (torch.tensor([1]), torch.zeros(1, 1, 1, 2), torch.ones(1))]
    _, _, no_overlap = fuse_sparse_patch_residuals(base, constants, disjoint_maps, return_overlap_loss=True)
    assert no_overlap == 0
    report["checks"]["empty_support_and_no_overlap_differentiable_zero"] = True
    try:
        prepare_sparse_patch_fusion([(torch.tensor([0, 0]), torch.zeros(1, 1, 2, 2), torch.ones(2))], (4, 4))
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate atlas writes within one patch were accepted")
    report["checks"]["duplicate_map_entries_rejected"] = True

    # Full double-precision patch -> fused atlas -> novel view + consistency
    # path, using predictions separated from the L1 nondifferentiable point.
    dtype = torch.float64
    fine_base = torch.rand(3, 3, 4, dtype=dtype)
    fine_maps = [
        (torch.arange(9), torch.rand(1, 1, 9, 2, dtype=dtype) * 1.4 - 0.7, torch.rand(9, dtype=dtype) + 0.2),
        (torch.arange(3, 12), torch.rand(1, 1, 9, 2, dtype=dtype) * 1.4 - 0.7, torch.rand(9, dtype=dtype) + 0.2),
    ]
    fine_plan = prepare_sparse_patch_fusion(fine_maps, (3, 4), dtype=dtype, with_overlap=True)
    fine_residuals = torch.rand(2, 3, 3, 3, dtype=dtype) * 0.03
    fine_residuals[0] -= 0.1
    fine_residuals[1] += 0.1
    fine_residuals.requires_grad_()
    novel_uv = torch.rand(1, 2, 3, 2, dtype=dtype) * 0.8 + 0.1
    target = torch.rand(1, 3, 2, 3, dtype=dtype)

    def objective(values):
        result, _, overlap_value = fuse_sparse_patch_residuals(fine_base, values, fine_plan, return_overlap_loss=True)
        image = sample_atlas(result, novel_uv)
        return (image - target).square().mean() + 0.05 * overlap_value

    passed = torch.autograd.gradcheck(objective, (fine_residuals,), eps=1e-5, atol=1e-6, rtol=1e-4)
    assert passed
    analytical = torch.autograd.grad(objective(fine_residuals), fine_residuals)[0]
    selected = (1, 1, 1, 1)
    positive, negative = fine_residuals.detach().clone(), fine_residuals.detach().clone()
    positive[selected] += 1e-5
    negative[selected] -= 1e-5
    numerical = (objective(positive) - objective(negative)) / 2e-5
    difference = float((analytical[selected] - numerical).abs())
    assert difference < 1e-8
    report["checks"]["double_complete_chain_gradcheck"] = passed
    report["checks"]["finite_difference_absolute_error"] = difference
    report["passed"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run_checks()
    serialized = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
