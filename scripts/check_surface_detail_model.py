#!/usr/bin/env python3
"""Run focused restorer contract checks without data or pretrained weights.

Example:
    python scripts/check_surface_detail_model.py --device cuda --output /tmp/detail_checks.json

These checks validate implementation contracts, not restoration quality.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.surface_detail import SurfaceDetailRestorer


def check_cpu():
    torch.manual_seed(5)
    torch.set_num_threads(2)
    model = SurfaceDetailRestorer(
        encoder_channels=(8, 16, 8), decoder_channels=(8, 16, 24, 32)
    )
    reference = torch.rand(2, 16, 33, 35)
    sources = torch.rand(2, 3, 8, 33, 35)
    sources[:, :, 3] = (sources[:, :, 3] > 0.35).float()
    residual = model(reference, sources)
    assert residual.shape == (2, 3, 33, 35), "Decoder lost an odd spatial dimension"
    assert torch.count_nonzero(residual) == 0, "Residual must initialize exactly to zero"

    # A nonzero target is necessary: output.square() has zero gradient at init.
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for step in range(2):
        optimizer.zero_grad()
        residual = model(reference, sources)
        loss = (residual - 0.1 * reference[:, :3]).square().mean()
        loss.backward()
        assert torch.isfinite(loss), "Training loss is not finite"
        assert model.head.weight.grad.abs().sum() > 0, "Residual head received no gradient"
        encoder_gradient = model.source_encoder[0].weight.grad
        if step == 0:
            assert torch.count_nonzero(encoder_gradient) == 0, "Zero head should initially block encoder gradients"
        else:
            assert encoder_gradient.abs().sum() > 0, "Encoder must receive gradients after the head updates"
        optimizer.step()

    with torch.no_grad():
        prediction = model(reference, sources)
        assert prediction.abs().max() <= 0.25, "Residual exceeds configured bound"
        reordered = model(reference, sources[:, [2, 0, 1]])
        assert torch.allclose(prediction, reordered, atol=2e-6), "Fusion depends on source order"

        changed = torch.where(sources[:, :, 3:4] == 0, torch.full_like(sources, 1e5), sources)
        changed[:, :, 3] = sources[:, :, 3]
        assert torch.equal(prediction, model(reference, changed)), "Invisible source content leaked into prediction"

        _, diagnostics = model(reference, sources[:, :1], return_diagnostics=True)
        assert torch.count_nonzero(diagnostics["feature_variance_mean"]) == 0, "Single-source variance is not zero"
        unsupported, diagnostics = model(
            reference, sources, source_mask=torch.zeros(2, 3), return_diagnostics=True
        )
        assert torch.isfinite(unsupported).all(), "All-invalid sources produce nonfinite residuals"
        assert torch.count_nonzero(diagnostics["feature_variance_mean"]) == 0
        assert torch.count_nonzero(diagnostics["source_weight_sum"]) == 0

        for mask in (torch.ones(2, 3), torch.ones(2, 3, 33, 35), torch.ones(2, 3, 1, 33, 35)):
            assert torch.equal(prediction, model(reference, sources, source_mask=mask)), "Equivalent mask layouts differ"

    # A fully dropped view must not affect predictions or receive gradients.
    differentiable_sources = sources.clone().requires_grad_()
    source_mask = torch.ones(2, 3)
    source_mask[:, 1] = 0
    loss = model(reference, differentiable_sources, source_mask=source_mask).square().mean()
    loss.backward()
    assert torch.count_nonzero(differentiable_sources.grad[:, 1]) == 0, "Dropped source received gradients"
    assert differentiable_sources.grad[:, 0].abs().sum() > 0, "Visible source input received no gradients"

    try:
        model(reference, sources, source_mask=torch.ones(2, 4))
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid source mask shape was accepted")

    return {
        "status": "passed",
        "checks": [
            "odd spatial dimensions preserved", "exact zero initialization",
            "head then encoder gradient propagation", "bounded residual",
            "source permutation invariance", "invalid source content isolation",
            "single-source and no-source moments", "equivalent mask layouts",
            "zero gradient to dropped source", "invalid shape rejected",
        ],
    }


def check_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.cuda.reset_peak_memory_stats()
    model = SurfaceDetailRestorer(decoder_channels=(24, 48, 96, 144)).cuda()
    reference = torch.rand(1, 16, 32, 32, device="cuda")
    sources = torch.rand(1, 3, 8, 32, 32, device="cuda")
    sources[:, :, 3] = 1
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast("cuda", dtype=dtype):
        residual = model(reference, sources)
        loss = (residual.float() - 0.1 * reference[:, :3]).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    assert torch.isfinite(loss), "Autocast GPU loss is not finite"
    assert model.head.weight.grad.abs().sum() > 0, "GPU residual head received no gradient"
    return {
        "status": "passed",
        "gpu": torch.cuda.get_device_name(0),
        "autocast_dtype": str(dtype),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"cpu": check_cpu()}
    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        report["cuda"] = check_cuda()
    default = SurfaceDetailRestorer()
    pilot = SurfaceDetailRestorer(decoder_channels=(24, 48, 96, 144))
    report["default_parameters"] = sum(p.numel() for p in default.parameters())
    report["pilot_parameters"] = sum(p.numel() for p in pilot.parameters())
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
