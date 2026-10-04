#!/usr/bin/env python3
"""Bounded CPU checks for the new evidence/spectrum wrapper only."""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from models.surface_detail.evidence_restorer import SurfaceEvidenceRestorer, masked_gaussian_lowpass
from models.surface_detail.restorer import SurfaceDetailRestorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(438)
    start = time.monotonic()
    results = {}
    kwargs = dict(encoder_channels=(8, 8, 8), naf_width=4,
                  naf_encoder_blocks=(1, 1, 1), naf_middle_blocks=1,
                  naf_decoder_blocks=(1, 1, 1), backbone='nafnet', residual_max=.5)
    reference = torch.rand(2, 16, 24, 32)
    reference[:, 14:15] = 1
    reference[:, 14:15, 7:12, 9:17] = 0
    reference[:, 14:15, :2] = 0
    reference[:, 9:10] = 0
    sources = torch.rand(2, 3, 8, 24, 32)
    sources[:, :, 3:4] = (torch.rand(2, 3, 1, 24, 32) > .15).float()
    sources[:, :, 4:5] = 0

    old = SurfaceDetailRestorer(**kwargs)
    models = {mode: SurfaceEvidenceRestorer(**kwargs, spectrum_mode=mode)
              for mode in ('off', 'fixed', 'evidence')}
    for model in models.values():
        model.load_state_dict(old.state_dict(), strict=True)
        assert set(model.state_dict()) == set(old.state_dict())
        actual = model(reference, sources)
        assert torch.equal(actual, torch.zeros_like(actual))
    results['zero_initialization_all_modes'] = True
    results['strict_legacy_state_keys_all_modes'] = True

    with torch.no_grad():
        old.nafnet.ending.weight.normal_(0, .02)
        old.nafnet.ending.bias.normal_(0, .02)
        for model in models.values():
            model.load_state_dict(old.state_dict(), strict=True)
    expected, old_diag = old(reference, sources, return_diagnostics=True)
    actual, off_diag = models['off'](reference, sources, return_diagnostics=True)
    assert torch.equal(expected, actual)
    assert old_diag.keys() == off_diag.keys()
    assert all(torch.equal(old_diag[k], off_diag[k]) for k in old_diag)
    results['off_legacy_nonzero_forward_and_diagnostics_bit_exact'] = True

    for mode, model in models.items():
        restored = SurfaceEvidenceRestorer(**model.configuration())
        restored.load_state_dict(model.state_dict(), strict=True)
        assert torch.equal(model(reference, sources), restored(reference, sources))
    results['configuration_roundtrip_all_modes'] = True

    full = SurfaceEvidenceRestorer()
    results['default_parameter_count'] = sum(p.numel() for p in full.parameters())
    assert results['default_parameter_count'] == 6330115
    del full

    mask = reference[:, 14:15]
    constant = torch.tensor([.13, .54, .91])[None, :, None, None].expand(2, 3, 24, 32)
    hidden = torch.where(mask > 0, constant, torch.full_like(constant, float('nan')))
    filtered = masked_gaussian_lowpass(hidden, mask, 2)
    target = constant * mask
    error = float((filtered - target).abs().max())
    assert error < 5e-7
    assert torch.equal(filtered * (1-mask), torch.zeros_like(filtered))
    assert torch.equal(masked_gaussian_lowpass(hidden, torch.zeros_like(mask), 2), torch.zeros_like(hidden))
    tiny = masked_gaussian_lowpass(torch.ones(1, 3, 1, 2), torch.ones(1, 1, 1, 2), 2)
    assert torch.equal(tiny, torch.ones_like(tiny))
    results['constant_holes_background_max_error'] = error
    results['empty_mask_and_tiny_boundary_safe'] = True

    for mode in ('fixed', 'evidence'):
        model = models[mode]
        changed_src = sources.clone()
        invalid = (sources[:, :, 3:4] == 0)
        changed_src = torch.where(invalid, torch.full_like(changed_src, float('nan')), changed_src)
        changed_src[:, :, 3:4] = sources[:, :, 3:4]
        expected = model(reference, sources)
        changed = model(reference, changed_src)
        assert torch.equal(expected, changed)
        assert torch.isfinite(changed).all()
        assert float((changed.detach() * (1-mask)).abs().max()) == 0
        assert float(changed.detach().abs().max()) <= model.residual_max + 1e-6
        permuted = model(reference, sources[:, [2, 0, 1]])
        assert torch.allclose(expected, permuted, atol=2e-7, rtol=1e-6)
        drop = torch.tensor([[1., 0., 1.], [1., 0., 1.]])
        altered = sources.clone()
        altered[:, 1] = 10000
        assert torch.equal(model(reference, sources, drop), model(reference, altered, drop))
    results['invalid_source_isolation_and_zero_surface_output'] = True
    results['source_permutation_and_dropped_view_isolation'] = True
    results['same_residual_bound'] = True

    model = models['evidence']
    changed_ref = torch.where(mask > 0, reference, torch.full_like(reference, float('nan')))
    changed_ref[:, 14:15] = mask
    a = model.input_evidence(reference, sources)
    b = model.input_evidence(changed_ref, sources)
    assert all(torch.equal(a[k], b[k]) for k in a)
    results['evidence_ignores_reference_values_outside_surface'] = True
    for mode in ('fixed', 'evidence'):
        _, diag = models[mode](reference, sources, return_diagnostics=True)
        assert torch.equal(diag['spectrum_raw_residual'], models['off'](reference, sources))
    results['all_modes_have_bit_identical_raw_learned_proposal'] = True
    ref = torch.zeros(1, 16, 24, 32)
    ref[:, 14:15] = 1
    src = torch.zeros(1, 2, 8, 24, 32)
    ref[:, 9:10] = 1
    zero = model.input_evidence(ref, src)
    assert torch.equal(zero['evidence_confidence'], torch.zeros_like(zero['evidence_confidence']))
    assert torch.equal(zero['evidence_gate'], torch.full_like(zero['evidence_gate'], .1))
    ref[:, 9:10] = 0
    src[:, 0, 3:4] = 1
    src[:, 0, :3] = torch.rand(1, 3, 24, 32)
    src[:, :, 5:6] = 1
    single = model.input_evidence(ref, src)
    assert torch.equal(single['evidence_corroboration'], torch.zeros_like(single['evidence_corroboration']))
    assert torch.equal(single['evidence_confidence'], single['evidence_raw_support'])
    assert float(single['evidence_confidence'].max()) == 0
    ref[:, 9:10] = 1
    single_raw = model.input_evidence(ref, src)
    assert torch.allclose(single_raw['evidence_confidence'], torch.ones_like(single_raw['evidence_confidence']))
    ref[:, 9:10] = 0
    src[:, 1] = src[:, 0]
    coherent = model.input_evidence(ref, src)
    src[:, 1, :3] = 1-src[:, 0, :3]
    opposing = model.input_evidence(ref, src)
    coherent_mean = float(coherent['evidence_confidence'].mean())
    opposing_mean = float(opposing['evidence_confidence'].mean())
    assert coherent_mean > .1 and opposing_mean < 1e-7
    assert coherent['evidence_confidence'].max() <= .5 + 1e-6
    results['zero_source_floor_even_with_reference_raw_support'] = True
    results['single_source_does_not_imply_consensus'] = True
    results['direct_raw_support_can_support_single_source'] = True
    results['two_source_coherent_confidence_mean'] = coherent_mean
    results['two_source_opposing_confidence_mean'] = opposing_mean

    model.zero_grad(set_to_none=True)
    predicted = model(reference, sources)
    objective = (predicted - torch.randn_like(predicted)*.02).square().mean()
    objective.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert float(model.nafnet.ending.weight.grad.abs().sum()) > 0
    assert float(next(model.source_encoder.parameters()).grad.abs().sum()) > 0
    results['finite_backward_reaches_head_and_source_encoder'] = True

    with torch.autocast('cpu', dtype=torch.bfloat16):
        bf16 = model(reference, sources)
        filtered_bf16 = masked_gaussian_lowpass(hidden, mask, 2)
    assert bf16.dtype == torch.float32 and torch.isfinite(bf16).all()
    assert filtered_bf16.dtype == torch.float32
    results['bf16_path_uses_finite_fp32_filter_and_output'] = True

    results.update(status='passed', device='cpu', threads=args.threads,
                   elapsed_seconds=time.monotonic()-start,
                   scope='New spectrum/evidence wrapper only; no GPU or training; no final-atlas color invariance claim.')
    rendered = json.dumps(results, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered+'\n')
    print(rendered)


if __name__ == '__main__':
    main()
