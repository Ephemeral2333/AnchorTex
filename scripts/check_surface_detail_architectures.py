#!/usr/bin/env python3
"""CPU architecture invariants and Conv2d-only MAC accounting for the broad study.

No dataset or CUDA access. Conv2d MACs include the source encoder and quality
scorer at B=2,V=4,H=W=256; exclude normalization, gating, moments, interpolation,
activations, and loss/render computation. These are not end-to-end FLOPs.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.surface_detail.restorer import SurfaceDetailRestorer

VARIANTS = {
    'M0': {'fusion_mode': 'moments', 'backbone': 'unet'},
    'MQ': {'fusion_mode': 'quality', 'backbone': 'unet'},
    'MB': {'fusion_mode': 'moments', 'backbone': 'nafnet'},
    'MQB': {'fusion_mode': 'quality', 'backbone': 'nafnet'},
}


def make_variants(seed):
    result = {}
    for name, config in VARIANTS.items():
        torch.manual_seed(seed)
        result[name] = SurfaceDetailRestorer(residual_max=0.5, **config)
    # Across backbone families the scorer follows different RNG consumption.
    # Explicitly copy Q, just as the actual study initial-state files must do.
    result['MQB'].quality_scorer.load_state_dict(result['MQ'].quality_scorer.state_dict())
    return result


def shared_equal(left, right, prefix=None):
    a, b = left.state_dict(), right.state_dict()
    keys = [key for key in a if key in b and a[key].shape == b[key].shape and (prefix is None or key.startswith(prefix))]
    assert keys
    assert all(torch.equal(a[key], b[key]) for key in keys), keys
    return len(keys)


def output_head(model):
    return model.head if model.backbone == 'unet' else model.nafnet.ending


def conv_macs(model, reference, sources):
    parts, handles = {}, []
    def hook(name):
        def count(module, inputs, output):
            kh, kw = module.kernel_size
            parts[name] = parts.get(name, 0) + output.numel() * (module.in_channels // module.groups) * kh * kw
        return count
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(hook(name)))
    try:
        with torch.no_grad():
            model(reference, sources)
    finally:
        for handle in handles:
            handle.remove()
    return {'total': sum(parts.values()), 'source_encoder': sum(v for k, v in parts.items() if k.startswith('source_encoder.')),
            'quality_scorer': sum(v for k, v in parts.items() if k.startswith('quality_scorer.')),
            'by_module': parts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--legacy-source', type=Path, help='Optional preserved pre-change restorer.py, for exact output checks')
    parser.add_argument('--legacy-checkpoint', type=Path)
    parser.add_argument('--skip-macs', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    models = make_variants(20260906)
    report = {'device': 'cpu', 'seed': 20260906, 'checks': {}, 'architectures': {}}
    check = report['checks']
    check['M0_MQ_common_tensors'] = shared_equal(models['M0'], models['MQ'])
    check['MB_MQB_common_tensors'] = shared_equal(models['MB'], models['MQB'])
    check['four_group_common_source_tensors'] = [shared_equal(models['M0'], models[k], 'source_encoder.') for k in ('MQ', 'MB', 'MQB')]
    check['MQ_MQB_common_quality_tensors'] = shared_equal(models['MQ'], models['MQB'], 'quality_scorer.')

    reference = torch.randn(2, 16, 24, 32)
    sources = torch.randn(2, 4, 8, 24, 32)
    sources[:, :, 3] = torch.rand(2, 4, 24, 32) * 0.8 + 0.1
    sources[:, :, 3, :4] = 0  # zero supported views
    sources[:, 1:, 3, 4:8] = 0  # exactly one supported view
    mask = torch.tensor([[1., 1., 1., 0.], [1., 1., 1., 1.]])
    legacy_keys = {'reference_channels', 'source_channels', 'encoder_channels', 'decoder_channels', 'residual_max'}
    assert set(models['M0'].configuration()) == legacy_keys
    check['legacy_configuration_keys_unchanged'] = True
    for name, model in models.items():
        output, diagnostic = model(reference, sources, mask, True)
        assert torch.count_nonzero(output) == 0
        assert output.shape == (2, 3, 24, 32)
        assert torch.count_nonzero(diagnostic['feature_mean'][..., :4, :]) == 0
        assert torch.count_nonzero(diagnostic['feature_variance'][..., :8, :]) == 0
        assert torch.count_nonzero(diagnostic['source_weights'][..., :4, :]) == 0
        assert torch.all(diagnostic['source_weights'][0, 3] == 0)
        supported = diagnostic['source_valid_count'] > 0
        summed = diagnostic['source_weights'].sum(1)
        torch.testing.assert_close(summed[supported], torch.ones_like(summed[supported]))
        restored = SurfaceDetailRestorer(**model.configuration())
        restored.load_state_dict(model.state_dict(), strict=True)
        del restored
        report['architectures'][name] = {'parameters': sum(p.numel() for p in model.parameters()), 'config': model.configuration()}
    check['all_zero_initial_output_exact_zero_missing_moments_and_roundtrip'] = True
    baseline = report['architectures']['M0']['parameters']
    assert baseline == 6247107
    for name in ('MB', 'MQB'):
        assert 0.9 <= report['architectures'][name]['parameters'] / baseline <= 1.1
    check['NAF_parameter_target_within_10_percent'] = True

    # Nonzero residual heads ensure equality is not hidden by the initial zero.
    for plain, quality in (('M0', 'MQ'), ('MB', 'MQB')):
        nn.init.normal_(output_head(models[plain]).weight, std=0.01)
        nn.init.normal_(output_head(models[plain]).bias, std=0.01)
        output_head(models[quality]).load_state_dict(output_head(models[plain]).state_dict())
        with torch.no_grad():
            a, da = models[plain](reference, sources, mask, True)
            b, db = models[quality](reference, sources, mask, True)
        assert torch.equal(a, b), (plain, quality)
        for key in ('feature_mean', 'feature_variance', 'source_weights', 'source_weight_sum'):
            assert torch.equal(da[key], db[key]), key
    check['Q_zero_score_matches_moments_bitwise_with_nonzero_output_heads'] = True

    for name in ('MQ', 'MQB'):
        model = models[name]
        nn.init.normal_(model.quality_scorer[-1].weight, std=0.1)
        perturbed = sources.clone()
        invalid = ((sources[:, :, 3:4] == 0) | (mask[:, :, None, None, None] == 0)).expand_as(sources).clone()
        # Keep the geometric validity channel unchanged while perturbing hidden data.
        invalid[:, :, 3] = False
        assert invalid.any() and invalid.sum() > sources.numel() // 10
        perturbed[invalid] = 1e4 * torch.randn_like(perturbed[invalid])
        with torch.no_grad():
            a, da = model(reference, sources, mask, True)
            b, db = model(reference, perturbed, mask, True)
        assert torch.equal(a, b), name
        assert torch.equal(da['source_weights'], db['source_weights'])
        perm = torch.tensor([3, 1, 0, 2])
        with torch.no_grad():
            permuted = model(reference, sources[:, perm], mask[:, perm])
        torch.testing.assert_close(a, permuted, rtol=2e-5, atol=2e-6)
        train_sources = sources.clone().requires_grad_(True)
        prediction = model(reference, train_sources, mask)
        (prediction - 0.2 * torch.randn_like(prediction)).square().mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.quality_scorer[-1].weight.grad.abs().sum() > 0
        assert model.quality_scorer[0].weight.grad.abs().sum() > 0
        assert model.source_encoder[0].weight.grad.abs().sum() > 0
        assert train_sources.grad[invalid].abs().sum() == 0
        assert prediction.abs().max() <= model.residual_max
        model.zero_grad(set_to_none=True)
        none = sources.clone()
        none[:, :, 3] = 0
        no_source, no_diagnostic = model(reference, none, return_diagnostics=True)
        no_source.square().mean().backward()
        assert torch.isfinite(no_source).all()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        assert torch.count_nonzero(no_diagnostic['source_weights']) == 0
        assert torch.count_nonzero(no_diagnostic['feature_mean']) == 0
        assert torch.count_nonzero(no_diagnostic['feature_variance']) == 0
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            odd = model(torch.randn(1, 16, 25, 27), torch.cat((torch.randn(1, 2, 3, 25, 27), torch.ones(1, 2, 1, 25, 27), torch.randn(1, 2, 4, 25, 27)), 2))
        assert odd.shape == (1, 3, 25, 27)
    check['Q_trained_scores_invisible_sources_no_leak_permutation_and_backward'] = True
    check['Q_all_invalid_forward_backward_finite_and_odd_size_output'] = True

    for name, model in models.items():
        model.zero_grad(set_to_none=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            amp_prediction = model(reference, sources, mask)
            amp_loss = amp_prediction.float().square().mean()
        amp_loss.backward()
        assert torch.isfinite(amp_prediction).all(), name
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()), name
        model.zero_grad(set_to_none=True)
    check['all_four_CPU_BF16_autocast_forward_backward_finite'] = True

    if args.legacy_source:
        spec = importlib.util.spec_from_file_location('legacy_restorer', args.legacy_source)
        legacy_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy_module)
        torch.manual_seed(20260906)
        legacy = legacy_module.SurfaceDetailRestorer(**models['M0'].configuration())
        torch.manual_seed(20260906)
        fresh = SurfaceDetailRestorer(**models['M0'].configuration())
        shared_equal(legacy, fresh)
        assert set(legacy.state_dict()) == set(fresh.state_dict())
        del fresh
        check['legacy_initialization_state_keys_and_values_unchanged'] = True
        legacy.load_state_dict(models['M0'].state_dict(), strict=True)
        with torch.no_grad():
            a, da = legacy(reference, sources, mask, True)
            b, db = models['M0'](reference, sources, mask, True)
        assert torch.equal(a, b)
        for key in da:
            assert torch.equal(da[key], db[key]), key
        check['preserved_legacy_implementation_nonzero_output_and_all_old_diagnostics_bitwise'] = True
    if args.legacy_checkpoint:
        checkpoint = torch.load(args.legacy_checkpoint, map_location='cpu', weights_only=False)
        old = SurfaceDetailRestorer(**checkpoint['model_config'])
        assert checkpoint['model_config'] == old.configuration()
        old.load_state_dict(checkpoint['model'], strict=True)
        with torch.no_grad():
            assert torch.isfinite(old(reference, sources, mask)).all()
        check['real_legacy_checkpoint_strict_load_and_finite_forward'] = str(args.legacy_checkpoint)
        del old, checkpoint
    if not args.skip_macs:
        reference = torch.randn(2, 16, 256, 256)
        sources = torch.randn(2, 4, 8, 256, 256)
        sources[:, :, 3] = 1
        for name, model in models.items():
            report['architectures'][name]['conv2d_macs'] = conv_macs(model, reference, sources)
        report['mac_scope'] = {'B': 2, 'V': 4, 'H': 256, 'W': 256, 'multiply_accumulate_is_one_mac': True,
                               'excludes': ['normalization', 'elementwise operations', 'gating', 'moment reductions', 'interpolation', 'losses', 'atlas fusion', 'rendering'],
                               'warning': 'Parameter matching does not imply equal compute; report measured training time and peak memory separately.'}
    report['seconds'] = time.monotonic() - started
    report['passed'] = True
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': True, 'checks': check, 'architectures': {k: {'parameters': v['parameters'], 'conv2d_macs': v.get('conv2d_macs', {}).get('total')} for k, v in report['architectures'].items()}, 'seconds': report['seconds']}, indent=2))


if __name__ == '__main__':
    main()
