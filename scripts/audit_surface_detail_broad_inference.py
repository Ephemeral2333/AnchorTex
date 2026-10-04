#!/usr/bin/env python3
"""Input-only source-weight diagnostics at every frozen broad-study detail ROI.

A 256 chart centered on each fixed 192 ROI supplies the model context; only ROI
surface pixels enter statistics. This probes source selection, not final atlas
writeback weights, prediction fidelity, gradients, or visual preference. Single
supported sources necessarily have weight one and are NOT counted as collapse.
No evaluation labels or original GT assets are allowed to be opened.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def context_box(roi, height, width, crop):
    x0, y0, x1, y1 = map(int, roi)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('ROI outside the chart')
    if max(x1 - x0, y1 - y0) > crop or min(height, width) < crop:
        raise ValueError('ROI/context size is incompatible with checkpoint crop')
    x = min(max((x0 + x1 - crop) // 2, 0), width - crop)
    y = min(max((y0 + y1 - crop) // 2, 0), height - crop)
    return (x, y, x + crop, y + crop), (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))


def diagnostic_arrays(reference, sources, diagnostic, roi_slices):
    ys, xs = roi_slices
    def arr(t):
        return t.detach().float().cpu().numpy()
    weight = arr(diagnostic['source_weights'][0, :, 0, ys, xs])
    count = arr(diagnostic['source_valid_count'][0, 0, ys, xs])
    entropy = arr(diagnostic['source_weight_entropy'][0, 0, ys, xs])
    geometric = arr(sources[0, :, 3, ys, xs]) > 0
    support = arr(reference[0, 14, ys, xs]) > 0
    raw = arr(reference[0, 9, ys, xs]) > 0
    normalized_entropy = np.divide(entropy, np.log(np.maximum(count, 2)), out=np.zeros_like(entropy), where=count >= 2)
    baseline = geometric.astype(np.float32)
    # Use actual fractional geometric weights for the baseline, consistent with
    # the model; geometric validity is usually binary in the frozen cache.
    validity = arr(sources[0, :, 3, ys, xs]).clip(0, 1)
    baseline = validity / np.maximum(validity.sum(0, keepdims=True), 1e-6)
    baseline_entropy = -(baseline * np.log(np.maximum(baseline, 1e-12))).sum(0)
    logits = arr(diagnostic['source_quality_logits'][0, :, 0, ys, xs]) if 'source_quality_logits' in diagnostic else np.zeros_like(weight)
    if not all(np.isfinite(a).all() for a in (weight, count, entropy, normalized_entropy, logits)):
        raise RuntimeError('Nonfinite source diagnostics')
    if np.any(weight < -1e-6) or np.any(weight > 1 + 1e-5):
        raise RuntimeError('Source weights outside probability range')
    if not np.allclose(weight.sum(0)[count > 0], 1, atol=2e-5, rtol=2e-5):
        raise RuntimeError('Supported source weights do not sum to one')
    if np.any(weight[~geometric] != 0):
        raise RuntimeError('An invisible source received nonzero weight')
    fields = {
        'count': count, 'raw': raw.astype(np.float32), 'entropy': entropy,
        'normalized_entropy': normalized_entropy,
        'max_weight': weight.max(0), 'effective_sources': np.where(count > 0, np.exp(entropy), 0),
        'baseline_entropy': baseline_entropy,
        'weight_l1_from_geometry': np.abs(weight - baseline).sum(0),
        'logit_min': np.min(np.where(geometric, logits, np.inf), axis=0),
        'logit_max': np.max(np.where(geometric, logits, -np.inf), axis=0),
    }
    pixels = {key: value[support] for key, value in fields.items()}
    return pixels, {'weights': weight, 'support': support, 'raw': raw, 'count': count,
                    'max_weight': fields['max_weight'], 'entropy_normalized': normalized_entropy,
                    'base': arr(reference[0, :3, ys, xs]).transpose(1, 2, 0)}


def merge_pixels(parts):
    if not parts:
        return {key: np.empty(0) for key in ('count', 'raw', 'entropy', 'normalized_entropy', 'max_weight', 'effective_sources', 'baseline_entropy', 'weight_l1_from_geometry', 'logit_min', 'logit_max')}
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def average(values):
    return float(np.mean(values, dtype=np.float64)) if len(values) else None


def statistics(pixels, selection=None):
    if selection is None:
        selection = np.ones(len(pixels['count']), dtype=bool)
    data = {key: value[selection] for key, value in pixels.items()}
    n = len(data['count']); supported = data['count'] > 0; multi = data['count'] >= 2
    max_weights = data['max_weight'][multi]
    return {
        'surface_pixels': n,
        'supported_pixels': int(supported.sum()), 'multi_source_pixels': int(multi.sum()),
        'zero_source_fraction': average((data['count'] == 0).astype(float)),
        'one_source_fraction': average((data['count'] == 1).astype(float)),
        'mean_valid_sources': average(data['count']),
        'raw_point_supported_fraction': average(data['raw']),
        'entropy_nats_supported_mean': average(data['entropy'][supported]),
        'entropy_normalized_multi_source_mean': average(data['normalized_entropy'][multi]),
        'max_weight_supported_mean': average(data['max_weight'][supported]),
        'max_weight_multi_source_mean': average(max_weights),
        'max_weight_multi_source_p95': float(np.quantile(max_weights, .95)) if len(max_weights) else None,
        'dominance_ge_0_95_multi_source_fraction': average((max_weights >= .95).astype(float)),
        'effective_sources_supported_mean': average(data['effective_sources'][supported]),
        'entropy_minus_geometry_multi_source_mean': average((data['entropy'] - data['baseline_entropy'])[multi]),
        'weight_l1_from_geometry_supported_mean': average(data['weight_l1_from_geometry'][supported]),
        'visible_logit_min': float(data['logit_min'][supported].min()) if supported.any() else None,
        'visible_logit_max': float(data['logit_max'][supported].max()) if supported.any() else None,
    }


def grouped(pixels):
    n = pixels['count']; raw = pixels['raw'] > 0
    groups = {'all_surface': np.ones(len(n), dtype=bool), 'no_source': n == 0, 'one_source': n == 1,
              'multiple_sources': n >= 2, 'raw_point_supported': raw, 'raw_point_unobserved': ~raw,
              'multiple_sources_raw_point_supported': (n >= 2) & raw,
              'multiple_sources_raw_point_unobserved': (n >= 2) & ~raw}
    return {name: statistics(pixels, selection) for name, selection in groups.items()}


def scalar_image(values, support, scale=1):
    x = np.clip(values / scale, 0, 1)
    colors = np.stack([x, 1 - np.abs(2 * x - 1), 1 - x], axis=-1)
    colors[~support] = .14
    return Image.fromarray((colors * 255).astype(np.uint8))


def heatmap_row(maps, view, source_ids, accepted):
    h, w = maps['support'].shape
    labels = ['Input RGB', 'max weight [0,1]', 'H/log(K), K>=2', 'valid sources /4', 'raw point support']
    tiles = [Image.fromarray((maps['base'].clip(0, 1) * 255).astype(np.uint8)),
             scalar_image(maps['max_weight'], maps['support']),
             scalar_image(maps['entropy_normalized'], maps['support'] & (maps['count'] >= 2)),
             scalar_image(maps['count'], maps['support'], 4), scalar_image(maps['raw'].astype(float), maps['support'])]
    for slot, original in enumerate(source_ids):
        labels.append(f'w slot {slot} input {original}')
        tiles.append(scalar_image(maps['weights'][slot], maps['support']))
    row = Image.new('RGB', (len(tiles) * (w + 8) + 8, h + 48), 'white')
    draw = ImageDraw.Draw(row)
    draw.text((8, 2), f'View {view:02d}; ROI surface only; QA {"accepted" if accepted else "excluded, diagnostic retained"}', fill='black')
    for index, (label, tile) in enumerate(zip(labels, tiles)):
        x = 8 + index * (w + 8)
        draw.text((x, 20), label, fill='black'); row.paste(tile, (x, 40))
    return row


def cpu_self_test():
    from scripts.train_surface_detail import ObjectData
    from models.surface_detail.restorer import SurfaceDetailRestorer
    torch.manual_seed(3)
    reference = torch.randn(16, 32, 32); reference[14] = 1; reference[9] = 0
    grid = torch.stack(torch.meshgrid(torch.linspace(-.95, .95, 32), torch.linspace(-.95, .95, 32), indexing='ij'), -1).flip(-1).repeat(5, 1, 1, 1)
    validity = torch.ones(5, 1, 32, 32); validity[:, :, :4] = 0; validity[1:, :, 4:8] = 0
    holder = SimpleNamespace(device=torch.device('cpu'), args=SimpleNamespace(sources=4), sources=torch.randn(5, 8, 16, 16), views={0: {'reference': reference, 'source_grid': grid, 'source_valid': validity}})
    ref, src = ObjectData.patch(holder, (0, (0, 0, 32, 32)))
    model = SurfaceDetailRestorer(fusion_mode='quality', encoder_channels=(4, 8, 4), decoder_channels=(8, 16, 24, 32)).eval()
    with torch.no_grad():
        _, diagnostics = model(ref, src, return_diagnostics=True)
    pixels, maps = diagnostic_arrays(ref, src, diagnostics, (slice(None), slice(None)))
    stats = grouped(pixels)
    assert stats['all_surface']['surface_pixels'] == 1024
    assert stats['all_surface']['zero_source_fraction'] == .125
    assert stats['all_surface']['one_source_fraction'] == .125
    assert abs(stats['multiple_sources']['entropy_normalized_multi_source_mean'] - 1) < 1e-6
    assert stats['one_source']['dominance_ge_0_95_multi_source_fraction'] is None
    assert stats['multiple_sources']['dominance_ge_0_95_multi_source_fraction'] == 0
    assert stats['all_surface']['weight_l1_from_geometry_supported_mean'] == 0
    box, slices = context_box([8, 9, 24, 25], 32, 32, 24)
    assert box == (4, 5, 28, 29) and slices == (slice(4, 20), slice(4, 20))
    assert heatmap_row(maps, 0, [0, 1, 2, 3], True).height == 80
    print(json.dumps({'passed': True, 'device': 'cpu', 'checks': ['frozen ObjectData.patch interface', 'masked moments diagnostics', 'no-source and one-source denominators', 'uniform multi-source entropy', 'geometry-weight comparison', 'centered ROI context', 'heatmap construction'], 'gpu_used': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'docs/experiments/surface_detail_broad_visual_protocol_v1.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    if args.self_test:
        cpu_self_test(); return
    if args.checkpoint is None or args.dataset is None or args.out is None:
        parser.error('--checkpoint, --dataset and --out are required unless --self-test')
    if args.out.exists():
        parser.error('Use a new output directory to preserve prior audit artifacts')
    args.out.mkdir(parents=True)
    protocol = json.loads(args.protocol.read_text())
    names = protocol['validation_objects']; views = protocol['views']
    if len(names) != 9 or len(set(names)) != 9 or len(views) != 6 or set(names) & set(protocol['train_objects']):
        raise ValueError('Expected frozen 9 validation objects and 6 views')
    for name in names:
        if Path(name).name != name or name in ['.', '..']:
            raise ValueError('Invalid object identity')
        if [r['view'] for r in protocol['objects'][name]['views']] != views:
            raise ValueError('Every validation object must retain all six frozen views')
    forbidden_events = []; tensor_reads = []; open_count = 0
    gt_root = (ROOT / 'datasets/google_scanned_objects/meshes/google_scanned_objects').resolve()
    allowed_tensors = {args.checkpoint.resolve()}
    for name in names:
        allowed_tensors.add((args.dataset / name / 'input/object.pt').resolve())
        allowed_tensors.update((args.dataset / name / f'geometry_cache/view_{v:03d}.pt').resolve() for v in views)
    def forbidden(path):
        try:
            path = Path(os.fsdecode(path)).resolve()
        except (ValueError, TypeError):
            return False
        return any(p in {'labels_train', 'labels_eval'} for p in path.parts) or path == gt_root or gt_root in path.parents
    def hook(event, event_args):
        nonlocal open_count
        if event == 'open':
            open_count += 1
            if forbidden(event_args[0]):
                forbidden_events.append(str(event_args[0])); raise PermissionError('GT/label open forbidden: ' + str(event_args[0]))
    sys.addaudithook(hook)
    original_load = torch.load
    def load(path, *a, **kw):
        filename = path if isinstance(path, (str, bytes, os.PathLike)) else getattr(path, 'name', None)
        if filename is None or Path(filename).resolve() not in allowed_tensors or forbidden(filename):
            forbidden_events.append(str(filename)); raise PermissionError('Non-allowlisted tensor open: ' + str(filename))
        tensor_reads.append(str(Path(filename).resolve()))
        return original_load(path, *a, **kw)
    torch.load = load
    started = time.perf_counter(); error = None; rows = []; object_records = {}; object_stats = []
    try:
        from scripts.train_surface_detail import ObjectData
        from models.surface_detail.restorer import SurfaceDetailRestorer
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if set(names) & set(checkpoint['training_objects']):
            raise ValueError('Checkpoint trained on validation object')
        config = checkpoint['config']; crop = int(config['crop']); source_count = int(config['sources'])
        if source_count != 4 or config['condition'] not in ('multi', 'multiview') or crop != 256:
            raise ValueError('Expected frozen multi-source=4, crop=256 input contract')
        device = torch.device(args.device)
        model = SurfaceDetailRestorer(**checkpoint['model_config']).to(device).eval()
        model.load_state_dict(checkpoint['model'], strict=True)
        amp = bool(config['amp']) and args.device == 'cuda'
        resolved = {'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': sha(args.checkpoint),
                    'checkpoint_step': checkpoint['step'], 'model_config': checkpoint['model_config'],
                    'dataset': str(args.dataset.resolve()), 'protocol_sha256': sha(args.protocol),
                    'script_sha256': sha(__file__), 'validation_objects': names, 'chart_crop': crop,
                    'roi_size': protocol['roi_size'], 'device': args.device, 'threads': args.threads, 'amp_bfloat16': amp,
                    'weight_interpretation': ('input-support geometry baseline only; moments source weights are independent of the trained restoration parameters, so checkpoint step does not measure model quality' if model.fusion_mode == 'moments' else 'learned source-selection diagnostics, requiring separate fidelity evaluation'),
                    'mode': 'fixed_ROI_context_source_weight_probe_no_atlas_writeback',
                    'no_label_guard': 'Python open hook plus strict tensor path allowlist',
                    'source_slot_identity': 'indices into input/object.pt source tensor; not inferred camera names',
                    'dominance_indicator': 'max weight >= 0.95 among pixels with at least two valid sources; descriptive, not proof of harmful collapse',
                    'aggregation': 'Surface pixels only. Per-object summaries pool its fixed ROI pixels; all9 macro equally averages object means. Pixel counts are not independent research samples.',
                    'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in [ROOT / 'models/surface_detail/restorer.py', ROOT / 'models/surface_detail/nafnet.py', ROOT / 'scripts/train_surface_detail.py']}}
        write(args.out / 'resolved_run.json', resolved)
        with torch.inference_mode():
            for name in names:
                input_path = args.dataset / name / 'input/object.pt'
                input_data = torch.load(input_path, map_location='cpu', weights_only=False)
                input_hash = sha(input_path)
                holder = SimpleNamespace(device=device, args=SimpleNamespace(sources=source_count), sources=input_data['source'].float().to(device), views={})
                del input_data
                parts = []; accepted_parts = []; images = []; view_results = []
                for entry in protocol['objects'][name]['views']:
                    view = entry['view']; path = args.dataset / name / f'geometry_cache/view_{view:03d}.pt'
                    if sha(path) != entry['geometry_sha256']:
                        raise RuntimeError('Frozen geometry fingerprint changed: ' + str(path))
                    geometry = torch.load(path, map_location='cpu', weights_only=False)
                    h, w = geometry['reference'].shape[-2:]
                    box, roi_slices = context_box(entry['detail_box'], h, w, crop)
                    holder.views = {view: geometry}
                    ref, src = ObjectData.patch(holder, (view, box))
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=True) if amp else nullcontext():
                        _, diagnostic = model(ref, src, return_diagnostics=True)
                    x0, y0, x1, y1 = box
                    top = geometry['source_valid'][:, :, y0:y1, x0:x1].float().to(device).mean((1, 2, 3)).argsort(descending=True)[:source_count].cpu().tolist()
                    pixels, maps = diagnostic_arrays(ref, src, diagnostic, roi_slices)
                    parts.append(pixels)
                    if entry['metric_eligible']:
                        accepted_parts.append(pixels)
                    groups = grouped(pixels)
                    record = {'object': name, 'view': view, 'roi': entry['detail_box'], 'context_box': box,
                              'metric_eligible': entry['metric_eligible'], 'selected_input_source_indices': top,
                              'geometry_sha256': entry['geometry_sha256'], 'groups': groups}
                    view_results.append(record)
                    for group, stats in groups.items():
                        rows.append({'object': name, 'view': view, 'metric_eligible': entry['metric_eligible'], 'group': group, **stats})
                    images.append(heatmap_row(maps, view, top, entry['metric_eligible']))
                    del geometry, diagnostic, ref, src, maps
                    holder.views = {}
                canvas = Image.new('RGB', (max(im.width for im in images), sum(im.height for im in images) + 44), 'white')
                draw = ImageDraw.Draw(canvas); draw.text((8, 4), name, fill='black')
                draw.text((8, 21), 'Scalar colors: blue=0, green=0.5, red=1; gray=not applicable. A dominant source can be appropriate.', fill='black')
                y = 44
                for im in images:
                    canvas.paste(im, (0, y)); y += im.height
                image_name = name + '_weights.jpg'; canvas.save(args.out / image_name, quality=90)
                groups_all = grouped(merge_pixels(parts)); groups_accepted = grouped(merge_pixels(accepted_parts))
                object_records[name] = {'input_sha256': input_hash, 'heatmap': image_name, 'all_six_ROIs': groups_all,
                                        'input_QA_accepted_ROIs': groups_accepted, 'views': view_results,
                                        'texture_tags': protocol['objects'][name]['texture_tags'], 'geometry_tags': protocol['objects'][name]['geometry_tags']}
                object_stats.append(groups_accepted['all_surface'])
                write(args.out / (name + '_statistics.json'), object_records[name])
                print('[weights] ' + json.dumps({'object': name, 'views': len(view_results), **groups_accepted['all_surface']}), flush=True)
                del holder, parts, accepted_parts, images, canvas; gc.collect()
        macro = {}
        for key in object_stats[0]:
            if key.endswith('pixels'):
                continue
            values = [obj[key] for obj in object_stats if obj[key] is not None]
            macro[key] = {'object_macro_mean': average(values), 'objects_with_defined_value': len(values)}
        report = {'completed': True, 'views': sum(len(v['views']) for v in object_records.values()),
                  'objects': object_records, 'all9_accepted_ROI_object_macro': macro, 'labels_loaded': False,
                  'gradients_measured': False, 'fidelity_metrics_measured': False,
                  'limits': ['Fixed ROI probes are not complete surfaces or exact atlas inference patches.',
                             'Normalized entropy and dominance are defined only for at least two visible sources.',
                             'Weight concentration can be appropriate selection; harmful collapse requires independent visual evidence.',
                             'No fidelity or generalization claim follows from these weight diagnostics.']}
        write(args.out / 'statistics.json', report)
        with (args.out / 'view_group_statistics.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        (args.out / 'README.md').write_text('# 固定 ROI 来源权重审计\n\n使用所有 9 个 validation 的 54 个预登记 ROI，仅访问推理输入。每个 ROI 以 256 chart 提供上下文，统计限于原 192 ROI 的表面像素。\n\n单来源权重为 1 属于正常情况；集中率只统计至少两个有效来源的位置。低熵和集中权重本身不证明退化，应结合相应模型的最终纹理检查。\n\n[逐对象和分组数据](statistics.json) · [逐视角表](view_group_statistics.csv) · [输入读取审计](no_label_audit.json)\n\n' + '\n'.join(f'- [{name}]({name}_weights.jpg)' for name in names) + '\n')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        torch.load = original_load
    audit = {'passed': error is None and not forbidden_events and len(object_records) == 9,
             'error': error, 'forbidden_read_attempts': forbidden_events, 'python_open_events': open_count,
             'tensor_reads': tensor_reads, 'labels_loaded': False, 'objects_completed': len(object_records),
             'elapsed_seconds': time.perf_counter() - started}
    write(args.out / 'no_label_audit.json', audit)
    print('[done] ' + json.dumps({k: v for k, v in audit.items() if k != 'tensor_reads'}), flush=True)
    if error:
        raise SystemExit(error)


if __name__ == '__main__':
    main()
