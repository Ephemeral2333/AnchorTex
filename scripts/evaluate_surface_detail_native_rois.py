#!/usr/bin/env python3
"""Secondary native-ROI diagnostics from actual OBJ 1024 PNGs, CPU only.

This does not select checkpoints or alter the frozen primary ranking. Crops are
input-frozen; insufficient reliable support is NA, never zero. See the separate
surface_detail_native_roi_diagnostic_v1.md for limitations of PNG and masked LPIPS.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from summarize_surface_detail_broad import read, sha, dump, csvfile, PROTOCOL, CACHE, METHODS, VIEWS

MIN_VALID_FRACTION = 0.8
KEYS = ['native_lpips', 'png_mae', 'gradient_mae']


def rgb_crop(path, box):
    with Image.open(path) as raw:
        if raw.size != (1024, 1024):
            raise RuntimeError(f'Expected native 1024 PNG: {path}')
        array = np.array(raw.convert('RGB').crop(box), dtype=np.float32) / 255.
    return torch.from_numpy(array).permute(2, 0, 1)


def metrics(prediction, target, valid, lpips_fn):
    if valid.ndim != 3 or valid.shape[0] != 1 or prediction.shape != target.shape or prediction.shape[1:] != valid.shape[1:]:
        raise ValueError('ROI image/mask dimensions disagree')
    count = int(valid.sum())
    fraction = count / valid.numel()
    answer = {'valid_pixels': count, 'roi_pixels': valid.numel(), 'valid_fraction': fraction,
              'roi_eligible': fraction >= MIN_VALID_FRACTION, **{key: None for key in KEYS}}
    if not answer['roi_eligible']:
        answer['na_reason'] = 'reliable_ROI_support_below_fixed_80_percent'; return answer
    floating = valid.float()
    answer['png_mae'] = float(((prediction - target).abs() * floating).sum() / (3 * count))
    # Same neutral content outside reliable support; boundary influence remains.
    pred_masked = prediction * floating + .5 * (1 - floating)
    target_masked = target * floating + .5 * (1 - floating)
    with torch.no_grad():
        answer['native_lpips'] = float(lpips_fn(2 * pred_masked[None] - 1, 2 * target_masked[None] - 1).reshape(()))
    mask_x = valid[..., 1:] & valid[..., :-1]
    mask_y = valid[..., 1:, :] & valid[..., :-1, :]
    dx = (prediction[..., 1:] - prediction[..., :-1]) - (target[..., 1:] - target[..., :-1])
    dy = (prediction[..., 1:, :] - prediction[..., :-1, :]) - (target[..., 1:, :] - target[..., :-1, :])
    edges = int(mask_x.sum() + mask_y.sum())
    answer['gradient_valid_edges'] = edges
    answer['gradient_mae'] = float((dx.abs() * mask_x).sum() + (dy.abs() * mask_y).sum()) / (3 * edges) if edges else None
    answer['na_reason'] = None
    if any(value is not None and not math.isfinite(value) for key, value in answer.items() if key in KEYS):
        raise RuntimeError('Nonfinite native ROI diagnostic')
    return answer


def run_step(args, protocol, lpips_fn, step):
    out = args.out if args.out else args.root / 'native_roi_diagnostic' / f'step_{step:06d}'
    out.mkdir(parents=True, exist_ok=True)
    names = protocol['validation_objects']
    folders = {m: args.root / m / f'step_{step:06d}' for m in args.methods}
    if args.unsharp_root:
        folders['unsharp'] = args.unsharp_root
    missing, records, fingerprints = [], [], {}
    scope = 'validation development diagnostic; not primary metric, candidate ranking or final-test score'
    for name in names:
        available = {}
        for method, folder in folders.items():
            qpath = folder / name / 'external_render_qa/qa.json'
            if not qpath.exists():
                missing.append({'method': method, 'object': name, 'reason': 'no completed actual-OBJ render QA'}); continue
            qa = read(qpath)
            if not qa.get('passed') or qa.get('render_resolution') != 1024:
                raise RuntimeError(f'Native render QA failed: {qpath}')
            frozen = {r['view']: r for r in protocol['objects'][name]['views']}
            qrows = {r['view']: r for r in qa['views']}
            if set(qrows) != set(VIEWS) or len(qa['views']) != 6:
                raise RuntimeError(f'Incomplete native cameras: {qpath}')
            if any(qrows[v]['detail_box'] != frozen[v]['detail_box'] for v in VIEWS):
                raise RuntimeError(f'Native ROI differs from frozen input: {qpath}')
            if method != 'unsharp':
                stage = read(folder / 'resolved_run.json')
                if stage.get('checkpoint_step') != step or stage.get('gradient_updates') != 0 or stage.get('optimizer_created') is not False:
                    raise RuntimeError(f'Not a frozen matched-step output: {folder}')
                if not (set(names) <= set(stage.get('evaluation_objects', [])) <= set(names) | set(protocol['train_objects'])):
                    raise RuntimeError(f'Evaluation objects outside frozen train/validation: {folder}')
                if name in stage.get('training_objects', []):
                    raise RuntimeError(f'Validation object is in training set: {name}')
            available[method] = folder / name / 'external_render_qa'
            fingerprints[str(qpath)] = sha(qpath)
        if not available:
            continue
        reference_method = 'M0' if 'M0' in available else next(iter(available))
        reference = available[reference_method]
        for frozen in protocol['objects'][name]['views']:
            view, box = frozen['view'], frozen['detail_box']
            labelpath = args.cache / name / 'labels_eval' / f'view_{view:03d}.pt'
            labels = torch.load(labelpath, map_location='cpu', weights_only=False)
            if bool(labels['accepted']) != frozen['metric_eligible']:
                raise RuntimeError(f'Label eligibility changed after freeze: {labelpath}')
            x0, y0, x1, y1 = box
            valid = labels['valid'][:, y0:y1, x0:x1].bool().clone()
            del labels
            fingerprints[str(labelpath)] = sha(labelpath)
            targetpath = reference / f'view_{view:03d}_GT_1024.png'
            baselinepath = reference / f'view_{view:03d}_baseline_1024.png'
            target, base = rgb_crop(targetpath, box), rgb_crop(baselinepath, box)
            gt_hash, base_hash = sha(targetpath), sha(baselinepath)
            fingerprints[str(targetpath)], fingerprints[str(baselinepath)] = gt_hash, base_hash
            def append(method, image):
                row = {'step': step, 'method': method, 'object': name, 'view': view,
                       'input_QA_view_eligible': frozen['metric_eligible'], 'roi_box': json.dumps(box),
                       **metrics(image, target, valid, lpips_fn)}
                row['aggregate_eligible'] = row['input_QA_view_eligible'] and row['roi_eligible']
                records.append(row)
            append('195', base)
            for method, folder in available.items():
                if sha(folder / f'view_{view:03d}_GT_1024.png') != gt_hash or sha(folder / f'view_{view:03d}_baseline_1024.png') != base_hash:
                    raise RuntimeError(f'GT/baseline rendering differs between methods: {method}/{name}/{view}')
                predpath = folder / f'view_{view:03d}_restored_1024.png'
                append(method, rgb_crop(predpath, box))
                fingerprints[str(predpath)] = sha(predpath)
    baseline_by_pair = {(r['object'], r['view']): r for r in records if r['method'] == '195'}
    m0_by_pair = {(r['object'], r['view']): r for r in records if r['method'] == 'M0'}
    for row in records:
        for reference_name, refmap in [('195', baseline_by_pair), ('M0', m0_by_pair)]:
            reference = refmap.get((row['object'], row['view']))
            for key in KEYS:
                row[f'vs_{reference_name}_{key}_delta'] = row[key] - reference[key] if reference and row[key] is not None and reference[key] is not None else None
    objects = []
    for method in ['195'] + list(folders):
        for name in names:
            allrows = [r for r in records if r['method'] == method and r['object'] == name]
            use = [r for r in allrows if r['aggregate_eligible']]
            objects.append({'step': step, 'method': method, 'object': name, 'available_views': len(allrows),
                            'eligible_input_views': sum(r['metric_eligible'] for r in protocol['objects'][name]['views']),
                            'eligible_rois': len(use), 'complete_outputs': len(allrows) == 6,
                            **{key: statistics.mean(r[key] for r in use if r[key] is not None) if any(r[key] is not None for r in use) else None for key in KEYS}})
    scopes = {'all9': names, 'old4': protocol['old_four_validation']}
    for axis in ['texture_tags', 'geometry_tags']:
        for tag in sorted({t for n in names for t in protocol['objects'][n][axis]}):
            scopes[axis + ':' + tag] = [n for n in names if tag in protocol['objects'][n][axis]]
    aggregate = []
    for method in ['195'] + list(folders):
        for group, members in scopes.items():
            selected = [r for r in objects if r['method'] == method and r['object'] in members]
            have = [r for r in selected if r['eligible_rois'] > 0 and r['complete_outputs']]
            complete = all(r['complete_outputs'] for r in selected)
            aggregate.append({'step': step, 'method': method, 'scope': group, 'expected_objects': len(members),
                'objects_with_usable_ROI': len(have), 'complete_method_outputs': complete,
                'full_cohort_macro_available': complete and len(have) == len(members),
                **{key: statistics.mean(r[key] for r in have if r[key] is not None) if complete and any(r[key] is not None for r in have) else None for key in KEYS}})
    qa = {'passed': not missing, 'complete_requested_outputs': not missing, 'missing': missing,
          'scope': scope, 'minimum_valid_fraction': MIN_VALID_FRACTION,
          'frozen_visual_protocol_sha256': sha(args.protocol),
          'native_diagnostic_spec_sha256': sha(ROOT / 'docs/experiments/surface_detail_native_roi_diagnostic_v1.md'),
          'script_sha256': sha(__file__), 'input_file_sha256': fingerprints,
          'GT_only_for_evaluation': True, 'test_objects_read': False, 'device': 'CPU', 'threads': 2,
          'LPIPS': 'VGG; native frozen ROI; no resize; neutral .5 on unreliable pixels in both images',
          'PNG_bit_depth': 8, 'not_primary_ranking': True,
          'generated_at_utc': datetime.now(timezone.utc).isoformat()}
    csvfile(out / 'view_metrics.csv', records); csvfile(out / 'object_metrics.csv', objects); csvfile(out / 'aggregate_metrics.csv', aggregate)
    dump(out / 'aggregates.json', aggregate); dump(out / 'qa.json', qa)
    lines = ['# 原生1024固定ROI：次要诊断', '',
        '已导出8bit PNG的原生ROI LPIPS、颜色MAE与gradient MAE，不替换主指标或晋级规则。ROI和相机资格保持冻结；可靠ROI覆盖不足80%记NA，全部对象保留。', '',
        'LPIPS无效像素在两图中均填0.5，仍可能有感受野与mask边界影响。Gradient MAE只使用两端均可靠的水平/垂直邻接边。', '',
        '[逐ROI及覆盖](view_metrics.csv) · [逐对象](object_metrics.csv) · [分组与可用对象数](aggregate_metrics.csv) · [QA和输入指纹](qa.json)', '',
        '| 方法 | 可用对象 / 9 | 完整输出 | 原生ROI LPIPS | Gradient MAE |', '|---|---:|---|---:|---:|']
    for method in ['195'] + list(folders):
        r = next(r for r in aggregate if r['method'] == method and r['scope'] == 'all9')
        fmt = lambda value: 'NA' if value is None else f'{value:.6f}'
        lines.append(f'| {method} | {r["objects_with_usable_ROI"]}/9 | {r["complete_method_outputs"]} | {fmt(r["native_lpips"])} | {fmt(r["gradient_mae"])} |')
    lines += ['', '若可用对象不足9个，上表是明确限定覆盖范围的描述，不能称完整九对象宏平均。所有方法必须在同一固定ROI资格集合比较；此脚本没有生成视觉偏好或重新排名。', '']
    (out / 'README.md').write_text('\n'.join(lines))
    print(json.dumps({'step': step, 'output': str(out), 'complete_requested_outputs': not missing, 'missing': len(missing), 'rows': len(records)}), flush=True)
    if missing and not args.allow_incomplete:
        raise RuntimeError('Incomplete outputs; use explicit --allow-incomplete only for pending-stage diagnostics')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, help='Fresh explicit directory for a single-stage diagnostic')
    p.add_argument('--root', type=Path, default=ROOT / 'output/12_surface_detail_v1/broad_architecture_v1')
    p.add_argument('--protocol', type=Path, default=PROTOCOL)
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--steps', type=int, nargs='+', default=[16500, 33000])
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    p.add_argument('--unsharp-root', type=Path)
    p.add_argument('--allow-incomplete', action='store_true')
    p.add_argument('--controls-only', action='store_true', help='Evaluate only frozen195/unsharp controls into step_000000, no training checkpoint claim')
    args = p.parse_args()
    if args.controls_only:
        if not args.unsharp_root:
            p.error('--controls-only requires --unsharp-root')
        args.methods = []; args.steps = [0]
    if args.out and len(args.steps) != 1:
        p.error('--out requires exactly one stage')
    if args.out and args.out.exists():
        p.error('--out must be a fresh directory; do not overwrite prior diagnostics')
    torch.set_num_threads(2); torch.set_num_interop_threads(2)
    protocol = read(args.protocol)
    if len(protocol['validation_objects']) != 9 or protocol['views'] != VIEWS:
        raise RuntimeError('Expected frozen nine-object six-view protocol')
    import lpips
    model = lpips.LPIPS(net='vgg').cpu().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for step in args.steps:
        run_step(args, protocol, model, step)


if __name__ == '__main__':
    main()
