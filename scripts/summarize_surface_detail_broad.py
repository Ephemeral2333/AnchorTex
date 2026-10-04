#!/usr/bin/env python3
"""Freeze input-only visual protocol, then summarize the broad architecture study.

The default command reads completed evaluations; --freeze-protocol reads only
train/validation source RGB, cached input geometry, and the OLD pilot ROI records.
Missing objects are errors unless --allow-incomplete is explicitly selected.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
VIEWS = [0, 4, 9, 14, 2, 5]
METHODS = ['M0', 'MQ', 'MB', 'MQB']
METRICS = ['lpips', 'mae', 'psnr', 'point_mae']
PROTOCOL = ROOT / 'docs/experiments/surface_detail_broad_visual_protocol_v1.json'
CACHE = ROOT / 'datasets/surface_detail_v1_broad_v1'
EXCLUDED = {'TABLEWARE_SET': 'Historical upstream geometry identity mismatch',
            'TWISTED_PUZZLE': 'Historical upstream geometry identity mismatch',
            'Smith_Hawken_Woven_BasketTray_Organizer_with_3_Compartments_95_x_9_x_13': 'Fewer than two accepted training cameras'}


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dump(p, data):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def csvfile(p, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(p).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def labels(name):
    """Manual categories frozen after inspecting source cameras 0/2/4/6 only.

    These labels describe visible input content, not recoverability or performance.
    A small ceramic maker mark is secondary pattern content, not a text benchmark.
    """
    t, g = [], []
    if any(x in name for x in ['Dishtowel', 'Towel', 'Bath_Sheet', 'Sushi_Mat', 'Target_Basket', 'Natural_Finish_Fabric']):
        t.append('regular_weave_or_stripes')
    if any(x in name for x in ['Clock', 'School_Bus', 'TABLEWARE_SET', 'TEA_SET', 'PUZZLE', 'TWIST_SHAPE', 'Bistro_', 'Flippin_', 'VEGETABLE_GARDEN', 'Medallion', 'Damask', 'Pressure_Cooker']):
        t.append('local_graphics_or_marks')
    if any(x in name for x in ['Porcelain', 'Ramekin', 'Bead_Cereal', 'Ecoforms_', 'Sterilite_', 'Spritz_', 'Foobler', 'Victor_', 'Bamboo_Ceramic', 'Pressure_Cooker']):
        t.append('smooth_low_texture')
    if name == 'Squirrel':
        t.append('irregular_natural_texture')
    if name == 'Embark_Lunch_Cooler_Blue':
        t += ['smooth_low_texture', 'local_graphics_or_marks']
    if name == 'Ubisoft_RockSmith_Real_Tone_Cable_Xbox_360':
        t.append('smooth_low_texture')
    if any(x in name for x in ['Towel', 'Dishtowel', 'Bath_Sheet', 'Sushi_Mat', 'Plate', 'Tray_Rectangle', 'TABLEWARE_SET', 'PUZZLE', 'TWIST_SHAPE', 'VEGETABLE_GARDEN', 'Victor_', 'Cable_']):
        g.append('thin_or_sheet_like')
    if any(x in name for x in ['Clock', 'School_Bus', 'Sterilite_', 'TABLEWARE_SET', 'TEA_SET', 'PUZZLE', 'TWIST_SHAPE', 'Basket', 'Coffee_Mug', 'Pitcher', 'Teapot', 'Spoon_Rest', 'Flippin_', 'VEGETABLE_GARDEN', 'Cooler_', 'Pressure_Cooker', 'Cable_', 'Squirrel']):
        g.append('concavity_parts_or_occlusion')
    if any(x in name for x in ['Cup_', 'Bowl', 'Ramekin', 'Cereal_Bowl']):
        g.append('concavity_parts_or_occlusion')
    return {'texture_tags': sorted(set(t)), 'geometry_tags': sorted(set(g)),
            'source_review_views': [0, 2, 4, 6],
            'annotation_scope': 'Visible input appearance and geometry; labels are not outcomes or formal text-recognition classes'}


def freeze_protocol(args):
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    import torch
    from render_surface_detail_results import bbox, select_detail_box
    torch.set_num_threads(4)
    split = read(ROOT / 'docs/experiments/surface_detail_split_v1.json')
    train = [n for n in split['train'] if n not in EXCLUDED]
    val = split['validation']
    assert len(train) == 33 and len(val) == 9
    if args.protocol.exists():
        raise FileExistsError(f'Frozen protocol already exists: {args.protocol}')
    inputs = {r['object']: r for r in split['objects'] if r['object'] in train + val}
    records = {}
    missing = []
    for name in train + val:
        rec = {'split': 'train' if name in train else 'validation', **labels(name)}
        rec['source_evidence'] = [{'view': v, **inputs[name]['files'][f'source_view_{v}']} for v in [0, 2, 4, 6]]
        for evidence in rec['source_evidence']:
            if sha(ROOT / evidence['path']) != evidence['sha256']:
                raise RuntimeError(f'Input fingerprint changed: {evidence["path"]}')
        if name in val:
            rec['display_name'] = {'Ecoforms_Cup_B4_SAN': 'Cup', 'Embark_Lunch_Cooler_Blue': 'Cooler bag',
                'Spritz_Easter_Basket_Plastic_Teal': 'Teal basket', 'Squirrel': 'Squirrel',
                'Threshold_Hand_Towel_Blue_Medallion_16_x_27': 'Medallion towel',
                'Threshold_Performance_Bath_Sheet_Sandoval_Blue_33_x_63': 'Blue bath sheet',
                'Threshold_Textured_Damask_Bath_Towel_Pink': 'Pink towel',
                'TriStar_Products_PPC_Power_Pressure_Cooker_XL_in_Black': 'Pressure cooker',
                'Ubisoft_RockSmith_Real_Tone_Cable_Xbox_360': 'Cable'}[name]
            oldqa = ROOT / 'output/12_surface_detail_v1/shared_pilot_v1/point' / name / 'external_render_qa/qa.json'
            oldrows = {r['view']: r for r in read(oldqa)['views']} if name in split['pilot_validation'] else {}
            rec['views'] = []
            input_qa = {r['view_id']: r for r in read(args.cache / name / 'manifest.json')['views']}
            for view in VIEWS:
                p = args.cache / name / 'geometry_cache' / f'view_{view:03d}.pt'
                if not p.exists():
                    missing.append(str(p)); continue
                geom = torch.load(p, map_location='cpu', weights_only=False)
                if geom['view_id'] != view or tuple(geom['base_rgb'].shape) != (3, 1024, 1024):
                    raise RuntimeError(f'Unexpected geometry cache: {p}')
                valid = geom['mask'].squeeze().numpy().astype(bool)
                roi = oldrows[view]['detail_box'] if oldrows else list(select_detail_box(geom['base_rgb'], geom['mask'], 192))
                frame = oldrows[view]['foreground_box'] if oldrows else list(bbox(valid))
                raw_support = geom['reference'][9].float().squeeze()[geom['mask'].squeeze()].mean().item()
                source_counts = geom['source_valid'].sum(0).squeeze()[geom['mask'].squeeze()]
                rec['views'].append({'view': view, 'detail_box': roi, 'foreground_box': frame,
                    'metric_eligible': input_qa[view]['accepted'],
                    'reliable_foreground_fraction': input_qa[view]['reliable_foreground_fraction'],
                    'geometry_cache': str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                    'geometry_sha256': sha(p), 'raw_point_support_fraction': raw_support,
                    'no_source_fraction': (source_counts == 0).float().mean().item(),
                    'one_or_fewer_source_fraction': (source_counts <= 1).float().mean().item(),
                    'roi_provenance': 'preserved_old_pilot_input_selected_roi' if oldrows else '195_cached_input_finite_difference_energy',
                    'old_roi_qa': str(oldqa.relative_to(ROOT)) if oldrows else None})
                del geom
        records[name] = rec
    if missing:
        raise FileNotFoundError('All nine validation caches required before freezing; missing: ' + ', '.join(missing))
    data = {'version': 'surface_detail_broad_visual_protocol_v1', 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'split_sha256': sha(ROOT / 'docs/experiments/surface_detail_split_v1.json'),
        'scope': '33 train / 9 validation; full54 has historical development exposure, no pristine test claim',
        'test_objects_read': False, 'new_model_outputs_read_for_selection': False,
        'train_objects': train, 'validation_objects': val, 'old_four_validation': split['pilot_validation'],
        'excluded_training': EXCLUDED, 'views': VIEWS, 'overview_view': 5, 'roi_size': 192,
        'objects': records,
        'numeric_comparison': {'lower_is_better': ['lpips', 'mae', 'point_mae'], 'higher_is_better': ['psnr'],
            'tie_absolute_epsilon': {'lpips': 0.0001, 'mae': 0.00001, 'point_mae': 0.00001, 'psnr': 0.001},
            'definition': 'Against each reference independently: difference within epsilon is numeric tie; otherwise sign determines win/loss. Fixed engineering tolerances, not perceptual thresholds or estimated LPIPS noise.',
            'major_regression_alert': {'lpips': {'absolute': 0.005, 'relative': 0.10}, 'mae': {'absolute': 0.002, 'relative': 0.10}, 'point_mae': {'absolute': 0.002, 'relative': 0.10}},
            'major_regression_definition': 'Alert if candidate minus reference exceeds max(absolute, relative*reference); triggers review, not a validated visibility/significance criterion.'},
        'grouping': 'Multi-label groups report object counts; macro is objects averaged once, never an average of overlapping group means. No outcome-based regrouping.',
        'aggregation': 'All six views displayed. Only input-QA-accepted view metrics averaged within object, then objects equally weighted (Spritz views 4 and 5 excluded from primary metrics, retained diagnostically). All9 and old4 separately; report median and win/tie/loss. A missing or failed object blocks complete9 aggregates and candidate selection.',
        'seed_policy': {'screening': 20260906, 'confirmation': [20260906, 20260907, 20260908], 'pooling': 'Each seed independently; cross-seed mean/stdev after complete matched comparisons. Cameras are not independent samples.'},
        'selection': {'screening_step': 33000, 'extend_baseline': 'M0', 'candidate_count': 2,
            'rank': ['all9_object_macro_lpips', 'all9_object_macro_mae', 'all9_object_macro_point_mae', 'parameters'],
            'exact_final_tie': 'MQ before MB before MQB; deterministic resource allocation only', 'requires_all_four_complete': True},
        'visual_review': {'reference': '195 and matched-step M0 separately', 'fixed_view_order': VIEWS,
            'all_objects_required': True, 'randomize_left_right_seed': 20260906,
            'questions': ['Which looks clearer and more natural?', 'Which better preserves reference color, pattern and object identity?'],
            'answers': ['left', 'tie', 'right'], 'review_status': 'Not performed by this protocol; no preferences fabricated',
            'reject_sharpness_as_fidelity': True, 'uncertainty_unit': 'object and reviewer, not image/frame'},
        'standard_obj': {'directory': 'viewer_models', 'uv_convention': 'standard_obj_v_up',
            'legacy_renderer_is_not_standard_import_validation': True, 'independent_importer': 'Blender; CloudCompare GUI not executed locally'},
        'turntable': {'frames': 24, 'azimuth_degrees': list(range(0, 360, 15)), 'elevation_degrees': 25,
            'radius': 3.0, 'orthographic_scale': 1.6, 'resolution': [512, 512], 'fps': 6,
            'material': 'unlit imported texture', 'normalization': 'none; methods share object coordinates',
            'note': 'A six-camera slideshow is not a turntable; require actual standard OBJ renders on this trajectory.'}}
    dump(args.protocol, data)
    print(json.dumps({'protocol': str(args.protocol), 'sha256': sha(args.protocol), 'train': len(train), 'validation': len(val), 'fixed_rois': 54}))


def metric_values(m, kind, frozen_views):
    rows = m['views']
    if len(rows) != 6 or {r['view'] for r in rows} != set(VIEWS):
        raise RuntimeError('Expected exactly the six registered cameras')
    expected = {r['view']: r['metric_eligible'] for r in frozen_views}
    if any(r.get('metric_eligible', True) != expected[r['view']] for r in rows):
        raise RuntimeError('Metric eligibility differs from frozen input QA')
    rows = [r for r in rows if expected[r['view']]]
    if not rows:
        raise RuntimeError('Object has no eligible evaluation views')
    output = {key: statistics.mean(r[f'{kind}_{suffix}'] for r in rows)
              for key, suffix in [('lpips', 'lpips_crop'), ('mae', 'mae'), ('psnr', 'psnr')]}
    output['point_mae'] = m[f'point_mae_{kind}']
    if not all(math.isfinite(v) for v in output.values()):
        raise RuntimeError('Nonfinite metrics')
    return output


def compare(candidate, reference, protocol):
    result = {}
    for key in METRICS:
        delta = candidate[key] - reference[key]
        oriented = -delta if key == 'psnr' else delta
        eps = protocol['numeric_comparison']['tie_absolute_epsilon'][key]
        result[f'{key}_delta'] = delta
        result[f'{key}_relative_improvement'] = ((reference[key] - candidate[key]) / reference[key] if key != 'psnr' and reference[key] else None)
        result[f'{key}_outcome'] = 'tie' if abs(oriented) <= eps else ('win' if oriented < 0 else 'loss')
        alert = protocol['numeric_comparison']['major_regression_alert'].get(key)
        if alert:
            result[f'{key}_major_regression_alert'] = delta > max(alert['absolute'], alert['relative'] * reference[key])
    return result


def make_grid(destination, names, methods, paths, protocol, *, view, detail, pending=()):
    columns = ['GT', '195'] + methods
    cell, labelw, header, rowh = 260, 158, 94, 270
    im = Image.new('RGB', (labelw + cell * len(columns), header + rowh * len(names)), '#f6f7fa')
    d = ImageDraw.Draw(im)
    ff = lambda size: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)
    d.text((10, 9), f'All nine VALIDATION objects | fixed camera {view} | input-selected crops', font=ff(19), fill='#17202b')
    note = ('Interim; pending: ' + ', '.join(pending)) if pending else 'Legacy-compatible actual OBJ renders; separate Blender evidence verifies standard viewer exports.'
    d.text((10, 35), note, font=ff(13), fill='#454b54')
    for col, method in enumerate(columns):
        d.text((labelw + col * cell + 8, 64), method, font=ff(17), fill='#17202b')
    for row, name in enumerate(names):
        obj = protocol['objects'][name]
        roi = next(r for r in obj['views'] if r['view'] == view)
        box = roi['detail_box' if detail else 'foreground_box']
        y = header + row * rowh
        d.text((8, y + 12), obj['display_name'], font=ff(14), fill='#17202b')
        if not roi['metric_eligible']:
            d.text((8, y + 35), 'INPUT QA: metric excluded', font=ff(11), fill='#a82030')
        for col, method in enumerate(columns):
            folder = paths.get(('M0' if method in ['GT', '195'] else method, name))
            kind = {'GT': 'GT', '195': 'baseline'}.get(method, 'restored')
            path = folder / 'external_render_qa' / f'view_{view:03d}_{kind}_1024.png' if folder else None
            if path is None or not path.exists():
                d.text((labelw + col * cell + 8, y + 40), 'MISSING / NOT EVALUATED', font=ff(13), fill='#a82030'); continue
            with Image.open(path) as raw:
                crop = raw.convert('RGB').crop(box)
            scale = min((cell - 10) / crop.width, (rowh - 10) / crop.height)
            crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
            im.paste(crop, (labelw + col * cell + (cell - crop.width) // 2, y + (rowh - crop.height) // 2))
    im.save(destination)


def summarize_step(args, protocol, step):
    names, old4 = protocol['validation_objects'], protocol['old_four_validation']
    out = args.root / 'summary' / f'step_{step:06d}'
    out.mkdir(parents=True, exist_ok=True)
    missing, rows, view_rows, paths, fingerprints = [], [], [], {}, {}
    baseline_by_name, values_by_pair = {}, {}
    method_roots = {m: args.root / m / f'step_{step:06d}' for m in args.methods}
    if args.unsharp_root:
        method_roots['unsharp'] = args.unsharp_root
    for method, folder in method_roots.items():
        if method != 'unsharp':
            stage_path = folder / 'resolved_run.json'
            if not stage_path.exists():
                missing.extend({'method': method, 'object': name, 'reason': 'missing frozen-stage provenance', 'files': [str(stage_path)]} for name in names)
                continue
            stage = read(stage_path)
            if stage.get('checkpoint_step') != step or stage.get('gradient_updates') != 0 or stage.get('optimizer_created') is not False:
                raise RuntimeError(f'Not a frozen matched-step evaluation: {stage_path}')
            if set(stage.get('training_objects', [])) != set(protocol['train_objects']) or not (set(names) <= set(stage.get('evaluation_objects', [])) <= set(names) | set(protocol['train_objects'])):
                raise RuntimeError(f'Wrong train/validation cohort: {stage_path}')
            checkpoint = Path(stage['checkpoint'])
            if not checkpoint.exists() or sha(checkpoint) != stage['checkpoint_sha256']:
                raise RuntimeError(f'Evaluation checkpoint fingerprint mismatch: {stage_path}')
        for name in names:
            run = folder / name
            required = [run / 'evaluation/metrics.json', run / 'external_render_qa/qa.json']
            absent = [str(p) for p in required if not p.exists()]
            if absent:
                missing.append({'method': method, 'object': name, 'reason': 'missing outputs', 'files': absent}); continue
            m, qa = map(read, required)
            if method != 'unsharp':
                config = read(run / 'resolved_run.json')
                if config.get('evaluated_checkpoint_step') != step or not config.get('accepted_eval_views_only'):
                    raise RuntimeError(f'Per-object budget/eligibility config differs: {run}')
            if not qa.get('passed') or not m.get('static_atlas_saved_before_labels_loaded'):
                raise RuntimeError(f'Failed render/input-first QA: {run}')
            if name in m.get('training_objects', []):
                raise RuntimeError(f'Validation object leaked into training: {run}')
            if method != 'unsharp' and set(m.get('training_objects', [])) != set(protocol['train_objects']):
                raise RuntimeError(f'Training cohort differs: {run}')
            if len(qa['views']) != 6 or {r['view'] for r in qa['views']} != set(VIEWS):
                raise RuntimeError(f'Incomplete six-view rendering: {run}')
            frozen = {r['view']: r for r in protocol['objects'][name]['views']}
            for rec in qa['views']:
                expected = frozen[rec['view']]
                if any(rec[key] != expected[key] for key in ['detail_box', 'foreground_box']):
                    raise RuntimeError(f'Input-frozen ROI mismatch: {run}, view {rec["view"]}')
            baseline, value = metric_values(m, 'baseline', protocol['objects'][name]['views']), metric_values(m, 'restored', protocol['objects'][name]['views'])
            if name in baseline_by_name:
                if qa['baseline_texture_sha256'] != fingerprints[name]:
                    raise RuntimeError(f'Baseline texture changed between methods: {name}')
                if any(abs(baseline[k] - baseline_by_name[name][k]) > 1e-7 for k in METRICS):
                    raise RuntimeError(f'Baseline metric/mask mismatch: {name}')
            else:
                baseline_by_name[name] = baseline; fingerprints[name] = qa['baseline_texture_sha256']
            paths[method, name] = run; values_by_pair[method, name] = value
            rows.append({'step': step, 'method': method, 'object': name, 'eligible_views': sum(r['metric_eligible'] for r in protocol['objects'][name]['views']), **value,
                         **{f'baseline_{k}': v for k, v in baseline.items()},
                         **{f'vs_195_{k}': v for k, v in compare(value, baseline, protocol).items()},
                         'metrics_sha256': sha(required[0]), 'roi_qa_sha256': sha(required[1]),
                         'texture_tags': '|'.join(protocol['objects'][name]['texture_tags']),
                         'geometry_tags': '|'.join(protocol['objects'][name]['geometry_tags'])})
            for vr in m['views']:
                view_rows.append({'step': step, 'method': method, 'object': name, **vr})
    for row in rows:
        ref = values_by_pair.get(('M0', row['object']))
        if ref:
            row.update({f'vs_M0_{k}': v for k, v in compare(row, ref, protocol).items()})
    scopes = {'all9': names, 'old4': old4}
    for axis in ['texture_tags', 'geometry_tags']:
        tags = sorted({tag for n in names for tag in protocol['objects'][n][axis]})
        scopes.update({axis + ':' + tag: [n for n in names if tag in protocol['objects'][n][axis]] for tag in tags})
    aggregates = []
    for method in method_roots:
        for scope, expected in scopes.items():
            subset = [r for r in rows if r['method'] == method and r['object'] in expected]
            agg = {'step': step, 'method': method, 'scope': scope, 'expected_objects': len(expected),
                   'completed_objects': len(subset), 'complete': len(subset) == len(expected)}
            if not agg['complete']:
                aggregates.append(agg); continue
            for key in METRICS:
                agg[key] = statistics.mean(r[key] for r in subset)
                agg[f'{key}_median'] = statistics.median(r[key] for r in subset)
                agg[f'baseline_{key}'] = statistics.mean(r[f'baseline_{key}'] for r in subset)
                for ref in ['195', 'M0']:
                    field = f'vs_{ref}_{key}_outcome'
                    if all(field in r for r in subset):
                        counts = Counter(r[field] for r in subset)
                        for outcome in ['win', 'tie', 'loss']:
                            agg[f'vs_{ref}_{key}_{outcome}'] = counts[outcome]
                        agg[f'vs_{ref}_{key}_delta'] = statistics.mean(r[f'vs_{ref}_{key}_delta'] for r in subset)
            aggregates.append(agg)
    selection = {'performed': False, 'reason': 'Only complete four-method 33000 screening selects candidates'}
    all9 = {r['method']: r for r in aggregates if r['scope'] == 'all9' and r['complete']}
    if step == 33000 and all(m in all9 for m in METHODS):
        params = {}
        for method in METHODS:
            for configpath in [args.root / method / 'training/resolved_run.json', args.root / method / 'resolved_run.json']:
                if configpath.exists():
                    params[method] = read(configpath).get('parameters', math.inf); break
        ranked = sorted(METHODS[1:], key=lambda m: (all9[m]['lpips'], all9[m]['mae'], all9[m]['point_mae'], params.get(m, math.inf), METHODS.index(m)))
        selection = {'performed': True, 'reference': 'validation screening, not final-test success', 'ranked_candidates': ranked, 'extend_to_66000': ['M0'] + ranked[:2]}
    qa = {'passed': not missing, 'complete_all_requested_outputs': not missing, 'missing': missing,
          'protocol_sha256': sha(args.protocol), 'baseline_texture_sha256': fingerprints,
          'requested_methods': args.methods, 'pending_methods': getattr(args, 'pending_methods', []),
          'interim_report': bool(missing or getattr(args, 'pending_methods', [])),
          'numeric_win_tie_loss_is_not_visual_preference': True, 'test_objects_read': False,
          'standard_obj_qa_required_separately': True}
    qa['training_diagnostic'] = summarize_training(args, protocol, step, out)
    csvfile(out / 'view_eligibility.csv', [{'object': n, 'view': r['view'], 'metric_eligible': r['metric_eligible'], 'reliable_foreground_fraction': r['reliable_foreground_fraction']} for n in names for r in protocol['objects'][n]['views']])
    dump(out / 'comparison_qa.json', qa); dump(out / 'aggregates.json', aggregates); dump(out / 'candidate_selection.json', selection)
    csvfile(out / 'object_metrics.csv', rows); csvfile(out / 'view_metrics.csv', view_rows); csvfile(out / 'aggregate_metrics.csv', aggregates)
    viewer_artifacts(args, protocol, step, out)
    visual_methods = list(method_roots)
    if not args.no_images:
        for view in VIEWS:
            for detail, label in [(False, 'overview'), (True, 'details')]:
                make_grid(out / f'view_{view:03d}_{label}.png', names, visual_methods, paths, protocol, view=view, detail=detail, pending=getattr(args, 'pending_methods', []))
        for label in ['overview', 'details']:
            shutil.copy2(out / f'view_005_{label}.png', out / f'{label}.png')
    lines = [f'# 跨物体网络比较：{step:,} updates' + ('（阶段结果）' if qa['interim_report'] else ''), '',
             ('尚待完成：' + '、'.join(getattr(args, 'pending_methods', [])) + '。此页只展示已完成方法，不作四组结论。') if getattr(args, 'pending_methods', []) else '', '',
             '9 个固定 validation 对象，六相机全部展示，仅输入 QA 合格相机先在对象内平均、再按对象等权。Spritz 的 view 4/5 保留展示但不参与主指标。该集合已有历史开发暴露，不是全新最终测试集。', '',
             '普通锐化如列出，沿用此前四 validation 选定参数，具有开发集选择偏差。\n\n全部对象均保留；缺失会阻止完整宏平均与晋级。数值胜平负不等于视觉偏好；未进行人评。', '',
             '[固定视角总览](overview.png) · [固定细节](details.png) · [逐物体指标](object_metrics.csv) · [分组与宏平均](aggregate_metrics.csv) · [QA](comparison_qa.json)', '',
             '| 方法 | 完整对象数 | LPIPS | MAE | 相对 M0：胜/平/负（LPIPS） |', '|---|---:|---:|---:|---:|']
    for method in method_roots:
        r = next(r for r in aggregates if r['method'] == method and r['scope'] == 'all9')
        if r['complete']:
            outcome = '/'.join(str(r.get(f'vs_M0_lpips_{k}', '—')) for k in ['win', 'tie', 'loss'])
            lines.append(f'| {method} | 9/9 | {r["lpips"]:.6f} | {r["mae"]:.6f} | {outcome} |')
        else:
            lines.append(f'| {method} | {r["completed_objects"]}/9 | 未汇总 | 未汇总 | 未汇总 |')
    lines += ['', '图片来自 legacy 兼容渲染链，标准 OBJ 的可用性以独立 Blender 导入证据为准。CloudCompare 应打开 viewer_models；切勿把 legacy models 的 UV 文件混入查看包。', '',
              '织纹/图案/平滑/非规则纹理分组允许重叠，表内列出样本数；分组均值不得再次平均当作对象宏平均。六帧不是六个独立统计样本。', '',
              f'完整性：{"通过" if not missing else "未完成，参见 QA 中缺失清单"}。晋级记录：[candidate_selection.json](candidate_selection.json)。', '']
    viewer_record = out / 'standard_obj_visual_qa.json'
    if viewer_record.exists():
        report = read(viewer_record)
        lines += ['', '[Blender标准OBJ总览](standard_obj_overview.png) · [独立导入与转台清单](standard_obj_visual_qa.json)', '']
        if report.get('turntables'):
            lookup = {(r['method'], r['object']): r['gif'] for r in report['turntables']}
            lines += ['| 物体 | ' + ' | '.join(args.methods) + ' |', '|---|' + '---|' * len(args.methods)]
            for name in names:
                entries = ['[24帧转台](' + lookup[(method, name)] + ')' if (method, name) in lookup else '待完成' for method in args.methods]
                lines.append('| ' + protocol['objects'][name]['display_name'] + ' | ' + ' | '.join(entries) + ' |')
            lines.append('')
    if qa['training_diagnostic']['requested']:
        lines += ['', '训练对象另列：[逐训练对象指标](training_object_metrics.csv) · [训练对象宏平均](training_aggregate_metrics.csv) · [训练诊断完整性](training_diagnostic_qa.json)。不进入validation排名。', '']
    (out / 'README.md').write_text('\n'.join(lines))
    print(json.dumps({'step': step, 'summary': str(out), 'complete': not missing, 'missing_count': len(missing), 'selection': selection}))
    if missing and not args.allow_incomplete:
        raise RuntimeError('Incomplete cohort; explicit --allow-incomplete is required for an interim report')


def summarize_training(args, protocol, step, destination):
    """Read only train metric JSONs if a stage explicitly requested them.

    This companion table never changes validation denominators or selection.
    Geometry QA uses the frozen input manifest, not prediction performance.
    """
    rows, missing, expected = [], [], {}
    for method in args.methods:
        folder = args.root / method / f'step_{step:06d}'
        stagepath = folder / 'resolved_run.json'
        if not stagepath.exists():
            continue
        stage = read(stagepath)
        requested = [name for name in protocol['train_objects'] if name in stage.get('evaluation_objects', [])]
        if not requested:
            continue
        expected[method] = requested
        for name in requested:
            path = folder / name / 'evaluation/metrics.json'
            if not path.exists():
                missing.append({'method': method, 'object': name, 'path': str(path)}); continue
            metric = read(path)
            if metric.get('diagnostic') != 'training_object_diagnostic' or name not in metric.get('training_objects', []):
                raise RuntimeError(f'Expected separately marked training diagnostic: {path}')
            if not metric.get('static_atlas_saved_before_labels_loaded'):
                raise RuntimeError(f'Missing prediction-before-label guard: {path}')
            config = read(folder / name / 'resolved_run.json')
            if config.get('evaluated_checkpoint_step') != step or not config.get('accepted_eval_views_only'):
                raise RuntimeError(f'Training diagnostic checkpoint/config mismatch: {path}')
            manifest = read(args.cache / name / 'manifest.json')
            frozen = [{'view': r['view_id'], 'metric_eligible': r['accepted']} for r in manifest['views'] if r['view_id'] in VIEWS]
            baseline, restored = metric_values(metric, 'baseline', frozen), metric_values(metric, 'restored', frozen)
            rows.append({'step': step, 'method': method, 'object': name, 'scope': 'training_object_diagnostic_only',
                         'eligible_views': sum(r['metric_eligible'] for r in frozen), **restored,
                         **{f'baseline_{k}': v for k, v in baseline.items()},
                         **{f'vs_195_{k}': v for k, v in compare(restored, baseline, protocol).items()},
                         'metrics_sha256': sha(path)})
    m0 = {r['object']: r for r in rows if r['method'] == 'M0'}
    for row in rows:
        if row['object'] in m0:
            row.update({f'vs_M0_{k}': v for k, v in compare(row, m0[row['object']], protocol).items()})
    aggregate = []
    for method, names in expected.items():
        use = [r for r in rows if r['method'] == method]
        result = {'step': step, 'method': method, 'scope': 'training_object_diagnostic_only',
                  'expected_objects': len(names), 'completed_objects': len(use), 'complete': len(use) == len(names)}
        if result['complete']:
            for key in METRICS:
                result[key] = statistics.mean(r[key] for r in use)
                result[f'baseline_{key}'] = statistics.mean(r[f'baseline_{key}'] for r in use)
                result[f'vs_195_{key}_delta'] = statistics.mean(r[f'vs_195_{key}_delta'] for r in use)
                if all(f'vs_M0_{key}_delta' in r for r in use):
                    result[f'vs_M0_{key}_delta'] = statistics.mean(r[f'vs_M0_{key}_delta'] for r in use)
        aggregate.append(result)
    csvfile(destination / 'training_object_metrics.csv', rows)
    csvfile(destination / 'training_aggregate_metrics.csv', aggregate)
    report = {'requested': bool(expected), 'requested_objects': expected, 'complete': not missing,
              'missing': missing, 'separate_from_validation': True, 'affects_candidate_selection': False}
    dump(destination / 'training_diagnostic_qa.json', report)
    return report


def input_preview(args, protocol):
    out = args.root / 'protocol/input_195'
    out.mkdir(parents=True, exist_ok=True)
    names = protocol['validation_objects']
    font = lambda size: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)
    for detail, label in [(False, 'overview'), (True, 'details')]:
        cell, labelw, header, rowh = 244, 150, 86, 250
        image = Image.new('RGB', (labelw + 6 * cell, header + 9 * rowh), '#f7f8fa')
        draw = ImageDraw.Draw(image)
        draw.text((10, 8), 'Frozen input 195 baseline | all nine validation objects | no new model output', font=font(19), fill='#17202b')
        draw.text((10, 36), 'All six cameras displayed. Red labels: input geometry QA excludes this view from primary metrics.', font=font(13), fill='#454b54')
        for column, view in enumerate(VIEWS):
            draw.text((labelw + column * cell + 8, 62), f'Camera {view}', font=font(16), fill='#17202b')
        for row, name in enumerate(names):
            obj = protocol['objects'][name]
            y = header + row * rowh
            draw.text((8, y + 12), obj['display_name'], font=font(14), fill='#17202b')
            for column, view in enumerate(VIEWS):
                frozen = next(r for r in obj['views'] if r['view'] == view)
                path = args.cache / name / 'previews' / f'base_{view:03d}.png'
                with Image.open(path) as raw:
                    crop = raw.convert('RGB').crop(frozen['detail_box' if detail else 'foreground_box'])
                scale = min((cell - 10) / crop.width, (rowh - 30) / crop.height)
                crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
                image.paste(crop, (labelw + column * cell + (cell - crop.width) // 2, y + (rowh - crop.height) // 2))
                if not frozen['metric_eligible']:
                    draw.text((labelw + column * cell + 6, y + rowh - 20), f'QA excluded: {frozen["reliable_foreground_fraction"]:.1%} reliable', font=font(12), fill='#a82030')
        image.save(out / f'{label}.png')
    dump(out / 'provenance.json', {'protocol_sha256': sha(args.protocol), 'source': 'cached input 195 preview only',
         'validation_objects': names, 'views': VIEWS, 'new_model_outputs_read': False, 'GT_read': False, 'test_objects_read': False})
    print(json.dumps({'input_preview': str(out), 'objects': 9, 'views': 54}))


def viewer_artifacts(args, protocol, step, destination):
    if not args.blender_qa:
        return
    entries = {}
    for path in args.blender_qa:
        qa = read(path)
        if not qa.get('passed'):
            raise RuntimeError(f'Blender QA has not passed: {path}')
        if qa.get('protocol_sha256') != sha(args.protocol):
            raise RuntimeError(f'Blender QA used a different protocol: {path}')
        for rec in qa['records']:
            if rec['step'] == step and rec['method'] in args.methods:
                if not rec.get('passed') or sha(rec['standard_obj']) != rec['standard_obj_sha256']:
                    raise RuntimeError(f'Changed/failed standard OBJ: {rec["standard_obj"]}')
                if sha(Path(rec['standard_obj']).with_suffix('.png')) != rec['standard_texture_sha256']:
                    raise RuntimeError(f'Changed texture since Blender import: {rec["standard_obj"]}')
                entries[rec['method'], rec['object']] = rec
    names = protocol['validation_objects']
    ff = lambda size: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)
    cell, labelw, rowh, header = 260, 150, 270, 86
    im = Image.new('RGB', (labelw + cell * len(args.methods), header + rowh * len(names)), '#f7f8fa')
    d = ImageDraw.Draw(im)
    d.text((10, 10), 'Blender native standard OBJ import | all validation objects | unchanged UVs', font=ff(18), fill='#17202b')
    d.text((10, 37), 'CPU, unlit texture, fixed orbit camera. Turntables use 24 actual rendered positions.', font=ff(13), fill='#454b54')
    for col, method in enumerate(args.methods):
        d.text((labelw + col * cell + 8, 62), method, font=ff(17), fill='#17202b')
    turntable_rows = []
    for row, name in enumerate(names):
        y = header + row * rowh
        d.text((8, y + 12), protocol['objects'][name]['display_name'], font=ff(14), fill='#17202b')
        for col, method in enumerate(args.methods):
            rec = entries.get((method, name))
            if not rec:
                d.text((labelw + col * cell + 8, y + 40), 'MISSING STANDARD IMPORT', font=ff(12), fill='#a82030'); continue
            with Image.open(rec['import_and_render']['render']) as raw:
                rgba = raw.convert('RGBA'); crop = Image.new('RGBA', rgba.size, 'white'); crop.alpha_composite(rgba); crop = crop.convert('RGB')
            crop.thumbnail((cell - 10, rowh - 10), Image.Resampling.LANCZOS)
            im.paste(crop, (labelw + col * cell + (cell - crop.width) // 2, y + (rowh - crop.height) // 2))
            if rec.get('true_24_frame_turntable_complete'):
                rows = rec['turntable_frames']
                if len(rows) != 24 or [r['azimuth_degrees'] for r in rows] != protocol['turntable']['azimuth_degrees']:
                    raise RuntimeError('Turntable trajectory differs from protocol')
                frames = []
                for frame in rows:
                    with Image.open(frame['path']) as raw:
                        rgba = raw.convert('RGBA'); frameim = Image.new('RGBA', rgba.size, 'white'); frameim.alpha_composite(rgba)
                        frames.append(frameim.convert('RGB'))
                dst = destination / 'turntables' / method / f'{name}.gif'
                dst.parent.mkdir(parents=True, exist_ok=True)
                frames[0].save(dst, save_all=True, append_images=frames[1:], duration=round(1000 / protocol['turntable']['fps']), loop=0, optimize=False)
                turntable_rows.append({'method': method, 'object': name, 'gif': str(dst.relative_to(destination)), 'frames': 24})
    im.save(destination / 'standard_obj_overview.png')
    dump(destination / 'standard_obj_visual_qa.json', {'expected_models': len(names) * len(args.methods),
         'completed_models': len(entries), 'all_standard_imports_present': len(entries) == len(names) * len(args.methods),
         'complete_turntables': len(turntable_rows), 'turntables': turntable_rows})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT / 'output/12_surface_detail_v1/broad_architecture_v1')
    p.add_argument('--protocol', type=Path, default=PROTOCOL)
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--freeze-protocol', action='store_true')
    p.add_argument('--input-preview', action='store_true')
    p.add_argument('--blender-qa', nargs='+', type=Path)
    p.add_argument('--steps', nargs='+', type=int, default=[16500, 33000])
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    p.add_argument('--unsharp-root', type=Path)
    p.add_argument('--pending-methods', nargs='*', choices=METHODS, default=[])
    p.add_argument('--allow-incomplete', action='store_true')
    p.add_argument('--no-images', action='store_true')
    args = p.parse_args()
    if set(args.methods) & set(args.pending_methods):
        p.error('A method cannot be both requested and pending')
    if args.freeze_protocol:
        freeze_protocol(args); return
    protocol = read(args.protocol)
    if protocol['views'] != VIEWS or len(protocol['validation_objects']) != 9:
        raise RuntimeError('Unsupported visual protocol')
    if args.input_preview:
        input_preview(args, protocol); return
    for step in args.steps:
        summarize_step(args, protocol, step)


if __name__ == '__main__':
    main()
