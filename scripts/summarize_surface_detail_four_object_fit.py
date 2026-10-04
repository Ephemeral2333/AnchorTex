#!/usr/bin/env python3
"""Compare a shared four-object fitting trajectory with the frozen P0 J fits.

Reads already computed evaluations and actual OBJ renders. No training, inference,
camera/ROI search, metric recomputation, or test-object access happens here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OBJECTS = [('Crosley_Alarm_Clock_Vintage_Metal', 'Clock', 9),
           ('Tag_Dishtowel_Basket_Weave_Red_18_x_26', 'Woven towel', 0),
           ('Threshold_Porcelain_Teapot_White', 'Teapot', 0),
           ('Sushi_Mat', 'Sushi mat', 0)]
STEPS = (2000, 4000, 8000)
VIEWS = (0, 4, 9, 14, 2, 5)
TRAIN_VIEWS = (0, 4, 9, 14)
MATCHED_SETTINGS = ('fusion', 'condition', 'overlap_weight', 'point_weight',
                    'chart_weight', 'render_weight', 'crop', 'render_size', 'sources',
                    'patch_selection', 'patches_per_view', 'widths', 'residual_max',
                    'lr', 'point_distance', 'depth_tolerance', 'amp', 'seed',
                    'train_views', 'eval_views', 'block_updates')
METHODS = ('195', 'P0_J', 'shared_2000', 'shared_4000', 'shared_8000')
LABELS = {'195': '195 baseline', 'P0_J': 'Per-object J: 2k',
          'shared_2000': 'Shared: 2k', 'shared_4000': 'Shared: 4k',
          'shared_8000': 'Shared: 8k'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average(rows, key):
    return float(np.mean([row[key] for row in rows]))


def font(size):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)


def run_path(parent, name):
    direct = parent / name
    for path in (direct, direct / name):
        if (path / 'evaluation/metrics.json').exists():
            return path
    raise FileNotFoundError(direct / 'evaluation/metrics.json')


def make_grid(paths, canonical, destination, *, detail, fixed_view=None):
    columns = ('GT',) + METHODS
    cell, label_width, header, row_height = 320, 130, 116, 340
    canvas = Image.new('RGB', (label_width + cell * len(columns), header + row_height * 4), '#f7f8fa')
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), 'Four TRAINING objects | one shared model | fitting diagnostic only', font=font(23), fill='#191d26')
    camera = f'Same trained object, held-out camera {fixed_view}' if fixed_view in (2, 5) else 'Fixed training cameras'
    draw.text((12, 43), camera + ' | Frozen input-selected crops | Actual exported OBJ renders', font=font(17), fill='#424852')
    for col, method in enumerate(columns):
        x = label_width + col * cell + 8
        draw.text((x, 76), LABELS.get(method, method), font=font(18), fill='#191d26')
        budget = {'P0_J': '2,000 updates / object', 'shared_2000': '500 updates / object',
                  'shared_4000': '1,000 updates / object', 'shared_8000': '2,000 updates / object'}.get(method)
        if budget:
            draw.text((x, 98), budget, font=font(13), fill='#555b65')
    for row, (name, label, default_view) in enumerate(OBJECTS):
        vi = default_view if fixed_view is None else fixed_view
        qa = next(r for r in canonical[name]['views'] if r['view'] == vi)
        box = qa['detail_box' if detail else 'foreground_box']
        y = header + row * row_height
        draw.text((8, y + 16), label, font=font(15), fill='#191d26')
        draw.text((8, y + 40), f'view {vi}', font=font(14), fill='#555b65')
        for col, method in enumerate(columns):
            run = paths[name]['P0_J' if method in ('GT', '195') else method]
            kind = {'GT': 'GT', '195': 'baseline'}.get(method, 'restored')
            with Image.open(run / 'external_render_qa' / f'view_{vi:03d}_{kind}_1024.png') as raw:
                src = raw.convert('RGB').crop(box)
            scale = min((cell - 12) / src.width, (row_height - 14) / src.height)
            if not detail:
                scale = min(scale, 1.)
            src = src.resize((max(1, round(src.width * scale)), max(1, round(src.height * scale))), Image.Resampling.LANCZOS)
            canvas.paste(src, (label_width + col * cell + (cell - src.width) // 2, y + (row_height - src.height) // 2))
    canvas.save(destination)



def make_viewer_grid(root):
    qa_path = root / 'viewer_qa/blender_qa.json'
    if not qa_path.exists():
        return
    qa = read(qa_path)
    if not qa.get('passed') or qa.get('models_completed') != 12:
        raise RuntimeError('Existing Blender QA is incomplete or failed')
    cell, label_width, header, row_height = 350, 140, 96, 380
    canvas = Image.new('RGB', (label_width + 3 * cell, header + 4 * row_height), '#f7f8fa')
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), 'Standard OBJ import in Blender | CPU | unchanged imported UVs', font=font(21), fill='#191d26')
    draw.text((12, 42), 'One shared model across four TRAINING objects | Fixed per-object camera | Unlit imported texture', font=font(15), fill='#424852')
    for col, step in enumerate(STEPS):
        draw.text((label_width + col * cell + 10, 70), f'Shared {step:,} global updates', font=font(17), fill='#191d26')
    for row, (name, label, _) in enumerate(OBJECTS):
        y = header + row * row_height
        draw.text((8, y + 15), label, font=font(16), fill='#191d26')
        for col, step in enumerate(STEPS):
            record = next(r for r in qa['records'] if r['object'] == name and r['step'] == step)
            with Image.open(record['import_and_render']['render']) as source:
                source = source.convert('RGBA')
                img = Image.new('RGBA', source.size, 'white')
                img.alpha_composite(source)
                img = img.convert('RGB')
            img.thumbnail((cell - 12, row_height - 14), Image.Resampling.LANCZOS)
            canvas.paste(img, (label_width + col * cell + (cell - img.width) // 2, y + (row_height - img.height) // 2))
    canvas.save(root / 'viewer_qa/contact_sheet.png')


def loss_plot(log, out, window):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields = [('loss', 'Total training loss'), ('chart_l1', 'Chart L1'),
              ('render_l1', 'Training render L1'), ('lpips', 'Training render LPIPS term')]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    csv_rows = []
    for name, label, _ in OBJECTS:
        rows = [r for r in log if r['object'] == name]
        windows = [rows[i:i + window] for i in range(0, len(rows), window)]
        windows = [w for w in windows if len(w) == window]
        for i, entries in enumerate(windows):
            csv_rows.append({'object': name, 'object_update_start': i * window + 1,
                             'object_update_end': (i + 1) * window, 'global_step_start': entries[0]['step'],
                             'global_step_end': entries[-1]['step'], 'global_step_mean': average(entries, 'step'),
                             **{key: average(entries, key) for key, _ in fields}})
        x = [average(w, 'step') for w in windows]
        for axis, (key, title) in zip(axes.flat, fields):
            axis.plot(x, [average(w, key) for w in windows], label=label, linewidth=1.6)
            axis.set_title(title)
            axis.set_xlabel('Global optimizer update')
            axis.grid(alpha=.2)
    for axis in axes.flat:
        for step in STEPS:
            axis.axvline(step, color='gray', linewidth=.7, linestyle=':', alpha=.5)
    axes.flat[0].legend(fontsize=9)
    fig.suptitle(f'Shared training: non-overlapping means of {window} updates of each object\nStochastic training crops; these are not fixed evaluation curves', fontsize=12)
    fig.savefig(out / 'training_loss.png', dpi=160)
    plt.close(fig)
    write_csv(out / 'training_loss_windows.csv', csv_rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT / 'output/12_surface_detail_v1/shared_four_object_fit_v1')
    p.add_argument('--joint-root', type=Path, default=ROOT / 'output/12_surface_detail_v1/p0_joint_v1/J')
    p.add_argument('--loss-window', type=int, default=50)
    args = p.parse_args()
    if args.loss_window < 1 or args.loss_window > 500:
        p.error('--loss-window must be between 1 and 500 object updates')
    args.root = args.root.resolve()
    args.joint_root = args.joint_root.resolve()
    out = args.root / 'summary'
    out.mkdir(parents=True, exist_ok=True)
    log_path = args.root / 'training/train_log.jsonl'
    log = [json.loads(line) for line in log_path.read_text().splitlines() if line]
    if [r['step'] for r in log] != list(range(1, 8001)):
        raise RuntimeError('Expected one continuous, complete 1..8000 training log')
    if set(r['object'] for r in log) != {n for n, _, _ in OBJECTS}:
        raise RuntimeError('Unexpected training-object list')
    if any(not np.isfinite(r[k]) for r in log for k in ('loss', 'chart_l1', 'render_l1', 'lpips')):
        raise RuntimeError('Nonfinite training log')
    budget = {s: dict(Counter(r['object'] for r in log if r['step'] <= s)) for s in STEPS}
    if any(set(c.values()) != {s // 4} for s, c in budget.items()):
        raise RuntimeError(f'Unexpected per-object exposure at frozen milestones: {budget}')
    training_config = read(args.root / 'training/resolved_run.json')
    if training_config['steps'] != 8000 or training_config['snapshot_steps'] != list(STEPS):
        raise RuntimeError('The training configuration does not match the registered 8000-step trajectory')
    checkpoint_records = []
    for step in STEPS:
        ck = args.root / 'training' / f'checkpoint_step_{step:06d}.pt'
        digest = sha(ck)
        frozen = read(args.root / f'step_{step:06d}' / 'resolved_run.json')
        frozen_result = read(args.root / f'step_{step:06d}' / 'summary.json')
        if (frozen['checkpoint_step'] != step or frozen['checkpoint_sha256'] != digest
                or frozen_result['checkpoint_step'] != step or frozen_result['checkpoint_sha256'] != digest
                or frozen['optimizer_created'] or frozen['gradient_updates'] != 0
                or frozen_result['gradient_updates'] != 0):
            raise RuntimeError(f'Stage was not evaluated from the intended frozen checkpoint: {step}')
        effective = frozen['effective_config']
        if effective['steps'] != 8000 or effective['snapshot_steps'] != list(STEPS):
            raise RuntimeError(f'Stage evaluation does not use the registered trajectory: {step}')
        changed = [key for key in MATCHED_SETTINGS if effective[key] != training_config[key]]
        if changed:
            raise RuntimeError(f'Stage configuration differs from training: {step}: {changed}')
        if set(frozen['training_objects']) != {n for n, _, _ in OBJECTS}:
            raise RuntimeError(f'Incorrect checkpoint training cohort: {step}')
        checkpoint_records.append({'step': step, 'path': str(ck), 'sha256': digest,
                                   'object_updates': budget[step], 'frozen_evaluation_verified': True})
    paths, canonical, object_rows, view_rows, checks = {}, {}, [], [], []
    metrics_by_object = {}
    for name, label, _ in OBJECTS:
        paths[name] = {'P0_J': run_path(args.joint_root, name),
                       **{f'shared_{s}': run_path(args.root / f'step_{s:06d}', name) for s in STEPS}}
        canonical[name] = read(paths[name]['P0_J'] / 'external_render_qa/qa.json')
        base_metrics = read(paths[name]['P0_J'] / 'evaluation/metrics.json')
        reference_config = read(paths[name]['P0_J'] / 'resolved_run.json')
        baseline = {r['view']: r for r in base_metrics['views']}
        canonical_rows = {r['view']: r for r in canonical[name]['views']}
        if set(baseline) != set(VIEWS) or set(canonical_rows) != set(VIEWS):
            raise RuntimeError(f'P0 J camera protocol changed: {name}')
        metrics_by_object[name] = {}
        for method in METHODS:
            run = paths[name]['P0_J' if method == '195' else method]
            values = read(run / 'evaluation/metrics.json')
            qa = read(run / 'external_render_qa/qa.json')
            config = read(run / 'resolved_run.json')
            if not qa['passed'] or qa['baseline_texture_sha256'] != canonical[name]['baseline_texture_sha256']:
                raise RuntimeError(f'Failed external render/common baseline QA: {run}')
            if set(config['train_views']) != set(TRAIN_VIEWS) or set(r['view'] for r in values['views']) != set(VIEWS):
                raise RuntimeError(f'Camera configuration changed: {run}')
            if not values['static_atlas_saved_before_labels_loaded']:
                raise RuntimeError(f'Prediction-before-evaluation guard missing: {run}')
            if method.startswith('shared_') and set(values['training_objects']) != {n for n, _, _ in OBJECTS}:
                raise RuntimeError(f'Wrong shared training objects: {run}')
            changed = [key for key in MATCHED_SETTINGS
                       if config[key] != reference_config[key] or config[key] != training_config[key]]
            if changed:
                raise RuntimeError(f'Configuration differs from the frozen J reference: {run}: {changed}')
            if method.startswith('shared_') and config['evaluated_checkpoint_step'] != int(method.split('_')[1]):
                raise RuntimeError(f'Object output belongs to the wrong checkpoint stage: {run}')
            renderer_rows = {r['view']: r for r in qa['views']}
            if set(renderer_rows) != set(VIEWS):
                raise RuntimeError(f'Incomplete actual OBJ renders: {run}')
            max_error, max_baseline_delta = 0., 0.
            kind = 'baseline' if method == '195' else 'restored'
            for row in values['views']:
                vi = row['view']
                native, frozen = renderer_rows[vi], canonical_rows[vi]
                if native['detail_box'] != frozen['detail_box'] or native['foreground_box'] != frozen['foreground_box']:
                    raise RuntimeError(f'Frozen ROI changed: {run}/view{vi}')
                delta = max(abs(row[f'baseline_{k}'] - baseline[vi][f'baseline_{k}']) for k in ('mae', 'lpips_crop'))
                max_baseline_delta = max(max_baseline_delta, delta)
                if delta > 1e-5:
                    raise RuntimeError(f'Baseline metric mismatch {delta}: {run}/view{vi}')
                max_error = max(max_error, *(float(v) for k, v in native.items() if k.endswith('external_vs_cached_max_error')))
                for image_kind in ('GT', 'baseline', 'restored'):
                    if not (run / 'external_render_qa' / f'view_{vi:03d}_{image_kind}_1024.png').exists():
                        raise FileNotFoundError(f'Missing {image_kind} render: {run}/view{vi}')
                view_rows.append({'object': name, 'method': method, 'view': vi,
                                  'camera_role': 'training' if vi in TRAIN_VIEWS else 'heldout_same_training_object',
                                  'mae': row[f'{kind}_mae'], 'lpips': row[f'{kind}_lpips_crop'],
                                  'native1024_mae': native[f'{kind}_native1024_valid_mae'],
                                  'fixed_roi_mae': native[f'{kind}_input_selected_roi_mae'],
                                  'detail_box': json.dumps(frozen['detail_box'])})
            if max_error > 1e-5:
                raise RuntimeError(f'OBJ renderer identity mismatch: {run}, {max_error}')
            if method.startswith('shared_'):
                export_qa = read(run / 'viewer_models/viewer_export_qa.json')
                if not export_qa['passed']:
                    raise RuntimeError(f'Standard OBJ export QA failed: {run}')
                if not (run / 'viewer_models/model_normalized.obj').exists():
                    raise FileNotFoundError(run / 'viewer_models/model_normalized.obj')
            stats = {'object': name, 'label': label, 'method': method}
            for cohort, subset in [('all', values['views']),
                                   ('training', [r for r in values['views'] if r['view'] in TRAIN_VIEWS]),
                                   ('heldout_camera', [r for r in values['views'] if r['view'] not in TRAIN_VIEWS])]:
                for key, source in [('mae', 'mae'), ('lpips', 'lpips_crop')]:
                    stats[f'{cohort}_{key}'] = average(subset, f'{kind}_{source}')
                    stats[f'{cohort}_{key}_improvement_fraction'] = 1 - stats[f'{cohort}_{key}'] / average(subset, f'baseline_{source}')
            stats['point_mae'] = values[f'point_mae_{kind}']
            stats['atlas_valid_coverage'] = values['atlas_valid_coverage']
            stats['global_training_updates'] = int(method.split('_')[1]) if method.startswith('shared_') else (2000 if method == 'P0_J' else 0)
            stats['per_object_updates'] = stats['global_training_updates'] // 4 if method.startswith('shared_') else stats['global_training_updates']
            stats['run_path'] = str(run)
            object_rows.append(stats)
            metrics_by_object[name][method] = stats
            checks.append({'object': name, 'method': method, 'common_baseline_metric_max_difference': max_baseline_delta,
                           'common_baseline_texture': True, 'common_input_selected_roi': True,
                           'model_loss_and_inference_settings_match_frozen_J': True,
                           'six_view_external_obj_render_max_error': max_error})
    aggregates = {}
    keys = [k for k in object_rows[0] if k.endswith('_mae') or k.endswith('_lpips')]
    for method in METHODS:
        rows = [r for r in object_rows if r['method'] == method]
        aggregates[method] = {k: average(rows, k) for k in keys}
    for method in METHODS:
        for key in keys:
            aggregates[method][key + '_improvement_fraction'] = 1 - aggregates[method][key] / aggregates['195'][key]
    pairs = []
    for name, label, _ in OBJECTS:
        d = metrics_by_object[name]
        for step in STEPS:
            current = d[f'shared_{step}']
            gap = d['195']['all_lpips'] - d['P0_J']['all_lpips']
            pairs.append({'object': name, 'step': step, 'per_object_updates': budget[step][name],
                          'lpips_delta_vs_per_object_J': current['all_lpips'] - d['P0_J']['all_lpips'],
                          'fraction_of_baseline_to_J_lpips_gain_recovered': (d['195']['all_lpips'] - current['all_lpips']) / gap if abs(gap) > 1e-12 else None,
                          'training_mae_delta_vs_J': current['training_mae'] - d['P0_J']['training_mae'],
                          'heldout_camera_lpips_delta_vs_J': current['heldout_camera_lpips'] - d['P0_J']['heldout_camera_lpips']})
    write_csv(out / 'object_metrics.csv', object_rows)
    write_csv(out / 'view_metrics.csv', view_rows)
    write_csv(out / 'shared_vs_per_object.csv', pairs)
    write_csv(out / 'aggregate_metrics.csv', [{'method': method, **aggregates[method]} for method in METHODS])
    (out / 'aggregates.json').write_text(json.dumps(aggregates, indent=2) + '\n')
    (out / 'comparison_qa.json').write_text(json.dumps({'passed': True, 'scope': 'four training objects; no unseen-object experiment',
        'training_log_sha256': sha(log_path), 'training_log_updates': len(log),
        'checkpoint_records': checkpoint_records, 'checks': checks,
        'metric': 'native 1024 renders area-downsampled to 512; foreground crop resized <=256; VGG LPIPS',
        'not_official_full54': True, 'checkpoint_selection': 'all preregistered 2000/4000/8000 stages reported'}, indent=2) + '\n')
    for detail, filename in [(False, 'overview.png'), (True, 'details.png')]:
        make_grid(paths, canonical, out / filename, detail=detail)
        for vi in (2, 5):
            make_grid(paths, canonical, out / f'heldout_view_{vi:03d}_{filename}', detail=detail, fixed_view=vi)
    for vi in TRAIN_VIEWS:
        make_grid(paths, canonical, out / f'training_view_{vi:03d}_details.png', detail=True, fixed_view=vi)
    loss_plot(log, out, args.loss_window)
    make_viewer_grid(args.root)
    a = aggregates
    final_gain = a['shared_8000']['all_lpips_improvement_fraction']
    final_delta = a['shared_8000']['all_lpips'] - a['P0_J']['all_lpips']
    lines = ['# 四物体共享训练：拟合预算诊断', '',
        f"8,000 步共享模型的六视角宏平均 LPIPS 相对 195 改善 **{final_gain:.2%}**，与单物体 J 的差值为 **{final_delta:+.5f}**（越低越好）。数值方向不能替代实际模型的视觉检查。", '',
        '**全部四个物体都参加训练。本轮用于检查共享模型的拟合能力，不是新物体泛化或正式 full54 结果。** 相机 0/4/9/14 参与训练，2/5 只评估同一训练物体的新相机。', '',
        '[完整物体同框](overview.png) · [固定训练相机细节](details.png) · [新相机 2 细节](heldout_view_002_details.png) · [新相机 5 细节](heldout_view_005_details.png) · [训练损失曲线](training_loss.png)', '',
        '## 预算与比较边界', '',
        '| 对照 | 网络共享范围 | 总更新数 | 每物体更新数 |', '|---|---|---:|---:|',
        '| 195 | 固定基础 atlas | 0 | 0 |',
        '| 单物体 J | 每物体独立一个网络 | 4 × 2,000 | 2,000 |',
        '| Shared 2k | 四物体一个网络 | 2,000 | 500 |',
        '| Shared 4k | 同一训练轨迹 | 4,000 | 1,000 |',
        '| Shared 8k | 同一训练轨迹 | 8,000 | 2,000 |', '',
        '每次更新使用两个重叠 patch。所有登记阶段均报告，未根据评估成绩挑 checkpoint。Shared 8k 与四个独立 J 的每物体曝光次数可参照，但共享参数、总优化器轨迹和逐对象采样顺序不同，不能将其视为仅训练时长不同的严格消融。', '',
        '## 共同六视角 LPIPS ↓', '',
        '| 物体 | 195 | 独立 J | Shared 2k | Shared 4k | Shared 8k |', '|---|---:|---:|---:|---:|---:|']
    for name, label, _ in OBJECTS:
        lines.append(f'| {label} | ' + ' | '.join(f"{metrics_by_object[name][m]['all_lpips']:.5f}" for m in METHODS) + ' |')
    lines.append('| 宏平均 | ' + ' | '.join(f"{a[m]['all_lpips']:.5f}" for m in METHODS) + ' |')
    lines += ['', '## 训练与同物体新相机', '', '| 方法 | 训练相机 LPIPS ↓ | 新相机 LPIPS ↓ | 训练相机 MAE ↓ | 新相机 MAE ↓ |', '|---|---:|---:|---:|---:|']
    for m in METHODS:
        lines.append(f"| {LABELS[m]} | {a[m]['training_lpips']:.5f} | {a[m]['heldout_camera_lpips']:.5f} | {a[m]['training_mae']:.5f} | {a[m]['heldout_camera_mae']:.5f} |")
    lines += ['', '指标沿用已有诊断协议：1024 渲染后 area 降至 512，采用共同可靠前景及最长边 256 的 crop 计算 VGG LPIPS。所有图使用已有 J/195 的输入选区，同一物体同一相机各方法裁剪完全相同；完整 1024 原图保留在各阶段 external_render_qa。MAE、点约束误差和所有逐视角数值见 CSV。', '',
        f'训练曲线将每物体连续 {args.loss_window} 次更新求均值，并以这些更新的平均全局 step 为横坐标；这些随机 patch 的损失不能与固定六视角指标直接等同。', '',
        '## 标准 OBJ 查看', '',
        '请打开下列 `viewer_models` 内的 OBJ，保留同目录 MTL 与 PNG；标准 UV 已在正式导出边界转换，PNG 内容不变。`models` 是旧内部渲染约定的缓存，不是 CloudCompare 交付入口。相同物体坐标重合，每次显示一版保持同视角切换。', '']
    for name, label, _ in OBJECTS:
        links = [f'[{s:,} 步]({os.path.relpath(paths[name][f"shared_{s}"] / "viewer_models/model_normalized.obj", out)})' for s in STEPS]
        lines.append(f'- {label}：' + ' · '.join(links))
    lines += ['', 'Blender 独立导入检查如已完成，见 [查看器 QA](../viewer_qa/blender_qa.json) 与 [12 模型联系表](../viewer_qa/contact_sheet.png)；本机没有 CloudCompare GUI 实测。检查区分原始导出几何与 Blender 导入后可能剔除的退化面。', '',
        '[物体 CSV](object_metrics.csv) · [逐视角 CSV](view_metrics.csv) · [相对独立 J 的差值](shared_vs_per_object.csv) · [宏平均 JSON](aggregates.json) · [对照与渲染 QA](comparison_qa.json)', '',
        '后续判断需结合这些训练对象是否接近独立 J、细节是否清楚以及同物体新相机是否退化。本轮本身不能支持未见物体泛化结论，也不证明增加网络模块能改善视觉。', '']
    (out / 'README.md').write_text('\n'.join(lines))
    print(json.dumps({'summary': str(out), 'passed': True, 'shared_8000_lpips_improvement': final_gain,
                      'shared_8000_minus_P0_J_lpips': final_delta, 'aggregates': aggregates}, indent=2))


if __name__ == '__main__':
    main()
