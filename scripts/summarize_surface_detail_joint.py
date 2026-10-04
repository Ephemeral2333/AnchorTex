#!/usr/bin/env python3
"""Summarize frozen S/J/O and fixed-J geometry-selection G diagnostics.

All methods use the same 195 baseline, masks, cameras, and input-selected ROIs.
The four objects are supervised per-object fits. Old P0 is historical context:
4000 single-patch updates differ from the matched S/J/O 2000 two-patch updates.
"""
from __future__ import annotations

import argparse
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
METHODS = ['old_P0', 'S', 'J', 'O', 'G']
LABELS = {'old_P0': 'Old P0', 'S': 'S: independent', 'J': 'J: joint', 'O': 'O: + overlap', 'G': 'G: geometry'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def metric_mean(rows, key):
    return sum(row[key] for row in rows) / len(rows)


def font(size):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_path(args, method, name):
    path = (args.old_root / name) if method == 'old_P0' else (args.root / method / name)
    if (path / 'models/model_normalized.obj').exists():
        return path
    nested = path / name
    if (nested / 'models/model_normalized.obj').exists():
        return nested
    raise FileNotFoundError(f'Final exported mesh missing for {method}/{name}: {path}')


def sampling_signature(path):
    rows = [json.loads(line) for line in (path / 'train_log.jsonl').read_text().splitlines() if line]
    simplified = [{'step': r['step'], 'object': r['object'], 'patch_ids': r['patch_ids'], 'render_view': r['render_view']} for r in rows]
    return hashlib.sha256(json.dumps(simplified, sort_keys=True).encode()).hexdigest(), len(rows)


def make_grid(args, paths, canonical, destination, *, heldout=False, detail=False, methods=None):
    methods = methods or METHODS
    columns = ['GT', '195'] + methods
    cell, label_width, header, row_height = 288, 128, 92, 316
    canvas = Image.new('RGB', (label_width + cell * len(columns), header + row_height * len(OBJECTS)), (247, 248, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), 'P0: GT-supervised per-object diagnostic; NOT unseen-object generalization', fill=(25, 29, 38), font=font(18))
    camera_text = 'Held-out camera of the same trained object' if heldout else 'Training camera of the fitted object'
    draw.text((12, 38), camera_text + ' | Same input-selected ROI for every method | Actual exported OBJ renders', fill=(66, 72, 82), font=font(14))
    for col, label in enumerate(columns):
        draw.text((label_width + col * cell + 10, 67), LABELS.get(label, label), fill=(25, 29, 38), font=font(17))
    for row, (name, label, training_view) in enumerate(OBJECTS):
        vi = 5 if heldout else training_view
        reference = next(r for r in canonical[name]['views'] if r['view'] == vi)
        box = reference['detail_box'] if detail else reference['foreground_box']
        y = header + row * row_height
        draw.text((8, y + 18), label, fill=(25, 29, 38), font=font(14))
        draw.text((8, y + 43), f'view {vi}', fill=(77, 82, 93), font=font(13))
        for col, method in enumerate(columns):
            if method in ('GT', '195'):
                directory = paths[name]['old_P0'] / 'external_render_qa'
                image_name = 'GT' if method == 'GT' else 'baseline'
            else:
                directory = paths[name][method] / 'external_render_qa'
                image_name = 'restored'
            src = Image.open(directory / f'view_{vi:03d}_{image_name}_1024.png').convert('RGB').crop(box)
            scale = min((cell - 12) / src.width, (row_height - 22) / src.height)
            if not detail:
                scale = min(1.0, scale)
            src = src.resize((max(1, round(src.width * scale)), max(1, round(src.height * scale))), Image.Resampling.LANCZOS)
            canvas.paste(src, (label_width + col * cell + (cell - src.width) // 2, y + (row_height - src.height) // 2))
    canvas.save(destination)


def geometry_region_change(name, paths):
    def rgb(path):
        return np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255
    j, g = paths['J'], paths['G']
    jm = rgb(j / 'coverage.png')[..., 0] > .5
    gm = rgb(g / 'coverage.png')[..., 0] > .5
    delta = np.abs(rgb(j / 'restored_atlas.png') - rgb(g / 'restored_atlas.png')).mean(-1)
    common = jm & gm
    return {'object': name, 'G_new_texels': int((gm & ~jm).sum()),
            'J_texels_removed_by_G': int((jm & ~gm).sum()), 'common_texels': int(common.sum()),
            'common_texel_mean_abs_rgb_change': float(delta[common].mean()),
            'common_texel_fraction_changed_more_than_1_over_255': float((delta[common] > 1 / 255).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'output/12_surface_detail_v1/p0_joint_v1')
    parser.add_argument('--old-root', type=Path, default=ROOT / 'output/12_surface_detail_v1/p0_overfit_v2')
    args = parser.parse_args()
    out = args.root / 'summary'
    out.mkdir(parents=True, exist_ok=True)
    paths, canonical, metrics = {}, {}, {}
    rows, view_rows, audits, pair_rows = [], [], [], []
    for name, label, _ in OBJECTS:
        paths[name] = {method: run_path(args, method, name) for method in METHODS}
        canonical[name] = read(paths[name]['old_P0'] / 'external_render_qa/qa.json')
        old_metrics = read(paths[name]['old_P0'] / 'evaluation/metrics.json')
        baseline_by_view = {r['view']: r for r in old_metrics['views']}
        canonical_by_view = {r['view']: r for r in canonical[name]['views']}
        baseline_texture_hash = canonical[name]['baseline_texture_sha256']
        metrics[name] = {}
        signatures = {}
        for method in METHODS:
            run = paths[name][method]
            config = read(run / 'resolved_run.json')
            values = read(run / 'evaluation/metrics.json')
            qa = read(run / 'external_render_qa/qa.json')
            if not qa['passed'] or qa['baseline_texture_sha256'] != baseline_texture_hash:
                raise RuntimeError(f'{method}/{name}: external QA or common baseline texture failed')
            if set(r['view'] for r in values['views']) != set(baseline_by_view):
                raise RuntimeError(f'{method}/{name}: camera list differs from the registered six views')
            canonical_rows = {r['view']: r for r in qa['views']}
            checks = []
            for r in values['views']:
                vi = r['view']; original = baseline_by_view[vi]; native = canonical_rows[vi]; fixed = canonical_by_view[vi]
                if native['detail_box'] != fixed['detail_box'] or native['foreground_box'] != fixed['foreground_box']:
                    raise RuntimeError(f'{method}/{name}/view{vi}: input-selected ROI changed')
                baseline_delta = max(abs(r['baseline_mae'] - original['baseline_mae']), abs(r['baseline_lpips_crop'] - original['baseline_lpips_crop']))
                if baseline_delta > 1e-5:
                    raise RuntimeError(f'{method}/{name}/view{vi}: baseline metric convention changed by {baseline_delta}')
                checks.append(baseline_delta)
                row = {'object': name, 'method': method, 'view': vi,
                       'camera_role': 'training' if vi in config['train_views'] else 'heldout_same_object',
                       'baseline_mae': r['baseline_mae'], 'restored_mae': r['restored_mae'],
                       'baseline_lpips_crop': r['baseline_lpips_crop'], 'restored_lpips_crop': r['restored_lpips_crop'],
                       'baseline_native1024_mae': native['baseline_native1024_valid_mae'],
                       'restored_native1024_mae': native['restored_native1024_valid_mae'],
                       'baseline_fixed_roi_mae': native['baseline_input_selected_roi_mae'],
                       'restored_fixed_roi_mae': native['restored_input_selected_roi_mae'],
                       'detail_box': json.dumps(fixed['detail_box'])}
                view_rows.append(row)
            train = [r for r in values['views'] if r['view'] in config['train_views']]
            heldout = [r for r in values['views'] if r['view'] not in config['train_views']]
            record = {'object': name, 'label': label, 'method': method,
                      'all_lpips': metric_mean(values['views'], 'restored_lpips_crop'),
                      'baseline_all_lpips': metric_mean(values['views'], 'baseline_lpips_crop'),
                      'training_lpips': metric_mean(train, 'restored_lpips_crop'),
                      'heldout_camera_lpips': metric_mean(heldout, 'restored_lpips_crop'),
                      'training_mae': metric_mean(train, 'restored_mae'),
                      'baseline_training_mae': metric_mean(train, 'baseline_mae'),
                      'training_mae_improvement_fraction': 1 - metric_mean(train, 'restored_mae') / metric_mean(train, 'baseline_mae'),
                      'coverage': values['atlas_valid_coverage'],
                      'point_mae': values['point_mae_restored'], 'baseline_point_mae': values['point_mae_baseline'],
                      'training_updates': 4000 if method == 'old_P0' else (0 if method == 'G' else 2000),
                      'training_patch_forwards_per_update': 1 if method == 'old_P0' else (0 if method == 'G' else 2),
                      'source_training_method': 'J' if method == 'G' else method,
                      'run_path': str(run)}
            record['passes_30pct_color_gate'] = record['training_mae_improvement_fraction'] >= .30
            rows.append(record);metrics[name][method] = record
            identity = max(r[k] for r in qa['views'] for k in r if k.endswith('external_vs_cached_max_error'))
            audit = {'object': name, 'method': method, 'common_baseline_metric_max_difference': max(checks),
                     'common_baseline_texture': True, 'common_input_roi': True, 'external_render_identity_max_error': identity}
            if method in ('S', 'J', 'O'):
                training_run = args.root / method / name
                signature, steps = sampling_signature(training_run)
                signatures[method] = signature
                if steps != 2000:
                    raise RuntimeError(f'{method}/{name}: expected 2000 matched updates, found {steps}')
                audit.update(sampling_signature=signature, training_updates=steps)
            if method == 'G':
                fixed = read(run / 'fixed_checkpoint_audit.json')
                if not fixed['passed'] or fixed['checkpoint_hash_before'] != sha(args.root / 'J' / name / 'checkpoint_latest.pt'):
                    raise RuntimeError(f'G/{name}: fixed J checkpoint audit failed')
                audit['fixed_j_checkpoint_and_label_guard_passed'] = True
            audits.append(audit)
        if len(set(signatures.values())) != 1:
            raise RuntimeError(f'S/J/O patch and render-view schedules differed for {name}: {signatures}')
        for candidate, reference in [('J', 'S'), ('O', 'J'), ('G', 'J')]:
            a, b = metrics[name][candidate], metrics[name][reference]
            pair_rows.append({'object': name, 'comparison': candidate + '_minus_' + reference,
                              'lpips_delta_lower_is_better': a['all_lpips'] - b['all_lpips'],
                              'heldout_lpips_delta_lower_is_better': a['heldout_camera_lpips'] - b['heldout_camera_lpips'],
                              'training_mae_delta_lower_is_better': a['training_mae'] - b['training_mae'],
                              'coverage_delta': a['coverage'] - b['coverage'], 'point_mae_delta': a['point_mae'] - b['point_mae']})
    geometry_changes = [geometry_region_change(name, paths[name]) for name, _, _ in OBJECTS]
    (out / 'geometry_region_change.json').write_text(json.dumps(geometry_changes, indent=2) + '\n')
    write_csv(out / 'object_metrics.csv', rows)
    write_csv(out / 'view_metrics.csv', view_rows)
    write_csv(out / 'paired_differences.csv', pair_rows)
    (out / 'qa.json').write_text(json.dumps({'passed': True, 'checks': audits,
        'sampling_budget': 'S/J/O have identical 2000 two-patch update schedules for every object',
        'timing_caveat': 'Up to three independent processes shared one GPU; wall time is not a method-latency ranking'}, indent=2) + '\n')
    for heldout, detail, filename in [(False, False, 'overview.png'), (False, True, 'details.png'), (True, False, 'heldout_overview.png'), (True, True, 'heldout_details.png')]:
        make_grid(args, paths, canonical, out / filename, heldout=heldout, detail=detail)
    make_grid(args, paths, canonical, out / 'joint_vs_independent_details.png', detail=True, methods=['S', 'J'])
    lines = ['# P0 融合与覆盖对照：S / J / O / G', '',
             '**全部结果都是四个物体分别使用自身 GT 训练的诊断，不是未见物体泛化。** 相机 0/4/9/14 提供训练监督，2/5 仅评估同一训练物体的新视角。', '',
             '[全部方法总览](overview.png) · [同框细节](details.png) · [未训练相机总览](heldout_overview.png) · [未训练相机细节](heldout_details.png) · [S/J 聚焦对照](joint_vs_independent_details.png)', '',
             '图片来自实际导出的 OBJ，经独立渲染器在原始共同归一化下生成原生 1024 图；所有方法使用旧 P0 已冻结的输入基线/几何 ROI，未按恢复误差挑框。', '',
             '| 组别 | 唯一主要变化及比较意义 |', '|---|---|',
             '| 195 | 同一基础 atlas，统一 2048 输出与采样 |',
             '| 旧 P0 | 历史 4,000 次单 patch 更新；优化器更新数不同，仅作参考 |',
             '| S | 每次两个 patch 独立写回、独立计算渲染损失，再取平均 |',
             '| J | 相同两个 patch 联合归一化写回，渲染共同 atlas；与 S 构成受控比较 |',
             '| O | J 加权重 0.05 的独立 patch 重叠一致性损失 |',
             '| G | 固定 J 最终 checkpoint，只把推理选区改为几何面积贪心，每视角最多 12 个；没有追加训练 |', '',
             'S/J/O 均为 2,000 次更新、每次两个 patch，初始化、patch 及渲染相机采样逐项一致。G 的 checkpoint 来源固定为 J，没有根据 S/J/O 成绩挑选。最多三个独立进程共享 GPU，墙钟时间不可用于方法延迟排名。', '',
             '## 六视角 LPIPS↓', '',
             '这是原生 1024 渲染后 area 降至 512，在共同可靠前景包围框、相同 mask、最长边 256 的 crop 上计算的 VGG LPIPS；不是官方 full54 指标。训练/未训练相机分别的指标、point MAE 与覆盖率见 CSV。', '',
             '| 物体 | 195 | 旧 P0 | S | J | O | G |', '|---|---:|---:|---:|---:|---:|---:|']
    for name, label, _ in OBJECTS:
        d = metrics[name]
        lines.append(f"| {label} | {d['S']['baseline_all_lpips']:.4f} | " + ' | '.join(f"{d[m]['all_lpips']:.4f}" for m in METHODS) + ' |')
    lines += ['', '## 受控比较', '', '| 比较 | 四物体平均 LPIPS 差值↓ | LPIPS 改善物体数 |', '|---|---:|---:|']
    for comparison in ['J_minus_S', 'O_minus_J', 'G_minus_J']:
        relevant = [r for r in pair_rows if r['comparison'] == comparison]
        delta = metric_mean(relevant, 'lpips_delta_lower_is_better')
        wins = sum(r['lpips_delta_lower_is_better'] < 0 for r in relevant)
        lines.append(f"| {comparison.replace('_minus_', ' − ')} | {delta:+.5f} | {wins}/4 |")
    lines += ['', '四个训练物体与单个随机种子的结果不足以证明泛化或统计稳定性；感知距离改善也不能替代颜色、结构和接缝检查。', '',
              '## 预登记颜色门槛与覆盖', '', '| 物体 | S 颜色改善 | J | O | G | J→G 覆盖 |', '|---|---:|---:|---:|---:|---:|']
    for name, label, _ in OBJECTS:
        d = metrics[name]
        scores = [f"{d[m]['training_mae_improvement_fraction']:.1%}{' ✓' if d[m]['passes_30pct_color_gate'] else ''}" for m in ['S', 'J', 'O', 'G']]
        lines.append(f"| {label} | " + ' | '.join(scores) + f" | {d['J']['coverage']:.1%} → {d['G']['coverage']:.1%} |")
    lines += ['', '✓ 表示训练相机可靠区域颜色 MAE 相对 195 下降至少 30%；其余不满足原 P0 门槛，不能只凭视觉图认定全部条件通过。', '',
              '- 尚无正式接缝指标、人评或新物体泛化结论。Hann 权重归一化不保证覆盖边缘无突变。',
              '- G 可能改变 patch 分布、扩大覆盖并影响已覆盖区域的融合，因此报告整体结果和原有区域潜在退化，不自动把更高覆盖等同更高质量。',
              '- 单物体 study 的最终 resolved JSON 曾覆盖训练时附加元数据；训练源码哈希以本轮 `../provenance/source_hashes.json` 冻结记录为准，checkpoint 保存了训练配置。', '',
              '## 产物', '', '[物体汇总 CSV](object_metrics.csv) · [逐视角 CSV](view_metrics.csv) · [受控差值 CSV](paired_differences.csv) · [G 新增与既有区域变化](geometry_region_change.json) · [公平采样及独立渲染核验](qa.json)', '']
    for name, label, _ in OBJECTS:
        links = []
        for method in METHODS:
            target = os.path.relpath(paths[name][method] / 'models/model_normalized.obj', out)
            links.append(f'[{method}]({target})')
        lines.append(f"- {label} 纹理网格：" + ' · '.join(links))
    (out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'summary': str(out), 'objects': len(OBJECTS), 'methods': METHODS, 'qa_passed': True}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
