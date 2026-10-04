#!/usr/bin/env python3
"""CPU-only, object-balanced training curves for the broad surface-detail study.

Each object's log entries are indexed locally; non-overlapping 100-update bins
are averaged before the 33 objects receive equal weight. Incomplete bins remain
NA, rather than silently averaging fewer objects. These are TRAINING objectives,
not held-out metrics, convergence tests, or evidence of gradient conflict.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ['M0', 'MQ', 'MB', 'MQB']
METRICS = ['loss', 'chart_l1', 'render_l1', 'lpips', 'point_mae', 'gradient_norm_before_clip', 'clip_fraction']
TITLES = {'loss': 'Total training loss', 'chart_l1': 'Chart L1', 'render_l1': 'Render L1', 'lpips': 'Training LPIPS',
          'point_mae': 'Point MAE', 'gradient_norm_before_clip': 'Gradient norm before clipping', 'clip_fraction': 'Fraction with gradient norm > 1'}
COLORS = dict(zip(VARIANTS, ['#204ea5', '#cd6c23', '#188269', '#9a4691']))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader()
        writer.writerows({k: 'NA' if v is None else v for k, v in row.items()} for row in rows)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def protocol_path(root, explicit):
    if explicit:
        return explicit
    for parent in [root, *root.parents]:
        if (parent / 'protocol.json').is_file():
            return parent / 'protocol.json'
    raise FileNotFoundError('Cannot find frozen protocol.json; pass --protocol')


def read_log(path, maximum_step, objects):
    # Freeze one byte snapshot. A concurrently appended unfinished final line is
    # not treated as a complete update, even if it happens to parse as JSON.
    data = path.read_bytes(); last_newline = data.rfind(b'\n')
    complete = data[:last_newline + 1] if last_newline >= 0 else b''
    rows = []; last_step = 0; processed = []; after_cutoff = 0
    for index, raw in enumerate(complete.splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw); step = int(row['step'])
        if step <= last_step:
            raise ValueError(f'{path}:{index}: repeated or non-increasing step {step}')
        last_step = step
        if maximum_step is not None and step > maximum_step:
            after_cutoff += 1; continue
        if row['object'] not in objects:
            raise ValueError('Log object outside frozen cohort: ' + str(row['object']))
        if any(key not in row or not math.isfinite(float(row[key])) for key in METRICS[:-1]):
            raise ValueError(f'{path}:{index}: required metric missing or nonfinite')
        row['clip_fraction'] = float(row['gradient_norm_before_clip'] > 1.0)
        rows.append(row); processed.append(raw)
    expected = list(range(1, rows[-1]['step'] + 1)) if rows else []
    present = [r['step'] for r in rows]
    if present != expected:
        raise ValueError('Selected log must contain every update from step 1; resume gaps cannot be silently summarized')
    return rows, {'path': str(path), 'snapshot_bytes': len(data), 'snapshot_sha256': sha(data),
                  'processed_rows_sha256': sha(b'\n'.join(processed) + (b'\n' if processed else b'')),
                  'discarded_unterminated_tail_bytes': len(data) - len(complete), 'rows_after_requested_step': after_cutoff,
                  'requested_step_cap': maximum_step, 'last_snapshot_step': last_step,
                  'last_selected_step': rows[-1]['step'] if rows else None, 'selected_updates': len(rows)}


def means(rows):
    return {metric: float(np.mean([row[metric] for row in rows], dtype=np.float64)) for metric in METRICS}


def aggregate(rows, objects, window, variant):
    per_object = {name: [] for name in objects}
    for row in rows:
        per_object[row['object']].append(row)
    maximum_bins = math.ceil(max(map(len, per_object.values()), default=0) / window)
    object_windows = []; macros = []; comparisons = []
    for bin_index in range(maximum_bins):
        complete_values = []
        for name in objects:
            part = per_object[name][bin_index * window:(bin_index + 1) * window]
            complete = len(part) == window
            value = means(part) if complete else {metric: None for metric in METRICS}
            object_windows.append({'variant': variant, 'object': name, 'window_index': bin_index + 1,
                'local_update_start': bin_index * window + 1, 'local_update_end': (bin_index + 1) * window,
                'observed_updates': len(part), 'window_complete': complete,
                'first_global_step': part[0]['step'] if part else None, 'last_global_step': part[-1]['step'] if part else None, **value})
            if complete:
                complete_values.append(value)
        all_complete = len(complete_values) == len(objects)
        macro = {metric: float(np.mean([v[metric] for v in complete_values], dtype=np.float64)) if all_complete else None for metric in METRICS}
        macros.append({'variant': variant, 'window_index': bin_index + 1,
                       'local_update_start': bin_index * window + 1, 'local_update_end': (bin_index + 1) * window,
                       'objects_expected': len(objects), 'objects_with_complete_window': len(complete_values),
                       'macro_complete': all_complete, **macro})
    for name, values in per_object.items():
        first = means(values[:window]) if len(values) >= window else {k: None for k in METRICS}
        # Require disjoint first/last windows, rather than calling an overlapping
        # or partial tail an independent late-training comparison.
        last = means(values[-window:]) if len(values) >= 2 * window else {k: None for k in METRICS}
        row = {'variant': variant, 'object': name, 'updates': len(values), 'comparison_complete': len(values) >= 2 * window,
               'first_local_start': 1, 'first_local_end': window,
               'last_local_start': len(values) - window + 1 if len(values) >= 2 * window else None,
               'last_local_end': len(values) if len(values) >= 2 * window else None}
        for metric in METRICS:
            f, l = first[metric], last[metric]
            row[metric + '_first'] = f; row[metric + '_last'] = l
            row[metric + '_delta'] = l - f if f is not None and l is not None else None
            row[metric + '_relative_change'] = (l - f) / abs(f) if f not in (None, 0) and l is not None else None
        comparisons.append(row)
    return object_windows, macros, comparisons


def diagnostics(macros, comparisons, objects, window):
    complete = [row for row in macros if row['macro_complete']]
    first_last = {}
    valid = all(row['comparison_complete'] for row in comparisons) and len(comparisons) == len(objects)
    for metric in METRICS:
        first = float(np.mean([row[metric + '_first'] for row in comparisons])) if valid else None
        last = float(np.mean([row[metric + '_last'] for row in comparisons])) if valid else None
        first_last[metric] = {'first_100_object_macro': first, 'last_100_object_macro': last,
            'relative_change': (last - first) / abs(first) if first not in (None, 0) else None,
            'objects_decreased': sum(row[metric + '_delta'] < 0 for row in comparisons) if valid else None,
            'objects_increased': sum(row[metric + '_delta'] > 0 for row in comparisons) if valid else None}
    recent = None
    if len(complete) >= 2:
        previous, latest = complete[-2:]
        recent = {'previous_local_updates': [previous['local_update_start'], previous['local_update_end']],
                  'latest_local_updates': [latest['local_update_start'], latest['local_update_end']],
                  'values': {metric: {'previous': previous[metric], 'latest': latest[metric],
                                      'relative_change': (latest[metric] - previous[metric]) / abs(previous[metric]) if previous[metric] else None} for metric in METRICS}}
    return {'complete_object_balanced_windows': len(complete), 'last_complete_local_update': complete[-1]['local_update_end'] if complete else None,
            'first_last_disjoint_window_comparison_complete': valid, 'first_last': first_last,
            'last_two_complete_windows': recent, 'window': window,
            'warning': 'Differences are noisy training diagnostics. They do not establish convergence, held-out visual improvement, or gradient conflict.'}


def plots(out, macros, object_windows, objects, metadata):
    variants = list(metadata)
    fig, axes = plt.subplots(4, 2, figsize=(14, 14), constrained_layout=True)
    for axis, metric in zip(axes.flat, METRICS):
        for variant in variants:
            selected = [row for row in macros if row['variant'] == variant and row['macro_complete']]
            axis.plot([row['local_update_end'] for row in selected], [row[metric] for row in selected],
                      label=variant, color=COLORS.get(variant), marker='o', markersize=3)
        axis.set_title(TITLES[metric]); axis.set_xlabel('Object-local updates (100-update bins)')
        axis.grid(alpha=.2); axis.legend(fontsize=8)
        if metric == 'clip_fraction':
            axis.set_ylim(-.02, 1.02)
    axes.flat[-1].axis('off')
    axes.flat[-1].text(0, 1, 'TRAINING ONLY\n\nEach complete bin: 100 updates per object.\nMacro: equal weight for all 33 objects.\nAny incomplete object bin: macro is NA.\n\nNo validation images, labels, or metrics read.\nNo budget or model changes follow from these plots.\n\nAbsolute loss differences across objects do not\nestablish opposing gradients or gradient conflict.', va='top', fontsize=11)
    fig.suptitle('Broad study training objectives — object-balanced windows', fontsize=16)
    fig.savefig(out / 'training_object_macro.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(6, 6, figsize=(20, 20), constrained_layout=True)
    for axis, name in zip(axes.flat, objects):
        for variant in variants:
            selected = [row for row in object_windows if row['variant'] == variant and row['object'] == name and row['window_complete']]
            axis.plot([row['local_update_end'] for row in selected], [row['loss'] for row in selected], color=COLORS.get(variant), label=variant, marker='.', markersize=3)
        title = name.replace('Threshold_', '').replace('Porcelain_', '').replace('_', ' ')
        if len(title) > 42:
            title = title[:40] + '…'
        axis.set_title(title, fontsize=8); axis.grid(alpha=.2); axis.tick_params(labelsize=7)
        axis.set_xlabel('local updates', fontsize=7)
    for axis in list(axes.flat)[len(objects):]:
        axis.axis('off')
    axes.flat[0].legend(fontsize=7)
    fig.suptitle('TRAINING ONLY — all 33 objects, individual y-axis scales', fontsize=16)
    fig.savefig(out / 'all33_training_loss.png', dpi=150); plt.close(fig)


def self_test():
    objects = [f'object{i}' for i in range(33)]
    rows = []
    for update in range(200):
        for name in objects:
            rows.append({'step': len(rows) + 1, 'object': name, **{metric: (2 if update < 100 else 1) for metric in METRICS}})
    a, b, c = aggregate(rows, objects, 100, 'M0')
    assert len(a) == 66 and len(b) == 2 and b[0]['loss'] == 2 and b[1]['loss'] == 1
    assert all(row['loss_relative_change'] == -.5 for row in c)
    a, b, c = aggregate(rows[:-1], objects, 100, 'M0')
    assert b[-1]['loss'] is None and b[-1]['objects_with_complete_window'] == 32
    assert c[-1]['loss_last'] is None
    print(json.dumps({'passed': True, 'cpu_only': True, 'checks': ['object-local windows', '33-object equal macro', 'partial macro is NA', 'first/last disjoint windows', 'relative changes']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'output/12_surface_detail_v1/broad_architecture_v1')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--step', type=int, help='Inclusive global-update cap, e.g. 33000 or 66000; later resume entries are ignored')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if args.out is None:
        parser.error('--out is required; use separate partial/final output directories')
    if args.out.exists():
        parser.error('Existing summary preserved; use a fresh output directory')
    if args.step is not None and args.step < 1:
        parser.error('--step must be positive')
    protocol = protocol_path(args.root, args.protocol); frozen = json.loads(protocol.read_text()); objects = frozen['train']
    if len(objects) != 33 or len(set(objects)) != 33:
        raise ValueError('Expected exactly 33 frozen training objects')
    logs = {name: args.root / name / 'training/train_log.jsonl' for name in VARIANTS if (args.root / name / 'training/train_log.jsonl').is_file()}
    if not logs:
        raise FileNotFoundError('No variant/training/train_log.jsonl under the requested root')
    args.out.mkdir(parents=True)
    all_windows = []; all_macro = []; all_comparisons = []; metadata = {}; reports = {}
    for variant, path in logs.items():
        records, metadata[variant] = read_log(path, args.step, set(objects))
        windows, macro, comparisons = aggregate(records, objects, 100, variant)
        all_windows.extend(windows); all_macro.extend(macro); all_comparisons.extend(comparisons)
        reports[variant] = diagnostics(macro, comparisons, objects, 100)
        del records
    csv_write(args.out / 'object_windows.csv', all_windows)
    csv_write(args.out / 'object_macro_windows.csv', all_macro)
    csv_write(args.out / 'object_first_last_100.csv', all_comparisons)
    plots(args.out, all_macro, all_windows, objects, metadata)
    result = {'mode': 'training_only_object_balanced_100_update_windows', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'root': str(args.root.resolve()), 'requested_step_cap': args.step, 'window': 100,
              'objects': objects, 'protocol': str(protocol.resolve()), 'protocol_sha256': sha(protocol.read_bytes()),
              'script_sha256': sha(Path(__file__).read_bytes()), 'variants_present': list(logs),
              'variants_absent': [v for v in VARIANTS if v not in logs], 'logs': metadata, 'summaries': reports,
              'no_GT_or_label_assets_read': True, 'validation_metrics_read': False, 'gpu_used': False,
              'clip_fraction_definition': 'Proportion of recorded gradient_norm_before_clip > 1.0; trainer clip threshold is 1.0',
              'notes': ['Logs already contain scalar training objectives; no target assets were opened.',
                        'Window means require 100 observed updates for that object. Macro requires all 33 complete object windows.',
                        'First versus last 100 uses actual observed tail and requires at least 200 object updates to avoid overlap.',
                        'Different absolute object losses cannot establish gradient conflict; direction information is absent.',
                        'Camera, patch selection, and loss sampling vary across updates; curves do not establish convergence or visual quality.',
                        'No training budget or model changes are inferred from this diagnostic.']}
    write(args.out / 'summary.json', result)
    lines = ['# 跨物体训练曲线诊断', '', '**仅训练日志，不是 validation 效果或收敛证明。** 每对象按本地更新序号组成不重叠的 100 次窗口，再对全部 33 对象等权平均；任何对象窗口不足时，宏平均记为 NA。', '',
             f'全局更新截断：{args.step if args.step is not None else "读取时日志快照终点"}。存在组：{", ".join(logs)}；缺少组：{", ".join(result["variants_absent"]) or "无"}。', '',
             '| 组别 | 已读取步数 | 完整本地窗口 | 首100 → 末100 loss | 最近两个完整窗口 loss |', '|---|---:|---:|---:|---:|']
    def percent(x):
        return 'NA' if x is None else f'{x:+.2%}'
    for name, report in reports.items():
        fl = report['first_last']['loss']; recent = report['last_two_complete_windows']
        lines.append(f'| {name} | {metadata[name]["selected_updates"]} | {report["complete_object_balanced_windows"]} | {percent(fl["relative_change"])} | {percent(recent["values"]["loss"]["relative_change"] if recent else None)} |')
    lines += ['', '首末比较要求每对象至少 200 次更新，避免两个 100 次窗口重叠。末窗口使用各对象真实末 100 条记录，未必与整百分箱对齐。正数表示该训练量上升，负数表示下降；不同对象的绝对 loss 大小不能直接解释为梯度冲突。', '',
              '[全部指标的33对象宏曲线](training_object_macro.png) · [33对象各自loss小图](all33_training_loss.png)', '',
              '[对象窗口表](object_windows.csv) · [宏窗口表](object_macro_windows.csv) · [首末100对照](object_first_last_100.csv) · [快照指纹及数值汇总](summary.json)', '',
              'loss、chart L1、render L1、训练 LPIPS、point MAE、裁剪前梯度范数与 norm>1 比例均保留。窗口均值仍受 patch/相机采样影响；图中变化只帮助观察拟合过程，不据此改变已冻结预算或网络。', '']
    (args.out / 'README.md').write_text('\n'.join(lines))
    print(json.dumps({'out': str(args.out), 'variants': list(logs), 'step_cap': args.step,
                      'summaries': {name: {'last_complete_local_update': r['last_complete_local_update'], 'first_last_loss': r['first_last']['loss'], 'recent_loss': r['last_two_complete_windows']['values']['loss'] if r['last_two_complete_windows'] else None} for name, r in reports.items()}}, indent=2))


if __name__ == '__main__':
    main()
