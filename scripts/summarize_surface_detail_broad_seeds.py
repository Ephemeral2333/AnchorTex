#!/usr/bin/env python3
"""Summarize complete, matched three-seed broad-study confirmation results.

Each seed first averages the same nine validation objects equally. Across-seed
standard deviations describe training variability, not 27 independent objects.
No test results, original GT labels, model tensors or GPU modules are read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

METRICS = ('mae', 'lpips_crop', 'psnr', 'point_mae')
VIEWS = {0, 4, 9, 14, 2, 5}
SPRITZ = 'Spritz_Easter_Basket_Plastic_Teal'
TOL = 1e-7


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mean(values):
    return statistics.mean(values)


def close(a, b):
    return math.isfinite(a) and math.isfinite(b) and abs(a-b) <= TOL


def direction(delta, metric):
    oriented = delta if metric == 'psnr' else -delta
    return 'favorable' if oriented > TOL else 'unfavorable' if oriented < -TOL else 'numerical_tie'


def summarize_variability(values):
    return {'mean': mean(values), 'sample_standard_deviation': statistics.stdev(values),
            'minimum': min(values), 'maximum': max(values), 'seed_count': len(values)}


def load_group(root, seed, variant, step, protocol):
    base = root if seed == protocol['seeds'][0] else root/'seeds'/str(seed)
    directory = base/variant/f'step_{step:06d}'
    summary_path = directory/'summary.json'
    if not summary_path.is_file():
        return None
    summary = read(summary_path)
    require(summary['checkpoint_step'] == step, f'{directory}: wrong checkpoint step')
    rows = {r['object']: r for r in summary['objects']}
    require(len(rows) == len(summary['objects']), f'{directory}: duplicate summary objects')
    require(set(rows) <= set(protocol['train'] + protocol['validation']), f'{directory}: object outside approved train/validation')
    group = summary['groups']['unseen_object_validation']
    require(set(group['objects']) == set(protocol['validation']) and len(group['objects']) == 9,
            f'{directory}: main group must contain all nine validation objects')
    # The primary-seed step also contains 33 training diagnostics. Only the
    # explicitly frozen validation list is extracted for all comparisons.
    resolved = read(base/variant/'training/resolved_run.json')
    require(resolved['seed'] == seed, f'{directory}: training seed mismatch')
    values, baseline, files = {}, {}, {str(summary_path): sha(summary_path)}
    eligible_count = 0
    for name in protocol['validation']:
        path = directory/name/'evaluation/metrics.json'
        metric = read(path)
        files[str(path)] = sha(path)
        require(metric['diagnostic'] == 'unseen_object_validation', f'{path}: wrong object role')
        require(metric.get('static_atlas_saved_before_labels_loaded') is True, f'{path}: missing inference contract')
        all_views = metric['views']
        require({v['view'] for v in all_views} == VIEWS and len(all_views) == 6, f'{path}: six raw views not retained')
        accepted = []
        for view in all_views:
            wanted = not(name == SPRITZ and view['view'] in (4, 5))
            require(view.get('metric_eligible') is wanted and view.get('geometry_qa_accepted') is wanted,
                    f'{path}: changed pretraining geometry eligibility at view {view["view"]}')
            if wanted:
                accepted.append(view)
            for prefix in ('baseline', 'restored'):
                for key in METRICS[:3]:
                    require(math.isfinite(view[prefix+'_'+key]), f'{path}: nonfinite {prefix}_{key}')
        eligible_count += len(accepted)
        values[name], baseline[name] = {}, {}
        for key in METRICS[:3]:
            values[name][key] = mean(v['restored_'+key] for v in accepted)
            baseline[name][key] = mean(v['baseline_'+key] for v in accepted)
            require(close(values[name][key], rows[name]['restored_'+key]), f'{path}: restored object mean mismatch for {key}')
            require(close(baseline[name][key], rows[name]['baseline_'+key]), f'{path}: baseline object mean mismatch for {key}')
        values[name]['point_mae'] = metric['point_mae_restored']
        baseline[name]['point_mae'] = metric['point_mae_baseline']
        require(math.isfinite(values[name]['point_mae']) and math.isfinite(baseline[name]['point_mae']), f'{path}: nonfinite point error')
    require(eligible_count == 52, f'{directory}: expected 52 eligible validation views')
    for key in METRICS[:3]:
        require(close(mean(v[key] for v in values.values()), group['restored_'+key]), f'{directory}: restored object-macro mismatch for {key}')
        require(close(mean(v[key] for v in baseline.values()), group['baseline_'+key]), f'{directory}: baseline object-macro mismatch for {key}')
    return {'seed': seed, 'variant': variant, 'step': step, 'values': values, 'baseline': baseline,
            'macro': {key: mean(v[key] for v in values.values()) for key in METRICS},
            'baseline_macro': {key: mean(v[key] for v in baseline.values()) for key in METRICS},
            'validation_objects': 9, 'eligible_camera_scores': eligible_count,
            'total_summary_objects': len(rows), 'checkpoint_sha256': summary['checkpoint_sha256'],
            'input_sha256': files}


def build(args):
    root = args.root.absolute()
    protocol = read(root/'protocol.json')
    require(len(protocol['seeds']) == 3 and len(set(protocol['seeds'])) == 3, 'Protocol must freeze exactly three distinct confirmation seeds')
    require(len(protocol['validation']) == 9 and len(set(protocol['validation'])) == 9, 'Protocol must freeze nine distinct validation objects')
    report = {'status': 'pending', 'complete_confirmation': False, 'root': str(root), 'step': args.step,
              'seeds': protocol['seeds'], 'validation_objects': protocol['validation'], 'variants': [],
              'complete_groups': [], 'pending': [], 'errors': [], 'seed_metrics': [], 'object_seed_metrics': [],
              'cross_seed_summary': [], 'paired_seed_macro_deltas': [], 'paired_object_deltas': [],
              'paired_cross_seed_summary': [], 'input_sha256': {str(root/'protocol.json'): sha(root/'protocol.json')},
              'methodology': {'object_weighting': 'Equal weight for each of the same 9 objects within every seed',
                  'camera_weighting': 'Eligible cameras equally averaged within each object; 52/54 eligible, with all six raw images retained',
                  'seed_standard_deviation': 'Sample standard deviation, denominator 3-1; training-seed variability only',
                  'paired_delta': 'Candidate minus M0 for the same object and seed; negative favors candidate for MAE/LPIPS/point MAE, positive for PSNR',
                  'direction_tolerance': TOL, 'direction_tie_scope': 'Numerical tolerance, not a perceptual tie or visual acceptance threshold',
                  'independent_object_count': 9, 'object_seed_pairs_are_independent': False,
                  'confidence_intervals': None, 'statistical_significance_claimed': False,
                  'selection_caveat': 'The same development validation objects selected candidates at 33k; repeating seeds does not create a fresh test set',
                  'small_sample_caveat': 'Only 9 validation objects; the original full54 was used historically. No new-object testing or human preference result is inferred'},
              'test_results_read': False, 'gpu_used': False, 'script_sha256': sha(__file__)}
    promotion = root/'promotion.json'
    if not promotion.is_file():
        report['pending'].append({'reason': 'Candidate promotion has not been frozen; no candidate identities inferred'})
        return report
    selected = read(promotion)['selected']
    require(len(selected) == 3 and len(set(selected)) == 3 and 'M0' in selected and set(selected) <= {'M0','MQ','MB','MQB'},
            'Promotion must select M0 and two distinct candidates')
    report['variants'] = selected
    report['input_sha256'][str(promotion)] = sha(promotion)
    groups = {}
    common_baseline = None
    for seed in protocol['seeds']:
        for variant in selected:
            try:
                group = load_group(root, seed, variant, args.step, protocol)
                if group is None:
                    report['pending'].append({'seed': seed, 'variant': variant, 'reason': 'Complete 66k evaluation summary absent'})
                    continue
                if common_baseline is None:
                    common_baseline = group['baseline']
                else:
                    for name in protocol['validation']:
                        for key in METRICS:
                            require(close(group['baseline'][name][key], common_baseline[name][key]),
                                    f'seed {seed}/{variant}/{name}: fixed baseline changed for {key}')
                groups[(seed, variant)] = group
                report['complete_groups'].append({k: group[k] for k in ('seed','variant','step','validation_objects','eligible_camera_scores','total_summary_objects','checkpoint_sha256')})
                report['input_sha256'].update(group['input_sha256'])
                for key in METRICS:
                    report['seed_metrics'].append({'seed': seed, 'variant': variant, 'metric': key,
                        'object_count': 9, 'restored_macro': group['macro'][key], 'baseline_195_macro': group['baseline_macro'][key],
                        'delta_vs_195': group['macro'][key]-group['baseline_macro'][key]})
                    for name in protocol['validation']:
                        report['object_seed_metrics'].append({'seed': seed, 'variant': variant, 'object': name, 'metric': key,
                            'restored': group['values'][name][key], 'baseline_195': group['baseline'][name][key]})
            except (OSError, ValueError, KeyError, TypeError) as exc:
                report['errors'].append(f'seed {seed}/{variant}: {type(exc).__name__}: {exc}')
    if report['errors']:
        report['status'] = 'failed'
        return report
    if report['pending'] or len(groups) != 9:
        return report
    # Across-seed statements are withheld until all 3 x 3 matched groups exist.
    for variant in selected:
        for key in METRICS:
            values = [groups[(seed, variant)]['macro'][key] for seed in protocol['seeds']]
            report['cross_seed_summary'].append({'variant': variant, 'metric': key, **summarize_variability(values),
                **{f'value_seed_{seed}': value for seed,value in zip(protocol['seeds'], values)}})
    for variant in [v for v in selected if v != 'M0']:
        for key in METRICS:
            macro_deltas = []
            object_records = []
            for seed in protocol['seeds']:
                delta = groups[(seed, variant)]['macro'][key]-groups[(seed, 'M0')]['macro'][key]
                macro_deltas.append(delta)
                report['paired_seed_macro_deltas'].append({'seed': seed, 'variant': variant, 'reference': 'M0', 'metric': key,
                    'delta': delta, 'direction': direction(delta,key), 'object_count': 9})
            for name in protocol['validation']:
                deltas = [groups[(seed, variant)]['values'][name][key]-groups[(seed, 'M0')]['values'][name][key] for seed in protocol['seeds']]
                signs = [direction(value,key) for value in deltas]
                counts = {sign: signs.count(sign) for sign in ('favorable','unfavorable','numerical_tie')}
                record = {'variant': variant, 'reference': 'M0', 'object': name, 'metric': key,
                    **summarize_variability(deltas), **{f'delta_seed_{seed}': value for seed,value in zip(protocol['seeds'],deltas)},
                    **{sign+'_seeds': count for sign,count in counts.items()},
                    'favorable_seed_fraction': counts['favorable']/3, 'majority_direction_fraction': max(counts.values())/3}
                object_records.append(record)
                report['paired_object_deltas'].append(record)
            require(close(mean(r['mean'] for r in object_records), mean(macro_deltas)), 'Object-paired and seed-macro delta means disagree')
            report['paired_cross_seed_summary'].append({'variant': variant, 'reference': 'M0', 'metric': key,
                **summarize_variability(macro_deltas), 'macro_favorable_seeds': sum(direction(x,key)=='favorable' for x in macro_deltas),
                'macro_numerical_tie_seeds': sum(direction(x,key)=='numerical_tie' for x in macro_deltas),
                'objects_favorable_all_three_seeds': sum(r['favorable_seeds']==3 for r in object_records),
                'objects_unfavorable_all_three_seeds': sum(r['unfavorable_seeds']==3 for r in object_records),
                'objects_numerical_tie_all_three_seeds': sum(r['numerical_tie_seeds']==3 for r in object_records),
                'objects_mixed_across_seeds': sum(max(r['favorable_seeds'],r['unfavorable_seeds'],r['numerical_tie_seeds'])<3 for r in object_records),
                'independent_object_count': 9})
    for path, digest in report['input_sha256'].items():
        require(sha(path) == digest, f'Input report changed during summary: {path}')
    report['status'] = 'complete'
    report['complete_confirmation'] = True
    return report


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def save(out, report):
    out.mkdir(parents=True, exist_ok=False)
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    for key in ('seed_metrics','object_seed_metrics','cross_seed_summary','paired_seed_macro_deltas','paired_object_deltas','paired_cross_seed_summary'):
        write_csv(out/(key+'.csv'), report[key])
    lines = ['# Broad surface-detail three-seed confirmation', '', f"Status: **{report['status']}**. Complete matched confirmation: **{report['complete_confirmation']}**.", '',
        'Each seed averages the same nine validation objects equally. Sample standard deviations describe variability across three training seeds. The 27 object–seed pairs are not 27 independent objects.', '',
        'This remains the development validation set used for 33k candidate selection, not a pristine external test. Numerical direction counts are not human visual preferences. No confidence interval or significance claim is produced.']
    if report['complete_confirmation']:
        lines += ['', '| Variant | LPIPS mean ± sample SD | MAE mean ± sample SD | PSNR mean ± sample SD |', '|---|---:|---:|---:|']
        lookup = {(row['variant'],row['metric']):row for row in report['cross_seed_summary']}
        for variant in report['variants']:
            cells = [f"{lookup[(variant,k)]['mean']:.6f} ± {lookup[(variant,k)]['sample_standard_deviation']:.6f}" for k in ('lpips_crop','mae','psnr')]
            lines.append('| '+variant+' | '+' | '.join(cells)+' |')
        lines += ['', '| Candidate vs M0, LPIPS | Mean paired delta ± seed SD | Favorable macro seeds | Objects favorable in all three seeds |', '|---|---:|---:|---:|']
        for row in report['paired_cross_seed_summary']:
            if row['metric']=='lpips_crop':
                lines.append(f"| {row['variant']} | {row['mean']:.6f} ± {row['sample_standard_deviation']:.6f} | {row['macro_favorable_seeds']} / 3 | {row['objects_favorable_all_three_seeds']} / 9 |")
        lines += ['', 'Paired delta is candidate minus M0: negative favors the candidate for LPIPS, color MAE and point MAE; positive favors it for PSNR. All per-seed and per-object values remain in the CSV files.']
    if report['pending']:
        lines += ['', 'Pending groups:'] + ['- '+json.dumps(row,ensure_ascii=False) for row in report['pending']]
    if report['errors']:
        lines += ['', 'Errors:'] + ['- '+error for error in report['errors']]
    (out/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--step',type=int,choices=[66000],default=66000)
    parser.add_argument('--out',type=Path,help='Optional fresh report directory; existing directories are preserved')
    parser.add_argument('--require-complete',action='store_true',help='Exit 2 for pending confirmation, in addition to JSON status')
    args=parser.parse_args()
    if args.out and args.out.exists():parser.error('Choose a new report directory')
    try:
        report=build(args)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        report={'status':'failed','complete_confirmation':False,'errors':[f'{type(exc).__name__}: {exc}'],'pending':[],
            'seed_metrics':[],'object_seed_metrics':[],'cross_seed_summary':[],'paired_seed_macro_deltas':[],
            'paired_object_deltas':[],'paired_cross_seed_summary':[],'gpu_used':False,'test_results_read':False}
    if args.out:save(args.out,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if report['status']=='failed':raise SystemExit(1)
    if report['status']=='pending' and args.require_complete:raise SystemExit(2)


if __name__=='__main__':main()
