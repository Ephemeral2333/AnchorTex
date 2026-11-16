"""Separate geometry and RGB error on a frozen independent split; GT is evaluation-only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path('/media/data2/liyh/AnchorTex/runtime')
sys.path.insert(0, str(ROOT))
from utils.files import save_json
from data.splits import independent_names
from evaluation.surface_metrics import load_surface, compare_surfaces
from utils.files import file_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    args = parser.parse_args()
    data = RUNTIME/'datasets/gso_independent_v1'
    split = json.loads((data/'split.json').read_text())
    names = independent_names(split, args.split)
    runs = RUNTIME/'runs'
    variants = {'PointDreamer': (runs/'independent_validation_baseline_v1', None),
        'UV residual': (runs/'archive/independent_validation_uv_residual_v1', 'uv_restored'),
        'UV residual + projection': (runs/'archive/independent_validation_uv_residual_v1', 'uv_projected'),
        'SPR': (runs/'independent_validation_spr_v1', 'spr'),
        'NKSR default': (runs/'independent_validation_nksr_v1', 'nksr'),
        'NKSR high detail': (runs/'independent_validation_nksr_detail1_v1', 'nksr')}
    if args.split == 'test':
        variants = {'PointDreamer': (runs/'independent_test_baseline_v1', None),
            'SPR': (runs/'independent_test_spr_v1', 'spr'),
            'NKSR high detail': (runs/'independent_test_nksr_detail1_v1', 'nksr'),
            'Native expanded UV + projection': (runs/'independent_test_uv_input_frame_expanded_v1', 'uv_projected'),
            'Native expanded UV + geometry refinement': (runs/'independent_test_uv_input_frame_expanded_refined_geometry_v1', 'uv_refined')}
        baseline = variants['PointDreamer'][0]
        baseline_hash = hashlib.sha256((baseline/'protocol.json').read_bytes()).hexdigest()
        assert json.loads((baseline/'complete.json').read_text())['objects'] == len(names)
    for run, mode in variants.values():
        source_protocol = json.loads((run/'protocol.json').read_text())
        assert source_protocol['objects'] == names
        if args.split == 'test':
            assert source_protocol['split'] == 'test'
            if mode is not None:
                assert Path(source_protocol['baseline']).resolve() == baseline.resolve()
                assert source_protocol['baseline_protocol_sha256'] == baseline_hash
            for name in names:
                folder = run/'meshes'/name if mode is None else run/'30k'/name/mode
                complete = json.loads((folder/'complete.json').read_text())
                assert complete['object'] == name and complete['GT_in_inference'] is False
                if mode is not None:
                    assert complete.get('mode', complete.get('method')) == mode
    protocol = {'objects': names, 'samples_per_direction': 100000, 'distance_threshold': .01,
        'normalization': 'each mesh centered/scaled by its own bbox, matching rendered scoring',
        'sampling': 'uniform triangle area; seed is first four little-endian SHA256 bytes of anchortex-surface-v1:object',
        'geometry': 'bidirectional mean sample-to-triangle distance, not point-sample Chamfer or a geometry oracle',
        'color': 'RGB MAE 0..255 at closest surface points; both directions; trusted fraction reported separately',
        'scope': 'GT-assisted evaluation on sixteen validation objects only; no change to inference',
        'variants': {k: [str(r), m] for k, (r, m) in variants.items()}}
    if args.split == 'test':
        protocol.update({'split': 'test', 'baseline_protocol_sha256': baseline_hash,
            'scope': 'GT-assisted evaluation on frozen 64-object final test; no training or model selection'})
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol: raise ValueError('Protocol mismatch')
    save_json(manifest, protocol)
    code = [Path(__file__), ROOT/'evaluation/surface_metrics.py', ROOT/'evaluation/metrics.py',
            ROOT/'utils/geometry.py', ROOT/'utils/files.py']
    rows = []
    for name in names:
        gt_path = data/f'{args.split}_meshes'/name/'meshes/model.obj'
        predictions = {}
        sources = code + list(p for p in gt_path.parent.rglob('*') if p.is_file())
        for label, (run, mode) in variants.items():
            folder = run/'meshes'/name if mode is None else run/'30k'/name/mode
            assert (folder/'complete.json').is_file()
            path = folder/'models'/('model_normalized.ply' if label in ('SPR', 'NKSR default', 'NKSR high detail') else 'model_normalized.obj')
            predictions[label] = path
            sources += [p for p in path.parent.rglob('*') if p.is_file()] + [run/'protocol.json']
        fingerprint = file_fingerprint(sources)
        cache = args.out/f'{name}.json'
        if cache.exists() and (stored := json.loads(cache.read_text()))['fingerprint'] == fingerprint:
            rows.extend(stored['rows']); print('CACHED', name, flush=True); continue
        gt = load_surface(gt_path)
        seed = int.from_bytes(hashlib.sha256(('anchortex-surface-v1:'+name).encode()).digest()[:4], 'little')
        current = []
        for label, path in predictions.items():
            metrics = compare_surfaces(gt, load_surface(path), count=100000, seed=seed)
            current.append({'object': name, 'method': label, **metrics})
            print(name, label, json.dumps(metrics), flush=True)
        temporary = cache.with_suffix('.tmp')
        save_json(temporary, {'fingerprint': fingerprint, 'seed': seed, 'rows': current})
        temporary.replace(cache)
        rows.extend(current)
    assert len(rows) == len(names)*len(variants)
    keys = [k for k in rows[0] if k not in ('object', 'method')]
    summary = {}
    reference = {r['object']: r for r in rows if r['method'] == 'PointDreamer'}
    indices = np.random.default_rng(417).integers(len(names), size=(10000, len(names)))
    for label in variants:
        chosen = [r for r in rows if r['method'] == label]
        means = {k: float(np.mean([r[k] for r in chosen if r[k] is not None])) if any(r[k] is not None for r in chosen) else None for k in keys}
        intervals = {}
        for key in ('gt_to_pred_color_mae_255', 'symmetric_surface_distance'):
            deltas = np.array([r[key]-reference[r['object']][key] for r in chosen])
            intervals[key] = np.quantile(deltas[indices].mean(1), [.025, .975]).tolist()
        summary[label] = {'mean': means, 'defined_objects': {k: sum(r[k] is not None for r in chosen) for k in keys},
                          'paired_delta_vs_pd_95pct_object_bootstrap_ci': intervals}
    save_json(args.out/'summary.json', {'protocol': protocol, 'summary': summary, 'per_object': rows})
    print('COMPLETE', json.dumps(summary), flush=True)


if __name__ == '__main__': main()
