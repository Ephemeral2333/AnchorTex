#!/usr/bin/env python3
"""Postprocess one COMPLETE broad-study stage with CPU tools, no waiting/training.

All requested variants must already have complete nine-object native render QA.
Creates a fresh log/output directory; failures stop immediately, with no retries.
The standard-import check, real turntables, native-ROI diagnostics and aggregate
report run sequentially so CPU/memory load is bounded during later GPU training.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from summarize_surface_detail_broad import read, sha, dump, PROTOCOL, METHODS, VIEWS


def validate_inputs(root, step, methods, protocol):
    names = protocol['validation_objects']
    train = set(protocol['train_objects'])
    fingerprints = {}
    for method in methods:
        folder = root / method / f'step_{step:06d}'
        stagepath = folder / 'resolved_run.json'
        summarypath = folder / 'summary.json'
        stage, summary = read(stagepath), read(summarypath)
        if stage.get('checkpoint_step') != step or summary.get('checkpoint_step') != step:
            raise RuntimeError(f'Wrong stage: {folder}')
        if stage.get('gradient_updates') != 0 or summary.get('gradient_updates') != 0 or stage.get('optimizer_created') is not False:
            raise RuntimeError(f'Not a frozen evaluation: {folder}')
        if set(stage.get('training_objects', [])) != train:
            raise RuntimeError(f'Training cohort changed: {folder}')
        if not (set(names) <= set(stage.get('evaluation_objects', [])) <= set(names) | train):
            raise RuntimeError(f'Unexpected evaluation objects: {folder}')
        if stage['checkpoint_sha256'] != summary['checkpoint_sha256'] or sha(stage['checkpoint']) != stage['checkpoint_sha256']:
            raise RuntimeError(f'Checkpoint fingerprint mismatch: {folder}')
        fingerprints[str(stagepath)] = sha(stagepath)
        fingerprints[str(summarypath)] = sha(summarypath)
        for name in names:
            run = folder / name
            qpath = run / 'external_render_qa/qa.json'
            q = read(qpath)
            if not q.get('passed') or q.get('render_resolution') != 1024 or len(q.get('views', [])) != 6:
                raise RuntimeError(f'Incomplete native OBJ QA: {qpath}')
            frozen = {r['view']: r for r in protocol['objects'][name]['views']}
            if {r['view'] for r in q['views']} != set(VIEWS):
                raise RuntimeError(f'Wrong camera set: {qpath}')
            for row in q['views']:
                for field in ['foreground_box', 'detail_box']:
                    if row[field] != frozen[row['view']][field]:
                        raise RuntimeError(f'Frozen ROI differs: {qpath}')
                for kind in ['GT', 'baseline', 'restored']:
                    image = run / 'external_render_qa' / f'view_{row["view"]:03d}_{kind}_1024.png'
                    if not image.is_file():
                        raise FileNotFoundError(image)
            for relative in ['evaluation/metrics.json', 'viewer_models/viewer_export_qa.json', 'viewer_models/model_normalized.obj', 'viewer_models/model_normalized.mtl', 'viewer_models/model_normalized.png']:
                file = run / relative
                if not file.is_file():
                    raise FileNotFoundError(file)
                fingerprints[str(file)] = sha(file)
            export = read(run / 'viewer_models/viewer_export_qa.json')
            if not export.get('passed') or export.get('uv_convention') != 'standard_obj_v_up':
                raise RuntimeError(f'Standard export QA failed: {run}')
            for ext in ['obj', 'mtl', 'png']:
                file = run / 'viewer_models' / f'model_normalized.{ext}'
                if fingerprints[str(file)] != export['export_sha256'][file.name]:
                    raise RuntimeError(f'Standard export source changed: {file}')
            fingerprints[str(qpath)] = sha(qpath)
    return fingerprints


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--methods', nargs='+', choices=METHODS, required=True)
    p.add_argument('--out', type=Path, required=True, help='Fresh directory for logs and independent CPU results')
    p.add_argument('--protocol', type=Path, default=PROTOCOL)
    p.add_argument('--python', type=Path, default=Path('/home/liyh/anaconda3/envs/pointdreamer/bin/python'))
    p.add_argument('--blender', type=Path, default=Path('/usr/local/bin/blender'))
    p.add_argument('--unsharp-root', type=Path)
    args = p.parse_args()
    if len(args.methods) != len(set(args.methods)):
        p.error('Duplicate methods are prohibited')
    if args.step not in [33000, 66000]:
        p.error('Use final screening/confirmation stages33000 or66000')
    args.root, args.out = args.root.resolve(), args.out.resolve()
    if args.out.exists():
        p.error('--out must be fresh; completed/failed outputs are never overwritten')
    summary_dir = args.root / 'summary' / f'step_{args.step:06d}'
    if summary_dir.exists():
        p.error(f'Stage summary already exists; will not overwrite: {summary_dir}')
    protocol = read(args.protocol)
    # Fail before creating results if any requested method/object is incomplete.
    fingerprints = validate_inputs(args.root, args.step, args.methods, protocol)
    unsharp = args.unsharp_root.resolve() if args.unsharp_root else args.root / 'controls/unsharp'
    for name in protocol['validation_objects']:
        if not (unsharp / name / 'external_render_qa/qa.json').is_file():
            raise FileNotFoundError(f'Missing fixed unsharp control: {unsharp / name}')
    args.out.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    status = {'started_at_utc': datetime.now(timezone.utc).isoformat(), 'step': args.step, 'methods': args.methods,
              'validation_objects': protocol['validation_objects'], 'device': 'CPU', 'threads': 2,
              'protocol_sha256': sha(args.protocol), 'script_sha256': sha(__file__),
              'input_fingerprints': fingerprints, 'tasks': [], 'passed': False}
    manifest = args.out / 'postprocess_manifest.json'
    dump(manifest, status)
    viewer = args.out / 'viewer_qa'
    native = args.out / 'native_roi_diagnostic'
    commands = [('blender', [str(args.blender), '-b', '--python', str(ROOT / 'scripts/validate_surface_detail_broad_blender.py'), '--',
                 '--root', str(args.root), '--steps', str(args.step), '--variants', *args.methods,
                 '--protocol', str(args.protocol), '--turntable', '--threads', '2', '--out', str(viewer)]),
                ('native_roi', [str(args.python), str(ROOT / 'scripts/evaluate_surface_detail_native_rois.py'),
                 '--root', str(args.root), '--steps', str(args.step), '--methods', *args.methods,
                 '--protocol', str(args.protocol), '--unsharp-root', str(unsharp), '--out', str(native)]),
                ('summary', [str(args.python), str(ROOT / 'scripts/summarize_surface_detail_broad.py'),
                 '--root', str(args.root), '--steps', str(args.step), '--methods', *args.methods,
                 '--protocol', str(args.protocol), '--unsharp-root', str(unsharp), '--blender-qa', str(viewer / 'blender_qa.json')])]
    try:
        for name, command in commands:
            log = args.out / f'{name}.log'
            print(f'CPU_POSTPROCESS_START step={args.step} task={name} methods={",".join(args.methods)} objects=9 threads=2', flush=True)
            start = time.perf_counter()
            with log.open('x') as stream:
                stream.write('COMMAND ' + json.dumps(command) + '\n'); stream.flush()
                result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            status['tasks'].append({'task': name, 'command': command, 'returncode': result.returncode,
                                    'elapsed_seconds': time.perf_counter() - start, 'log': str(log)})
            dump(manifest, status)
            if result.returncode:
                raise RuntimeError(f'{name} returned{result.returncode}; inspect {log}; no automatic retry')
            print(f'CPU_POSTPROCESS_DONE task={name}', flush=True)
        unchanged = all(sha(path) == digest for path, digest in fingerprints.items())
        if not unchanged:
            raise RuntimeError('A frozen evaluation/model input changed during CPU processing')
        status.update({'passed': True, 'input_files_unchanged': True, 'elapsed_seconds': time.perf_counter() - t,
                       'blender_qa': str(viewer / 'blender_qa.json'), 'native_roi_diagnostic': str(native), 'summary': str(summary_dir)})
        dump(manifest, status)
        dump(args.out / 'completed.json', {'passed': True, 'step': args.step, 'methods': args.methods,
             'blender_qa_files': [str((viewer / 'blender_qa.json').resolve())],
             'native_roi_root': str(native.resolve()), 'summary_root': str(summary_dir.resolve()),
             'manifest': str(manifest.resolve())})
        print(json.dumps({'passed': True, 'manifest': str(manifest), 'summary': str(summary_dir), 'elapsed_seconds': status['elapsed_seconds']}), flush=True)
    except BaseException as error:
        status.update({'failure': str(error), 'traceback': traceback.format_exc(), 'elapsed_seconds': time.perf_counter() - t})
        dump(manifest, status)
        raise


if __name__ == '__main__':
    main()
