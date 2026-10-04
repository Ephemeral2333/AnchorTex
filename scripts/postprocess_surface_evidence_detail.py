#!/usr/bin/env python3
"""CPU-only visual reports for the fixed-budget L/F/E surface-evidence study.

--methods is cumulative: L, then L F, then L F E. Every requested method must
already have all nine frozen validation outputs. Earlier successful CPU imports
are reused; each invocation requires a fresh --out directory under the new root.
No training, polling, retries, checkpoint selection, or writes to old references.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from summarize_surface_detail_broad import CACHE, PROTOCOL, VIEWS, dump, read, sha, summarize_step
from postprocess_surface_detail_broad_stage import validate_inputs

NEW_METHODS = ('L', 'F', 'E')
REFERENCES = ('M0', 'MQ', 'MB')
REFERENCE_ROOT = ROOT / 'output/12_surface_detail_v1/broad_architecture_v1'
PIPELINE = 'surface_evidence_detail_v1'
FROZEN_TOOLS = (
    'summarize_surface_detail_broad.py',
    'validate_surface_detail_broad_blender.py',
    'package_surface_detail_broad_models.py',
    'evaluate_surface_detail_native_rois.py',
    'postprocess_surface_detail_broad_stage.py',
)


def local_output(path, root):
    """All writable result paths must stay inside the new experiment root."""
    path = path.resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f'Output must be below the new experiment root: {path}')
    return path


def check_blender_qa(path, methods, args, protocol):
    qa = read(path)
    if not qa.get('passed') or qa.get('protocol_sha256') != sha(args.protocol):
        raise RuntimeError(f'Failed or different-protocol Blender QA: {path}')
    wanted = {(method, name) for method in methods for name in protocol['validation_objects']}
    found = set()
    for record in qa['records']:
        key = record['method'], record['object']
        if record['step'] != args.step or key not in wanted:
            continue
        if key in found or not record.get('passed'):
            raise RuntimeError(f'Duplicate or failed Blender model: {path}: {key}')
        model = args.root / key[0] / f'step_{args.step:06d}' / key[1] / 'viewer_models/model_normalized.obj'
        if Path(record['standard_obj']).resolve() != model.resolve():
            raise RuntimeError(f'Blender QA points to a different model: {path}: {key}')
        if sha(model) != record['standard_obj_sha256'] or sha(model.with_suffix('.png')) != record['standard_texture_sha256']:
            raise RuntimeError(f'Model changed since Blender inspection: {model}')
        if not Path(record['import_and_render']['render']).is_file():
            raise FileNotFoundError(record['import_and_render']['render'])
        if args.step == 33000:
            frames = record.get('turntable_frames', [])
            if not record.get('true_24_frame_turntable_complete') or len(frames) != 24:
                raise RuntimeError(f'Missing real 24-frame turntable: {path}: {key}')
            if [frame['azimuth_degrees'] for frame in frames] != protocol['turntable']['azimuth_degrees']:
                raise RuntimeError(f'Turntable trajectory changed: {path}: {key}')
            for frame in frames:
                if not Path(frame['path']).is_file():
                    raise FileNotFoundError(frame['path'])
        found.add(key)
    if found != wanted:
        raise RuntimeError(f'Incomplete nine-object Blender QA: {path}: {sorted(wanted - found)}')


def previous_imports(args, protocol):
    """Only completed runs of this wrapper may supply reusable new-model QA."""
    imports, previous = {}, set()
    for marker in sorted(args.root.rglob('completed.json')):
        result = read(marker)
        if result.get('pipeline') != PIPELINE or result.get('step') != args.step:
            continue
        if not result.get('passed') or Path(result['root']).resolve() != args.root:
            continue
        if result.get('protocol_sha256') != sha(args.protocol):
            raise RuntimeError(f'Prior run used a different frozen protocol: {marker}')
        for method in result['new_methods']:
            if method not in NEW_METHODS:
                raise RuntimeError(f'Unexpected new method in completed record: {marker}')
            previous.add(method)
            path = Path(result['new_method_blender_qa'][method])
            check_blender_qa(path, [method], args, protocol)
            imports[method] = path
    if not previous <= set(args.methods):
        raise ValueError(f'--methods must include previous completed new groups: {sorted(previous)}')
    return imports


def preflight(args, protocol):
    if len(protocol['validation_objects']) != 9 or len(protocol['train_objects']) != 33 or protocol['views'] != VIEWS:
        raise RuntimeError('Expected the frozen 33-train / nine-validation / six-view protocol')
    if args.root == args.reference_root or args.root.is_relative_to(args.reference_root):
        raise ValueError('The new experiment root cannot be inside the old reference root')
    args.out = local_output(args.out, args.root)
    if args.out.exists():
        raise FileExistsError(f'--out must be fresh: {args.out}')
    for method in REFERENCES:
        if (args.root / method).resolve() != (args.reference_root / method).resolve():
            raise RuntimeError(f'Expected read-only old reference link: {args.root / method}')
    for method in args.methods:
        local_output(args.root / method, args.root)
    local_output(args.root / 'summary', args.root)
    local_output(args.root / 'reference_viewer_models', args.root)
    local_output(args.root / 'cloudcompare_models', args.root)
    fingerprints = validate_inputs(args.root, args.step, [*REFERENCES, *args.methods], protocol)
    for name in protocol['validation_objects']:
        run = args.unsharp_root / name
        qa_path = run / 'external_render_qa/qa.json'
        qa = read(qa_path)
        if not qa.get('passed') or qa.get('render_resolution') != 1024 or len(qa.get('views', [])) != 6:
            raise RuntimeError(f'Incomplete fixed unsharp control: {qa_path}')
        if {row['view'] for row in qa['views']} != set(VIEWS):
            raise RuntimeError(f'Wrong unsharp camera set: {qa_path}')
        fingerprints[str(qa_path)] = sha(qa_path)
        for relative in ['evaluation/metrics.json'] + [f'external_render_qa/view_{view:03d}_{kind}_1024.png' for view in VIEWS for kind in ('GT', 'baseline', 'restored')]:
            file = run / relative
            if not file.is_file():
                raise FileNotFoundError(file)
            fingerprints[str(file)] = sha(file)
    old_qa = [args.reference_root / 'viewer_qa' / f'{method}_step_{args.step:06d}' / 'blender_qa.json' for method in REFERENCES]
    for method, path in zip(REFERENCES, old_qa):
        check_blender_qa(path, [method], args, protocol)
        fingerprints[str(path)] = sha(path)
    reused = previous_imports(args, protocol)
    for path in reused.values():
        fingerprints[str(path)] = sha(path)
    if args.step == 33000 and set(args.methods) == set(NEW_METHODS):
        package = args.root / 'cloudcompare_models'
        if package.exists() or package.with_suffix('.zip').exists():
            raise FileExistsError(f'The final package may only be created once: {package}')
    return fingerprints, old_qa, reused


def process(args):
    protocol = read(args.protocol)
    fingerprints, old_qa, reused = preflight(args, protocol)
    shown = [*REFERENCES, *args.methods]
    pending = [method for method in NEW_METHODS if method not in args.methods]
    render = [method for method in args.methods if method not in reused]
    tools_before = {str(ROOT / 'scripts' / name): sha(ROOT / 'scripts' / name) for name in FROZEN_TOOLS}
    fingerprints[str(args.protocol)] = sha(args.protocol)
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = {'pipeline': PIPELINE, 'root': str(args.root), 'step': args.step,
              'new_methods': args.methods, 'shown_methods': shown, 'pending_methods': pending,
              'validation_objects': protocol['validation_objects'], 'device': 'CPU', 'threads': 2,
              'started_at_utc': datetime.now(timezone.utc).isoformat(), 'passed': False,
              'protocol_sha256': sha(args.protocol), 'script_sha256': sha(__file__),
              'frozen_tool_sha256': tools_before, 'input_fingerprints': fingerprints,
              'reused_new_imports': {method: str(path) for method, path in reused.items()}, 'tasks': []}
    manifest = args.out / 'postprocess_manifest.json'
    dump(manifest, status)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}

    def task(name, *, command=None, callback=None):
        log = args.out / f'{name}.log'
        entry = {'task': name, 'command': command, 'log': str(log), 'returncode': None}
        status['tasks'].append(entry)
        begin = time.perf_counter()
        print(f'EVIDENCE_CPU_START step={args.step} task={name} methods={",".join(shown)} threads=2', flush=True)
        try:
            with log.open('x') as stream:
                if command is not None:
                    stream.write('COMMAND ' + json.dumps(command) + '\n'); stream.flush()
                    code = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
                    if code:
                        entry['returncode'] = code
                        raise RuntimeError(f'{name} returned {code}; inspect {log}; no automatic retry')
                else:
                    with redirect_stdout(stream), redirect_stderr(stream):
                        callback()
            entry['returncode'] = 0
        except BaseException:
            if entry['returncode'] is None:
                entry['returncode'] = 1
            with log.open('a') as stream:
                stream.write(traceback.format_exc())
            raise
        finally:
            entry['elapsed_seconds'] = time.perf_counter() - begin
            dump(manifest, status)
        print(f'EVIDENCE_CPU_DONE step={args.step} task={name}', flush=True)

    try:
        if render:
            viewer = args.out / 'viewer_qa'
            command = [str(args.blender), '-b', '--python', str(ROOT / 'scripts/validate_surface_detail_broad_blender.py'), '--',
                       '--root', str(args.root), '--steps', str(args.step), '--variants', *render,
                       '--protocol', str(args.protocol), '--threads', '2', '--out', str(viewer)]
            if args.step == 33000:
                command.append('--turntable')
            task('blender', command=command)
            fresh_qa = viewer / 'blender_qa.json'
            check_blender_qa(fresh_qa, render, args, protocol)
            reused.update({method: fresh_qa for method in render})
        blender_qa = list(dict.fromkeys([*old_qa, *reused.values()]))
        native = args.out / 'native_roi_diagnostic'
        summary = args.root / 'summary' / f'step_{args.step:06d}'
        shared = dict(root=args.root, protocol=args.protocol, cache=args.cache, methods=shown,
                      unsharp_root=args.unsharp_root, allow_incomplete=False)

        def native_diagnostic():
            import torch
            import lpips
            from evaluate_surface_detail_native_rois import run_step
            torch.set_num_threads(2)
            torch.set_num_interop_threads(2)
            model = lpips.LPIPS(net='vgg').cpu().eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            run_step(argparse.Namespace(**shared, out=native), protocol, model, args.step)

        task('native_roi', callback=native_diagnostic)
        task('summary', callback=lambda: summarize_step(argparse.Namespace(**shared, no_images=False,
             pending_methods=pending, blender_qa=blender_qa), protocol, args.step))
        if read(summary / 'candidate_selection.json').get('performed'):
            raise RuntimeError('Unexpected legacy candidate selection in fixed-budget L/F/E study')
        visual = read(summary / 'standard_obj_visual_qa.json')
        if not visual.get('all_standard_imports_present') or visual['completed_models'] != 9 * len(shown):
            raise RuntimeError('Summary is missing standard OBJ imports')
        if args.step == 33000 and visual['complete_turntables'] != 9 * len(shown):
            raise RuntimeError('Summary is missing actual 24-frame turntables')
        scope = {'study': PIPELINE, 'new_methods': args.methods, 'reference_methods': list(REFERENCES),
                 'pending_methods': pending, 'primary_budget': 33000, 'candidate_selection_enabled': False,
                 'native_roi_root': str(native), 'blender_qa_files': [str(path) for path in blender_qa]}
        dump(summary / 'surface_evidence_scope.json', scope)
        readme = summary / 'README.md'
        explanation = ('表面证据约束实验：L 为原生高频监督，F 增加固定频段/色度约束，E 再增加输入证据调制。'
                       '旧 MB 为同骨干训练目标对照，M0/MQ 与固定锐化另作实用参照。'
                       '本轮固定 33k 完成，不执行旧四组晋级或自动追加训练。\n\n')
        readme.write_text(explanation + readme.read_text().replace('不作四组结论', '其余新组尚未完成'))
        shutil.copytree(summary, args.out / 'summary_snapshot')
        if any(sha(path) != digest for path, digest in {**fingerprints, **tools_before}.items()):
            raise RuntimeError('A frozen tool, protocol, or evaluation input changed during CPU processing')
        package = None
        if args.step == 33000 and not pending:
            package = args.root / 'cloudcompare_models'
            task('package', command=[str(args.python), str(ROOT / 'scripts/package_surface_detail_broad_models.py'),
                 '--root', str(args.root), '--steps', str(args.step), '--methods', *shown,
                 '--protocol', str(args.protocol), '--blender-qa', *map(str, blender_qa),
                 '--include-baseline', '--out', str(package)])
            qa = read(package / 'manifest_and_qa.json')
            if not qa.get('passed') or qa.get('models') != 63:
                raise RuntimeError('Expected 63 packaged models: input + six methods, all nine objects')
        if any(sha(path) != digest for path, digest in {**fingerprints, **tools_before}.items()):
            raise RuntimeError('A frozen input/tool changed while creating the package')
        status.update({'passed': True, 'input_files_unchanged': True, 'frozen_tools_unchanged': True,
                       'elapsed_seconds': time.perf_counter() - started, **scope})
        dump(manifest, status)
        completed = {'pipeline': PIPELINE, 'passed': True, 'root': str(args.root), 'step': args.step,
                     'new_methods': args.methods, 'methods': shown, 'pending_methods': pending,
                     'protocol_sha256': sha(args.protocol), 'new_method_blender_qa': {method: str(reused[method]) for method in args.methods},
                     'blender_qa_files': [str(path) for path in blender_qa], 'native_roi_root': str(native),
                     'summary_root': str(summary), 'summary_snapshot': str(args.out / 'summary_snapshot'),
                     'package_root': str(package) if package else None, 'manifest': str(manifest)}
        dump(args.out / 'completed.json', completed)
        print(json.dumps(completed), flush=True)
    except BaseException as error:
        status.update({'failure': str(error), 'traceback': traceback.format_exc(),
                       'elapsed_seconds': time.perf_counter() - started})
        dump(manifest, status)
        dump(args.out / 'FAILED.json', {'passed': False, 'failure': str(error), 'manifest': str(manifest)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--step', type=int, choices=[16500, 33000], required=True)
    parser.add_argument('--methods', nargs='+', choices=NEW_METHODS, required=True, help='Cumulative completed new groups: L, then L F, then L F E')
    parser.add_argument('--out', type=Path, required=True, help='Fresh log/QA directory below --root')
    parser.add_argument('--reference-root', type=Path, default=REFERENCE_ROOT)
    parser.add_argument('--protocol', type=Path, default=PROTOCOL)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--unsharp-root', type=Path)
    parser.add_argument('--python', type=Path, default=Path('/home/liyh/anaconda3/envs/pointdreamer/bin/python'))
    parser.add_argument('--blender', type=Path, default=Path('/usr/local/bin/blender'))
    args = parser.parse_args()
    if len(args.methods) != len(set(args.methods)):
        parser.error('Duplicate methods are prohibited')
    args.methods = [method for method in NEW_METHODS if method in args.methods]
    args.root, args.out = args.root.resolve(), args.out.resolve()
    args.reference_root = args.reference_root.resolve()
    args.protocol, args.cache = args.protocol.resolve(), args.cache.resolve()
    args.unsharp_root = args.unsharp_root.resolve() if args.unsharp_root else args.reference_root / 'controls/unsharp'
    if not args.root.is_dir():
        parser.error('--root must already exist with old-reference links and completed new evaluations')
    if args.root == args.reference_root or args.root.is_relative_to(args.reference_root):
        parser.error('--root must be separate from the old reference root')
    # Prevent concurrent CPU reports from overwriting each other's cumulative summary.
    lock = local_output(args.root / '.surface_evidence_cpu.lock', args.root)
    with lock.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another CPU postprocess is running for this new experiment root')
        process(args)


if __name__ == '__main__':
    main()
