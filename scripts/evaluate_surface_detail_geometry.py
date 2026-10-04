#!/usr/bin/env python3
"""G: input-only geometry patch selection using each object's fixed final J model.

No optimizer is constructed and no weights are updated. The sole inference
strategy override is legacy -> geometry patch selection. Evaluation labels can
only be loaded after both the atlas and exported mesh texture already exist.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

OBJECTS = ['Crosley_Alarm_Clock_Vintage_Metal', 'Tag_Dishtowel_Basket_Weave_Red_18_x_26', 'Threshold_Porcelain_Teapot_White', 'Sushi_Mat']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


@contextlib.contextmanager
def evaluation_label_guard(out):
    """Audit every torch label-cache load, including the inherited data loader."""
    original = torch.load
    audit = {'pre_export_label_loads': 0, 'post_export_label_paths': [], 'atlas_hash_before_evaluation': None}
    atlas_path = out / 'restored_atlas.png'
    mesh_texture = out / 'models/model_normalized.png'

    def guarded(file, *args, **kwargs):
        name = os.fspath(file) if isinstance(file, (str, bytes, os.PathLike)) else getattr(file, 'name', '')
        if isinstance(name, bytes):
            name = os.fsdecode(name)
        parts = Path(name).parts if name else ()
        if 'labels_train' in parts or 'labels_eval' in parts:
            if not atlas_path.exists() or not mesh_texture.exists():
                audit['pre_export_label_loads'] += 1
                raise RuntimeError(f'Evaluation labels requested before input-only mesh export: {name}')
            if audit['atlas_hash_before_evaluation'] is None:
                audit['atlas_hash_before_evaluation'] = sha(atlas_path)
            audit['post_export_label_paths'].append(str(name))
        return original(file, *args, **kwargs)

    torch.load = guarded
    try:
        yield audit
    finally:
        torch.load = original


def completed_j(study_root, name):
    run = study_root / 'J' / name
    config = json.loads((run / 'resolved_run.json').read_text())
    checkpoint = run / 'checkpoint_latest.pt'
    if not (run / 'runtime.json').exists():
        raise RuntimeError(f'J training/evaluation has not finished: {run}')
    frozen_manifest = study_root / 'provenance/source_hashes.json'
    frozen_hashes = json.loads(frozen_manifest.read_text())
    execution_hashes = {k: v for k, v in frozen_hashes.items() if k.endswith('.py')}
    execution_hashes.update(config.get('source_hashes', {}))
    config['source_hashes'] = execution_hashes
    config['frozen_source_manifest'] = str(frozen_manifest)
    for relative, expected in execution_hashes.items():
        path = Path(relative)
        path = path if path.is_absolute() else ROOT / path
        if sha(path) != expected:
            raise RuntimeError(f'Frozen J dependency changed: {path}')
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if ck['step'] != config['steps'] or ck['step'] != 2000:
        raise RuntimeError(f'G requires the preregistered final 2000-step J checkpoint: {checkpoint}')
    if ck['training_objects'] != [name] or config['train_objects'] != [name]:
        raise RuntimeError('G requires the matching per-object J checkpoint')
    if config['fusion'] != 'joint' or config['overlap_weight'] != 0 or config['patch_selection'] != 'legacy':
        raise RuntimeError('Source must be J: joint fusion, no overlap loss, legacy patch selection')
    if ck.get('config', {}).get('patch_selection') != 'legacy':
        raise RuntimeError('Checkpoint training selection is not legacy')
    return run, config, checkpoint, ck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', type=Path, default=ROOT / 'output/12_surface_detail_v1/p0_joint_v1')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--objects', nargs='+', default=OBJECTS)
    parser.add_argument('--prepare-only', action='store_true', help='Check final checkpoints and planned overrides without using a GPU')
    args = parser.parse_args()
    args.out = args.out or args.study_root / 'G'
    for variant in ('S', 'J', 'O'):
        for name in args.objects:
            if not (args.study_root / variant / name / 'runtime.json').exists():
                raise RuntimeError(f'Wait until the main S/J/O training completes: {variant}/{name}')
    torch.set_num_threads(4)
    if args.prepare_only:
        for name in args.objects:
            _, config, path, ck = completed_j(args.study_root, name)
            print(json.dumps({'object': name, 'checkpoint': str(path), 'step': ck['step'], 'training_selection': config['patch_selection'], 'inference_selection': 'geometry', 'training_updates': 0}), flush=True)
            del ck
        return
    from models.surface_detail.restorer import SurfaceDetailRestorer
    from train_surface_detail_study import evaluate_one
    import lpips
    loss_fn = lpips.LPIPS(net='vgg').cuda().eval()
    for parameter in loss_fn.parameters():
        parameter.requires_grad_(False)
    args.out.mkdir(parents=True, exist_ok=True)
    completed = []
    for name in args.objects:
        destination = args.out / name
        if destination.exists():
            raise RuntimeError(f'Refusing to overwrite G output: {destination}')
        source_run, training_config, checkpoint_path, ck = completed_j(args.study_root, name)
        checkpoint_hash = sha(checkpoint_path)
        config = dict(training_config)
        config.update(dataset=Path(config['dataset']), out=destination, resume=checkpoint_path,
                      inference_only=True, patch_selection='geometry', training_updates_in_this_run=0,
                      fixed_j_checkpoint_path=str(checkpoint_path.resolve()), fixed_j_checkpoint_sha256=checkpoint_hash,
                      checkpoint_training_patch_selection='legacy', inference_strategy_override={'patch_selection': {'training': 'legacy', 'inference': 'geometry'}},
                      no_finetuning=True, evaluation_wrapper_sha256=sha(__file__))
        eval_args = SimpleNamespace(**config)
        model = SurfaceDetailRestorer(**ck['model_config']).cuda().eval()
        model.load_state_dict(ck['model'])
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        del ck
        started = time.perf_counter()
        with evaluation_label_guard(destination) as audit:
            metrics = evaluate_one(name, model, loss_fn, eval_args, [name], destination)
        audit.update(atlas_hash_after_evaluation=sha(destination / 'restored_atlas.png'),
                     checkpoint_hash_before=checkpoint_hash, checkpoint_hash_after=sha(checkpoint_path),
                     frozen_model_parameters=all(not parameter.requires_grad for parameter in model.parameters()),
                     training_updates=0)
        audit['passed'] = (audit['pre_export_label_loads'] == 0
                           and audit['atlas_hash_before_evaluation'] == audit['atlas_hash_after_evaluation']
                           and audit['checkpoint_hash_before'] == audit['checkpoint_hash_after']
                           and audit['frozen_model_parameters'])
        if not audit['passed']:
            raise RuntimeError(f'G fixed-checkpoint/label-isolation audit failed for {name}')
        write_json(destination / 'fixed_checkpoint_audit.json', audit)
        record = {'object': name, 'variant': 'G', 'source_variant': 'J', 'source_run': str(source_run),
                  'checkpoint': str(checkpoint_path), 'checkpoint_sha256': checkpoint_hash,
                  'override': {'patch_selection': 'geometry'}, 'training_updates': 0,
                  'inference_and_evaluation_seconds': time.perf_counter() - started,
                  'diagnostic': 'per_object_supervised_checkpoint_input_only_inference_override',
                  'metrics': metrics, 'audit_passed': audit['passed']}
        write_json(destination / 'geometry_inference.json', record)
        completed.append(record)
        write_json(args.out / 'execution.json', {'variant': 'G', 'runs': completed, 'selection': 'fixed J checkpoint; no result-driven checkpoint choice'})
        print(json.dumps({'object': name, 'coverage': metrics['atlas_valid_coverage'], 'audit_passed': audit['passed'], 'seconds': record['inference_and_evaluation_seconds']}), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
