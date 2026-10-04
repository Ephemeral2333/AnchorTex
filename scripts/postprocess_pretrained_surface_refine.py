#!/usr/bin/env python3
"""Evaluate and package the R00/R01/R10/R11 input-only atlas experiment.

No shared restoration network is trained here. New object directories contain
restored_atlas.pt ({'atlas': float32 CHW}), models/, viewer_models/, and truthful
optimization.json metadata. R00 is the unchanged 195 input; MB retains its old
33,000 shared-training-step provenance. Neither is relabeled as a 300-step model.

--phase evaluate computes float-atlas primary metrics and actual 1024 OBJ render
QA (the latter uses CUDA); --phase cpu creates CPU diagnostics, figures, Blender
turntables and the final package. --methods is the cumulative completed new set.
Use --phase metrics for CPU-only metric/interface checks without OBJ rasterizing.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
from summarize_surface_detail_broad import CACHE, PROTOCOL, VIEWS, METRICS, compare, csvfile, dump, make_grid, metric_values, read, sha
from train_surface_detail import masked_l1, perceptual_crop, rgb_image
from pointdreamer.surface_detail_sampling import sample_atlas
from pointdreamer.surface_detail_export import export_standard_viewer_mesh
from evaluate_surface_detail_native_rois import KEYS as NATIVE_KEYS, MIN_VALID_FRACTION, metrics as native_metrics, rgb_crop

NEW = ('R01', 'R10', 'R11')
ALL = ('R00', 'MB', *NEW)
OLD = ROOT / 'output/12_surface_detail_v1/broad_architecture_v1'
STUDY = 'pretrained_surface_refine_v1'
BASELINE_TOLERANCE = {'lpips': 5e-6, 'mae': 1e-6, 'psnr': 5e-4, 'point_mae': 1e-6}
CPU_ENGINEERING_TOLERANCE = {**BASELINE_TOLERANCE, 'lpips': 1e-4}
FROZEN = ['scripts/train_surface_detail.py', 'scripts/render_surface_detail_results.py',
          'scripts/summarize_surface_detail_broad.py', 'scripts/evaluate_surface_detail_native_rois.py',
          'scripts/validate_surface_detail_broad_blender.py', 'scripts/package_surface_detail_broad_models.py',
          'pointdreamer/surface_detail_sampling.py', 'pointdreamer/surface_detail_export.py']


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def output_path(path, root):
    resolved = path.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f'Writable output must remain below new root: {path}')
    return resolved


def run_path(args, method, name):
    if method == 'MB':
        return args.reference_root / 'MB/step_033000' / name
    step = 0 if method == 'R00' else args.step
    return args.root / method / f'step_{step:06d}' / name


def budget(method, step):
    return {'atlas_optimization_updates': step if method in NEW else 0,
            'shared_model_training_updates': 33000 if method == 'MB' else 0,
            'method_role': 'historical_supervised_reference' if method == 'MB' else 'unchanged_input' if method == 'R00' else 'input_only_per_object_atlas_optimization'}


def export_qa(run):
    qa = read(run / 'viewer_models/viewer_export_qa.json')
    if not qa.get('passed') or qa.get('uv_convention') != 'standard_obj_v_up':
        raise RuntimeError(f'Standard OBJ export has not passed: {run}')
    for ext in ('obj', 'mtl', 'png'):
        path = run / 'viewer_models' / f'model_normalized.{ext}'
        if sha(path) != qa['export_sha256'][path.name]:
            raise RuntimeError(f'Changed standard export: {path}')
    return qa


def validate_new_run(args, method, name):
    run = run_path(args, method, name)
    output_path(run, args.root)
    metadata = read(run / 'optimization.json')
    if not metadata.get('complete') or metadata.get('method') != method or metadata.get('object') != name:
        raise RuntimeError(f'Wrong optimization identity: {run}')
    if metadata.get('atlas_updates') != args.step:
        raise RuntimeError(f'Wrong per-object atlas budget: {run}')
    if metadata.get('shared_model_training') is not False or metadata.get('GT_used_for_optimization') is not False:
        raise RuntimeError(f'Expected explicit input-only, no shared-model training metadata: {run}')
    atlas_path = run / 'restored_atlas.pt'
    checks = {'float_atlas_sha256': atlas_path, 'final_atlas_sha256': run / 'models/model_normalized.png',
              'initial_atlas_sha256': run / 'baseline_atlas.png', 'config_sha256': args.root / 'protocol.json',
              'observations_sha256': args.root / 'shared' / name / 'observations.pt'}
    for field, path in checks.items():
        if metadata.get(field) != sha(path):
            raise RuntimeError(f'Optimization input/output fingerprint differs: {field}: {run}')
    if metadata.get('optimization_view_ids') != list(range(8)) or metadata.get('optimization_camera_distribution') != 'fibonacci_sphere8':
        raise RuntimeError(f'Expected the fixed eight optimization cameras: {run}')
    prior = metadata.get('prior_target_hashes', {})
    expected_prior = {f'view_{view:03d}.png' for view in range(8)} if method in ('R10', 'R11') else set()
    if set(prior) != expected_prior:
        raise RuntimeError(f'Wrong prior-target set for the factorial condition: {run}')
    for file, digest in prior.items():
        if sha(args.root / 'shared' / name / 'targets' / file) != digest:
            raise RuntimeError(f'Prior target changed after optimization: {run}: {file}')
    saved = load(atlas_path)
    atlas = saved['atlas'] if isinstance(saved, dict) else saved
    if not torch.is_tensor(atlas) or atlas.dtype != torch.float32 or tuple(atlas.shape) != (3, 2048, 2048) or not torch.isfinite(atlas).all():
        raise RuntimeError(f'Expected finite float32 CHW2048 atlas: {atlas_path}')
    with Image.open(run / 'models/model_normalized.png') as png:
        if png.size != (2048, 2048) or not np.array_equal(np.asarray(png.convert('RGB')), np.asarray(rgb_image(atlas))):
            raise RuntimeError(f'Exported PNG differs from the saved float atlas: {run}')
    manifest = read(args.cache / name / 'manifest.json')
    geometry = Path(manifest['input_fingerprints']['geometry']['path'])
    if sha(run / 'models/model_normalized.obj') != sha(geometry):
        raise RuntimeError(f'Fixed geometry/UV OBJ bytes changed: {run}')
    export_qa(run)
    if metadata.get('initial_atlas_sha256') != sha(run_path(args, 'MB', name) / 'external_render_qa/baseline_models/model_normalized.png'):
        raise RuntimeError(f'Atlas initialization differs from unchanged195: {run}')
    if metadata.get('prior_enabled') is not (method in ('R10', 'R11')) or metadata.get('observations_enabled') is not (method in ('R01', 'R11')):
        raise RuntimeError(f'Factorial condition flags disagree with method: {run}')
    for field in ('checkpoint_step', 'training_objects'):
        if field in metadata:
            raise RuntimeError(f'New optimization metadata must not impersonate a shared checkpoint: {field}')
    return metadata, atlas


def prepare_r00(args, names):
    """Copy the frozen 195 model, without fabricating an optimizer/checkpoint."""
    for name in names:
        run = run_path(args, 'R00', name)
        if run.exists():
            metadata = read(run / 'optimization.json')
            if metadata.get('method') != 'R00' or metadata.get('atlas_updates') != 0:
                raise RuntimeError(f'Existing R00 is not an unchanged input record: {run}')
            export_qa(run)
            continue
        output_path(run, args.root)
        source = run_path(args, 'MB', name) / 'external_render_qa/baseline_models'
        run.mkdir(parents=True, exist_ok=False)
        shutil.copytree(source, run / 'models')
        data = load(args.cache / name / 'input/object.pt')
        atlas = data['base_atlas'].float()
        if tuple(atlas.shape) != (3, 2048, 2048):
            raise RuntimeError('R00 must use the existing 2048 input atlas')
        with Image.open(run / 'models/model_normalized.png') as png:
            if not np.array_equal(np.asarray(png.convert('RGB')), np.asarray(rgb_image(atlas))):
                raise RuntimeError('Historical input PNG differs from cached float195')
        torch.save({'atlas': atlas}, run / 'restored_atlas.pt')
        shutil.copy2(run / 'models/model_normalized.png', run / 'baseline_atlas.png')
        export_standard_viewer_mesh(run / 'models', run / 'viewer_models')
        metadata = {'study': STUDY, 'method': 'R00', 'object': name, 'mode': 'unchanged_195_input',
                    'atlas_updates': 0, 'shared_model_training': False, 'GT_used_for_optimization': False,
                    'optimizer_created': False, 'optimization_view_ids': [], 'prior_target_hashes': {},
                    'source_models': str(source), 'restored_atlas_sha256': sha(run / 'restored_atlas.pt'),
                    'source_texture_sha256': sha(source / 'model_normalized.png')}
        dump(run / 'optimization.json', metadata)
        dump(run / 'resolved_run.json', metadata)


def point_correspondence(data, atlas_geometry):
    from scipy.spatial import cKDTree
    positions = atlas_geometry['position'].float().reshape(-1, 3).numpy()
    valid_ids = np.flatnonzero(atlas_geometry['valid'].numpy().reshape(-1) > 0)
    distance, nearest = cKDTree(positions[valid_ids]).query(data['points_xyz'].numpy(), workers=2)
    accepted = distance < .02
    return torch.from_numpy(valid_ids[nearest[accepted]]).long(), data['points_rgb'][accepted].float().T


def point_error(atlas, ids, colors):
    if not len(ids):
        return 0.0  # Historical convention; support count is reported separately.
    return float((atlas.reshape(3, -1)[:, ids.to(atlas.device)] - colors.to(atlas.device)).abs().mean())


def render_float(atlas, geometry, size=512):
    uv = geometry['uv'].float().to(atlas.device)
    mask = geometry['mask'].float().to(atlas.device)
    native = sample_atlas(atlas, uv[None], mask[None], background=(1, 1, 1), wrap_uv=True)
    return F.interpolate(native, size=(size, size), mode='area')[0]


def view_metrics(base, prediction, geometry, label, lpips_model, eligible):
    mask = F.interpolate(geometry['mask'].float()[None], size=(512, 512), mode='nearest')[0].to(base.device)
    target = F.interpolate(label['target'].float()[None], size=(512, 512), mode='area')[0].to(base.device)
    valid = F.interpolate(label['valid'].float()[None], size=(512, 512), mode='nearest')[0].to(base.device) * mask
    row = {'geometry_qa_accepted': bool(label['accepted']), 'metric_eligible': eligible,
           'metric_exclusion_reason': None if eligible else 'Frozen input geometry QA rejected camera; still displayed'}
    for kind, image in [('baseline', base), ('restored', prediction)]:
        row[kind + '_mae'] = float(masked_l1(image, target, valid))
        row[kind + '_lpips_crop'] = float(perceptual_crop(lpips_model, image, target, valid))
        mse = ((image - target).square() * valid).sum() / (valid.sum() * 3).clamp_min(1)
        row[kind + '_psnr'] = float(-10 * torch.log10(mse.clamp_min(1e-10)))
    return row


def lpips_model(device='cpu'):
    import lpips
    model = lpips.LPIPS(net='vgg').to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


@torch.no_grad()
def evaluate_primary(args, protocol, names):
    model = lpips_model(args.device)
    tolerance = BASELINE_TOLERANCE if args.device == 'cuda' else CPU_ENGINEERING_TOLERANCE
    for name in names:
        data = load(args.cache / name / 'input/object.pt')
        base = data['base_atlas'].float().to(args.device)
        source_cameras = data['source_camera_matrix'].float()
        geometry_atlas = load(args.cache / name / 'geometry_cache/atlas.pt')
        point_ids, point_colors = point_correspondence(data, geometry_atlas)
        baseline_point = point_error(base, point_ids, point_colors)
        del geometry_atlas, data
        atlases, metrics = {}, {}; camera_matches = []
        for method in ('R00', *args.methods):
            run = run_path(args, method, name)
            if (run / 'evaluation/metrics.json').exists():
                existing = read(run / 'evaluation/metrics.json')
                if existing.get('float_atlas_sha256') != sha(run / 'restored_atlas.pt'):
                    raise RuntimeError(f'Existing evaluation atlas fingerprint differs: {run}')
                continue
            metadata = read(run / 'optimization.json')
            atlas = base if method == 'R00' else validate_new_run(args, method, name)[1].to(args.device)
            atlases[method] = atlas
            metrics[method] = {'study': STUDY, 'method': method, 'object': name,
                'diagnostic': 'input_only_atlas_optimization_GT_evaluation', **budget(method, args.step),
                'static_atlas_saved_before_labels_loaded': True, 'GT_used_for_optimization': False,
                'GT_labels_used_for_metrics': True, 'evaluation_optimizer_created': False,
                'evaluation_gradient_updates': 0, 'views': [], 'point_mae_baseline': baseline_point,
                'point_mae_restored': point_error(atlas, point_ids, point_colors),
                'point_support_count': len(point_ids), 'point_distance_threshold': .02,
                'point_metric_note': 'Historical nearest valid atlas-texel correspondence; same observed points, not held-out measurement error',
                'float_atlas_sha256': sha(run / 'restored_atlas.pt'), 'optimization_metadata_sha256': sha(run / 'optimization.json'),
                'optimization_camera_metadata': {key: metadata[key] for key in ('optimization_view_ids', 'optimization_camera_matrices', 'optimization_camera_file', 'optimization_camera_sha256') if key in metadata},
                'evaluation_camera_family': 'original self_defined 20-camera setup',
                'optimization_evaluation_camera_overlap': 'Exact matrix comparison recorded below; this does not establish an independent object test',
                'primary_render_size': 512, 'primary_atlas_precision': 'float32 before PNG quantization',
                'device': args.device, 'baseline_reference_match_tolerances': tolerance,
                'primary_comparison_scope': 'historical_CUDA_backend_matched' if args.device == 'cuda' else 'CPU_engineering_diagnostic_not_formal_comparison',
                'evaluation_source_sha256': sha(__file__)}
        if not metrics:
            continue
        for view in VIEWS:
            geometry = load(args.cache / name / f'geometry_cache/view_{view:03d}.pt')
            differences = (source_cameras - geometry['camera_matrix'].float()[None]).abs().flatten(1).amax(1)
            camera_matches.append({'evaluation_view': view, 'nearest_source_view': int(differences.argmin()),
                                   'minimum_matrix_max_absolute_error': float(differences.min()),
                                   'exact_matching_source_views_tolerance_1e_minus5': torch.where(differences <= 1e-5)[0].tolist()})
            label = load(args.cache / name / f'labels_eval/view_{view:03d}.pt')
            frozen = next(row for row in protocol['objects'][name]['views'] if row['view'] == view)
            if bool(label['accepted']) != frozen['metric_eligible']:
                raise RuntimeError('Evaluation view eligibility changed after freeze')
            b = render_float(base, geometry)
            for method, atlas in atlases.items():
                p = b if method == 'R00' else render_float(atlas.clamp(0, 1), geometry)
                row = view_metrics(b, p, geometry, label, model, frozen['metric_eligible'])
                row.update(view=view, role='evaluation_after_input_only_optimization', camera_role='fixed_evaluation_camera')
                metrics[method]['views'].append(row)
            del geometry, label
        old = read(run_path(args, 'MB', name) / 'evaluation/metrics.json')
        reference = metric_values(old, 'baseline', protocol['objects'][name]['views'])
        for method, result in metrics.items():
            value = metric_values(result, 'baseline', protocol['objects'][name]['views'])
            difference = {key: value[key] - reference[key] for key in METRICS}
            if any(abs(difference[key]) > tolerance[key] for key in METRICS):
                raise RuntimeError(f'Primary baseline no longer matches historical protocol: {name}: {difference}')
            result['baseline_vs_historical_MB_delta'] = difference
            result['optimization_vs_evaluation_camera_matrix_comparison'] = camera_matches if method != 'R00' else []
            result['optimization_camera_matrix_source'] = 'input/object.pt source_camera_matrix; optimizer uses matching Fibonacci views'
            destination = run_path(args, method, name) / 'evaluation'
            destination.mkdir(exist_ok=False)
            dump(destination / 'metrics.json', result)
        print(json.dumps({'primary_evaluated': name, 'methods': list(metrics), 'device': args.device}), flush=True)


@torch.no_grad()
def render_actual_obj(args, protocol, method, name):
    """Original native renderer and cache parity check, with truthful new roles."""
    import nvdiffrast.torch as dr
    from utils.camera_utils import create_cameras, render_textured_mesh
    from render_surface_detail_results import image, panel, rgb_tensor
    run = run_path(args, method, name)
    out = run / 'external_render_qa'
    if out.exists():
        qa = read(out / 'qa.json')
        if not qa.get('passed') or qa.get('restored_texture_sha256') != sha(run / 'models/model_normalized.png'):
            raise RuntimeError(f'Existing native render QA is incomplete or changed: {out}')
        return
    out.mkdir(exist_ok=False)
    baseline_dir = out / 'baseline_models'
    baseline_dir.mkdir()
    for ext in ('obj', 'mtl'):
        shutil.copy2(run / 'models' / f'model_normalized.{ext}', baseline_dir / f'model_normalized.{ext}')
    shutil.copy2(run_path(args, 'R00', name) / 'models/model_normalized.png', baseline_dir / 'model_normalized.png')
    device = torch.device('cuda')
    ctx = dr.RasterizeCudaContext(device=device)
    cameras, _, _, _ = create_cameras(20, 1.6, 1024, 'self_defined', device)
    outputs = {}
    for kind, mesh in [('baseline', baseline_dir / 'model_normalized.obj'), ('restored', run / 'models/model_normalized.obj')]:
        outputs[kind] = render_textured_mesh(str(mesh), [cameras[v] for v in VIEWS], device, str(out / kind), ctx,
                                           save=False, normalize_mesh=False, texture_flip_v=True).cpu()
    textures = {'baseline': rgb_tensor(baseline_dir / 'model_normalized.png'), 'restored': rgb_tensor(run / 'models/model_normalized.png')}
    source_mesh = Path(read(args.cache / name / 'manifest.json')['input_fingerprints']['geometry']['path'])
    qa = {'study': STUDY, 'object': name, 'method': method, 'diagnostic': 'input_only_atlas_optimization_GT_evaluation',
          **budget(method, args.step), 'render_resolution': 1024, 'qa_scope': 'legacy_kaolin_mesh_reload_vs_cached_sampling',
          'standard_viewer_compatibility_tested': False, 'normalize_mesh': False, 'texture_flip_v': True, 'wrap_uv': True,
          'exported_obj_matches_original_bytes': sha(run / 'models/model_normalized.obj') == sha(source_mesh),
          'baseline_texture_sha256': sha(baseline_dir / 'model_normalized.png'),
          'restored_texture_sha256': sha(run / 'models/model_normalized.png'),
          'frozen_visual_protocol_sha256': sha(args.protocol), 'detail_selection': 'unchanged frozen input-only ROI',
          'GT_only_for_evaluation': True, 'camera_matrix_max_errors': {}, 'views': [], 'passed': False}
    display_rows = []
    for index, view in enumerate(VIEWS):
        geometry = load(args.cache / name / f'geometry_cache/view_{view:03d}.pt')
        error = float((cameras[view].view_projection_matrix()[0].cpu() - geometry['camera_matrix'].float()).abs().max())
        qa['camera_matrix_max_errors'][view] = error
        if error > 1e-5:
            raise RuntimeError('Native evaluation camera changed')
        frozen = next(row for row in protocol['objects'][name]['views'] if row['view'] == view)
        mask = geometry['mask'].float()
        row = {'view': view, 'role': 'fixed evaluation camera / input-only texture optimization',
               'foreground_box': frozen['foreground_box'], 'detail_box': frozen['detail_box'], 'metric_eligible': frozen['metric_eligible']}
        images = {}
        for kind in ('baseline', 'restored'):
            expected = sample_atlas(textures[kind], geometry['uv'][None], mask[None], background=(0, 0, 0), wrap_uv=True)[0]
            difference = (outputs[kind][index] - expected).abs()
            row[kind + '_external_vs_cached_max_error'] = float(difference.max())
            row[kind + '_external_vs_cached_mean_error'] = float((difference * mask).sum() / (mask.sum() * 3).clamp_min(1))
            if float(difference.max()) > 1e-5:
                raise RuntimeError(f'Actual OBJ/cached sampling mismatch: {method}/{name}/{view}')
            images[kind] = image(outputs[kind][index] * mask + 1 - mask)
            images[kind].save(out / f'view_{view:03d}_{kind}_1024.png')
            images[kind].crop(row['detail_box']).save(out / f'view_{view:03d}_{kind}_detail.png')
        labels = load(args.cache / name / f'labels_eval/view_{view:03d}.pt')
        target, valid = labels['target'].float(), labels['valid'].float()
        gt_mask = labels.get('gt_mask', mask).float()
        images['GT'] = image(target * gt_mask + 1 - gt_mask)
        images['GT'].save(out / f'view_{view:03d}_GT_1024.png')
        images['GT'].crop(row['detail_box']).save(out / f'view_{view:03d}_GT_detail.png')
        for kind in ('baseline', 'restored'):
            row[kind + '_native1024_valid_mae'] = float(masked_l1(outputs[kind][index], target, valid))
        qa['views'].append(row)
        display_rows.append(dict(row, images=images))
    if not qa['exported_obj_matches_original_bytes']:
        raise RuntimeError('Fixed native OBJ geometry bytes differ')
    qa['passed'] = True
    dump(out / 'qa.json', qa)
    title = f'{method}: input-only atlas optimization; GT used only for evaluation'
    panel(display_rows, out / 'comparison.png', title=title)
    panel(display_rows, out / 'detail_comparison.png', detail=True, title=title)
    print(json.dumps({'native_obj_rendered': name, 'method': method, 'views': 6, 'passed': True}), flush=True)


def check_native(run, name, protocol):
    path = run / 'external_render_qa/qa.json'; qa = read(path)
    if not qa.get('passed') or qa.get('render_resolution') != 1024 or len(qa.get('views', [])) != 6:
        raise RuntimeError(f'Incomplete native OBJ render QA: {path}')
    if {row['view'] for row in qa['views']} != set(VIEWS):
        raise RuntimeError(f'Wrong native view set: {path}')
    frozen = {row['view']: row for row in protocol['objects'][name]['views']}
    for row in qa['views']:
        if any(row[key] != frozen[row['view']][key] for key in ('foreground_box', 'detail_box')):
            raise RuntimeError(f'Frozen ROI changed: {path}')
        for kind in ('GT', 'baseline', 'restored'):
            image = run / 'external_render_qa' / f'view_{row["view"]:03d}_{kind}_1024.png'
            if not image.is_file():
                raise FileNotFoundError(image)
    return qa


def scopes(protocol):
    names = protocol['validation_objects']
    groups = {'all9': names, 'old4': protocol['old_four_validation']}
    for axis in ('texture_tags', 'geometry_tags'):
        for tag in sorted({tag for name in names for tag in protocol['objects'][name][axis]}):
            groups[axis + ':' + tag] = [name for name in names if tag in protocol['objects'][name][axis]]
    return groups


def summarize_primary(args, protocol, destination, methods):
    rows, views, paths, values = [], [], {}, {}
    for name in protocol['validation_objects']:
        reference = None
        for method in methods:
            run = run_path(args, method, name); paths[method, name] = run
            metrics = read(run / 'evaluation/metrics.json')
            if method != 'MB' and (metrics.get('GT_used_for_optimization') is not False or metrics.get('float_atlas_sha256') != sha(run / 'restored_atlas.pt')):
                raise RuntimeError(f'Wrong zero-shot evaluation provenance: {run}')
            qa = check_native(run, name, protocol)
            base = metric_values(metrics, 'baseline', protocol['objects'][name]['views'])
            value = metric_values(metrics, 'restored', protocol['objects'][name]['views'])
            if reference is None:
                reference = base, qa['baseline_texture_sha256']
            if qa['baseline_texture_sha256'] != reference[1] or any(abs(base[k] - reference[0][k]) > BASELINE_TOLERANCE[k] for k in METRICS):
                raise RuntimeError(f'Input reference differs between methods: {name}/{method}')
            values[method, name] = value
            rows.append({'method': method, 'object': name, **budget(method, args.step), **value,
                         'eligible_views': sum(v['metric_eligible'] for v in protocol['objects'][name]['views']),
                         'metrics_sha256': sha(run / 'evaluation/metrics.json'), 'native_qa_sha256': sha(run / 'external_render_qa/qa.json')})
            views.extend(dict(row, method=method, object=name) for row in metrics['views'])
        # The legacy plotting helper calls this reference lookup M0; it is only
        # an image-path key, never a model/checkpoint or output method alias.
        paths['M0', name] = paths['R00', name]
    for row in rows:
        for ref in ('R00', 'MB'):
            row.update({f'vs_{ref}_{key}': value for key, value in compare(row, values[ref, row['object']], protocol).items()})
    aggregate = []
    for method in methods:
        for group, members in scopes(protocol).items():
            selected = [row for row in rows if row['method'] == method and row['object'] in members]
            if len(selected) != len(members):
                raise RuntimeError('Missing object prevents a complete aggregate')
            record = {'method': method, 'scope': group, 'expected_objects': len(members), 'completed_objects': len(selected), 'complete': True}
            for key in METRICS:
                record[key] = statistics.mean(row[key] for row in selected)
                record[key + '_median'] = statistics.median(row[key] for row in selected)
                for ref in ('R00', 'MB'):
                    counts = Counter(row[f'vs_{ref}_{key}_outcome'] for row in selected)
                    record.update({f'vs_{ref}_{key}_{outcome}': counts[outcome] for outcome in ('win', 'tie', 'loss')})
            aggregate.append(record)
    csvfile(destination / 'object_metrics.csv', rows); csvfile(destination / 'view_metrics.csv', views)
    csvfile(destination / 'aggregate_metrics.csv', aggregate); dump(destination / 'aggregates.json', aggregate)
    pending = [method for method in NEW if method not in methods]
    for view in VIEWS:
        for detail, label in ((False, 'overview'), (True, 'details')):
            make_grid(destination / f'view_{view:03d}_{label}.png', protocol['validation_objects'], [m for m in methods if m != 'R00'], paths,
                      protocol, view=view, detail=detail, pending=pending)
    for label in ('overview', 'details'):
        shutil.copy2(destination / f'view_005_{label}.png', destination / f'{label}.png')
    if not pending:
        effects = []
        for name in protocol['validation_objects']:
            for key in METRICS:
                v = {method: values[method, name][key] for method in ('R00', *NEW)}
                effects.append({'object': name, 'metric': key, 'observation_without_prior_R01_minus_R00': v['R01'] - v['R00'],
                    'prior_without_observation_R10_minus_R00': v['R10'] - v['R00'],
                    'observation_with_prior_R11_minus_R10': v['R11'] - v['R10'],
                    'prior_with_observation_R11_minus_R01': v['R11'] - v['R01'],
                    'interaction_R11_minus_R10_minus_R01_plus_R00': v['R11'] - v['R10'] - v['R01'] + v['R00']})
        csvfile(destination / 'factorial_object_effects.csv', effects)
    dump(destination / 'comparison_qa.json', {'study': STUDY, 'passed': True, 'methods': methods, 'pending_methods': pending,
         'validation_objects': protocol['validation_objects'], 'eligible_views': 52, 'displayed_views': 54,
         'aggregation': 'eligible cameras within object, then nine objects equally weighted',
         'zero_shot_optimization_is_not_shared_training': True, 'historical_MB_shared_training_steps': 33000,
         'input_R00_is_195': True, 'numeric_outcomes_are_not_human_preferences': True, 'checkpoint_selection_performed': False})
    lines = ['# 预训练先验 × 原始点约束：全九对象', '',
             'R00=195输入；R01仅点约束；R10仅恢复先验；R11二者共同。新组每对象仅优化atlas，未训练共享恢复网络。'
             '旧MB为33k共享训练参考，不是相同优化预算的方法。', '',
             '全部54视角保留展示；52个输入QA合格相机先在对象内平均，再对九对象等权。GT只用于评价，未用于生成或优化。'
             '图中195列即R00。当前对象集已用于历史开发，不是未触碰测试集。', '',
             ('待完成：' + '、'.join(pending)) if pending else '三个新组的固定预算结果均已完成。', '',
             '[固定细节](details.png) · [全图](overview.png) · [逐对象](object_metrics.csv) · [分组](aggregate_metrics.csv) · [QA](comparison_qa.json)', '',
             '| 方法 | LPIPS↓ | MAE↓ | 点MAE↓ | 相对R00 LPIPS胜/平/负 |', '|---|---:|---:|---:|---:|']
    for method in methods:
        row = next(r for r in aggregate if r['method'] == method and r['scope'] == 'all9')
        outcome = '/'.join(str(row[f'vs_R00_lpips_{key}']) for key in ('win', 'tie', 'loss'))
        lines.append(f'| {method} | {row["lpips"]:.6f} | {row["mae"]:.6f} | {row["point_mae"]:.6f} | {outcome} |')
    lines += ['', '主指标使用float atlas；标准OBJ和原生ROI使用实际8bit纹理。点误差沿用既有最近texel指标，评的是已输入点，不能称留出测量。'
              '新优化相机与固定评价相机的重合须比较实际矩阵；不同ID命名并不证明全部未见相机。', '',
              '[标准OBJ总览](standard_obj_overview.png) · [真实转台](standard_obj_visual_qa.json) · [原生ROI诊断](native_roi/README.md)', '']
    if read(args.root / 'protocol.json').get('engineering_only'):
        lines[0] = '# 工程接口检查：非正式方法效果结果'
        lines.insert(2, '此根被显式标为 engineering_only；所有图表与指标仅检查接口，不作为正式方法证据。')
    (destination / 'README.md').write_text('\n'.join(lines))


@torch.no_grad()
def summarize_native(args, protocol, destination, methods):
    destination.mkdir(exist_ok=False)
    model = lpips_model('cpu'); rows = []; fingerprints = {}
    for name in protocol['validation_objects']:
        for frozen in protocol['objects'][name]['views']:
            view, box = frozen['view'], frozen['detail_box']
            labelpath = args.cache / name / f'labels_eval/view_{view:03d}.pt'
            label = load(labelpath)
            if bool(label['accepted']) != frozen['metric_eligible']:
                raise RuntimeError('Native ROI label eligibility changed')
            x0, y0, x1, y1 = box; valid = label['valid'][:, y0:y1, x0:x1].bool().clone(); del label
            fingerprints[str(labelpath)] = sha(labelpath)
            reference = run_path(args, 'R00', name) / 'external_render_qa'
            target_path = reference / f'view_{view:03d}_GT_1024.png'
            base_path = reference / f'view_{view:03d}_baseline_1024.png'
            target = rgb_crop(target_path, box)
            gt_hash, base_hash = sha(target_path), sha(base_path)
            fingerprints[str(target_path)], fingerprints[str(base_path)] = gt_hash, base_hash
            for method in methods:
                folder = run_path(args, method, name) / 'external_render_qa'
                if sha(folder / f'view_{view:03d}_GT_1024.png') != gt_hash or sha(folder / f'view_{view:03d}_baseline_1024.png') != base_hash:
                    raise RuntimeError('Native GT/input PNGs differ between methods')
                prediction = folder / f'view_{view:03d}_restored_1024.png'
                result = native_metrics(rgb_crop(prediction, box), target, valid, model)
                rows.append({'method': method, 'object': name, 'view': view, 'roi_box': json.dumps(box),
                    'input_QA_view_eligible': frozen['metric_eligible'], **result,
                    'aggregate_eligible': frozen['metric_eligible'] and result['roi_eligible']})
                fingerprints[str(prediction)] = sha(prediction)
    objects = []
    for method in methods:
        for name in protocol['validation_objects']:
            selected = [r for r in rows if r['method'] == method and r['object'] == name and r['aggregate_eligible']]
            objects.append({'method': method, 'object': name, 'eligible_rois': len(selected), 'complete_outputs': True,
                **{key: statistics.mean(r[key] for r in selected if r[key] is not None) if any(r[key] is not None for r in selected) else None for key in NATIVE_KEYS}})
    aggregates = []
    for method in methods:
        for group, names in scopes(protocol).items():
            selected = [r for r in objects if r['method'] == method and r['object'] in names and r['eligible_rois'] > 0]
            aggregates.append({'method': method, 'scope': group, 'expected_objects': len(names), 'objects_with_usable_ROI': len(selected),
                'complete_method_outputs': True, 'full_cohort_macro_available': len(selected) == len(names),
                **{key: statistics.mean(r[key] for r in selected if r[key] is not None) if any(r[key] is not None for r in selected) else None for key in NATIVE_KEYS}})
    csvfile(destination / 'view_metrics.csv', rows); csvfile(destination / 'object_metrics.csv', objects)
    csvfile(destination / 'aggregate_metrics.csv', aggregates); dump(destination / 'aggregates.json', aggregates)
    dump(destination / 'qa.json', {'passed': True, 'methods': methods, 'minimum_valid_fraction': MIN_VALID_FRACTION,
         'input_file_sha256': fingerprints, 'frozen_visual_protocol_sha256': sha(args.protocol), 'device': 'CPU', 'threads': 2,
         'LPIPS': 'VGG, original frozen crop, no resize, both images neutral .5 outside valid support',
         'gradient_metric': 'RGB first-difference MAE, both edge endpoints valid', 'PNG_bit_depth': 8,
         'primary_metric_or_ranking': False, 'missing_or_low_support_is_NA_not_zero': True})
    lines = ['# 原生1024固定ROI诊断', '', '沿用固定80%可靠覆盖要求；低于阈值记NA，不能记零。'
             'LPIPS为无缩放VGG，双方无效像素填0.5；仍受感受野和mask边界影响。', '',
             '| 方法 | 可用对象/9 | 原生LPIPS↓ | 梯度MAE↓ |', '|---|---:|---:|---:|']
    for method in methods:
        row = next(r for r in aggregates if r['method'] == method and r['scope'] == 'all9')
        fmt = lambda x: 'NA' if x is None else f'{x:.6f}'
        lines.append(f'| {method} | {row["objects_with_usable_ROI"]}/9 | {fmt(row["native_lpips"])} | {fmt(row["gradient_mae"])} |')
    lines += ['', '线缆可能无可用ROI；可用对象不足9时，不能称完整九对象宏平均。全部对象仍在逐对象表保留。', '']
    (destination / 'README.md').write_text('\n'.join(lines))


def check_blender(path, args, protocol, wanted):
    qa = read(path)
    if not qa.get('passed') or qa.get('protocol_sha256') != sha(args.protocol):
        raise RuntimeError(f'Invalid Blender QA: {path}')
    entries = {}
    for row in qa['records']:
        key = row['method'], row['object']
        if key not in wanted:
            continue
        expected_step = 33000 if row['method'] == 'MB' else 0 if row['method'] == 'R00' else args.step
        if row['step'] != expected_step or not row.get('passed') or not row.get('true_24_frame_turntable_complete'):
            raise RuntimeError(f'Wrong model budget or incomplete standard turntable: {path}: {key}')
        source = run_path(args, *key) / 'viewer_models/model_normalized.obj'
        if Path(row['standard_obj']).resolve() != source.resolve() or sha(source) != row['standard_obj_sha256'] or sha(source.with_suffix('.png')) != row['standard_texture_sha256']:
            raise RuntimeError(f'Blender checked a different model: {source}')
        if len(row['turntable_frames']) != 24 or [r['azimuth_degrees'] for r in row['turntable_frames']] != protocol['turntable']['azimuth_degrees']:
            raise RuntimeError('Turntable camera sequence changed')
        for frame in row['turntable_frames']:
            if not Path(frame['path']).is_file():
                raise FileNotFoundError(frame['path'])
        entries[key] = row
    return entries


def standard_figures(destination, protocol, methods, records):
    font = lambda size: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)
    cell, row_height, header, label_width = 260, 270, 94, 150
    canvas = Image.new('RGB', (label_width + cell * len(methods), header + row_height * 9), '#f7f8fa')
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 9), 'Standard OBJ imports | original geometry | all nine development objects', fill='#17202b', font=font(18))
    draw.text((10, 36), 'R00 unchanged input; MB 33k shared training; R01/R10/R11 input-only atlas optimization', fill='#454b54', font=font(13))
    for col, method in enumerate(methods):
        draw.text((label_width + cell * col + 8, 66), method, fill='#17202b', font=font(17))
    turntables = []
    for row, name in enumerate(protocol['validation_objects']):
        y = header + row_height * row
        draw.text((8, y + 12), protocol['objects'][name]['display_name'], fill='#17202b', font=font(14))
        for col, method in enumerate(methods):
            record = records[method, name]; frames = []
            for frame in record['turntable_frames']:
                with Image.open(frame['path']) as source:
                    rgba = source.convert('RGBA'); white = Image.new('RGBA', rgba.size, 'white'); white.alpha_composite(rgba); frames.append(white.convert('RGB'))
            preview = frames[0].copy(); preview.thumbnail((250, 260), Image.Resampling.LANCZOS)
            canvas.paste(preview, (label_width + col * cell + (cell - preview.width) // 2, y + (row_height - preview.height) // 2))
            gif = destination / 'turntables' / method / f'{name}.gif'; gif.parent.mkdir(parents=True, exist_ok=True)
            frames[0].save(gif, save_all=True, append_images=frames[1:], duration=round(1000 / protocol['turntable']['fps']), loop=0, optimize=False)
            turntables.append({'method': method, 'object': name, 'source_step': record['step'], 'frames': 24, 'gif': str(gif.relative_to(destination))})
    canvas.save(destination / 'standard_obj_overview.png')
    dump(destination / 'standard_obj_visual_qa.json', {'passed': True, 'methods': methods, 'expected_models': 9 * len(methods),
         'completed_models': len(records), 'complete_turntables': len(turntables), 'R00_independently_imported': True,
         'cloudcompare_gui_tested': False, 'turntables': turntables})



def blind_comparison_page(args, protocol, destination, records):
    """Create local masked-name comparison material; never invent preferences."""
    output = destination / 'blind_comparison'; assets = output / 'assets'
    assets.mkdir(parents=True, exist_ok=False)
    seed = int(read(args.root / 'protocol.json').get('seed', 20260908))
    rng = random.Random(seed); image_map = {}; standard_map = {}
    for name in protocol['validation_objects']:
        for method in ('R00', *NEW):
            token = f'{rng.getrandbits(96):024x}'
            for frozen in protocol['objects'][name]['views']:
                view = frozen['view']
                source = run_path(args, method, name) / 'external_render_qa' / f'view_{view:03d}_restored_1024.png'
                file = assets / f'{token}_{view:03d}.png'
                with Image.open(source) as image:
                    image.convert('RGB').crop(frozen['detail_box']).save(file)
                image_map[method, name, view] = str(file.relative_to(output))
            standard_map[method, name] = []
            for frame in (0, 8, 16):
                file = assets / f'{token}_standard_{frame:02d}.png'
                shutil.copy2(records[method, name]['turntable_frames'][frame]['path'], file)
                standard_map[method, name].append(str(file.relative_to(output)))
    cases, key = [], []
    pairs = [('R01', 'R00'), ('R10', 'R00'), ('R11', 'R10'), ('R11', 'R01')]
    for name in protocol['validation_objects']:
        for frozen in protocol['objects'][name]['views']:
            view = frozen['view']
            for pair in pairs:
                left, right = pair if rng.random() < .5 else pair[::-1]
                code = f'{rng.getrandbits(64):016x}'
                cases.append({'id': code, 'object': protocol['objects'][name]['display_name'], 'view': view,
                              'metric_eligible': frozen['metric_eligible'],
                              'reference': image_map['R00', name, view],
                              'left': image_map[left, name, view], 'right': image_map[right, name, view],
                              'standard_reference': standard_map['R00', name],
                              'standard_left': standard_map[left, name], 'standard_right': standard_map[right, name]})
                key.append({'id': code, 'object': name, 'view': view, 'left': left, 'right': right, 'factorial_pair': pair})
    rng.shuffle(cases)
    dump(output / 'comparison_key.json', {'seed': seed, 'scope': 'Operator key; keep closed during review', 'cases': key})
    dump(output / 'qa.json', {'generated_material_only': True, 'human_preferences_collected': False,
         'seed': seed, 'objects': 9, 'views_per_object': 6, 'cases': len(cases), 'allow_tie_and_uncertain': True,
         'source': 'Frozen native ROI PNGs and standard OBJ frames 0/8/16; no image enhancement',
         'method_names_hidden_in_page': True, 'not_a_completed_blinded_human_study': True})
    html = r'''<!doctype html><meta charset="utf-8"><title>表面修复视觉比较</title>
<style>body{font:16px system-ui;margin:24px auto;max-width:1400px;color:#18212b;background:#f5f6f8}
button,select{font:inherit;padding:8px;margin:4px}main{display:grid;grid-template-columns:1fr 1.4fr 1.4fr;gap:14px}
figure{margin:0;padding:12px;background:white;border:1px solid #ddd}img{width:100%;height:400px;object-fit:contain}
figcaption{font-weight:600}fieldset{margin-top:12px;border:1px solid #bbb}small{color:#46515c}#status{padding:10px}</style>
<h1>表面修复视觉比较</h1>
<p>隐藏方法名、随机左右排列。输入仅供颜色与图案参照；真实细节是否正确须另看GT。
可按当前可见表面分别记录自然度、与输入的一致性和连续性；允许平局或无法判断。这里没有预填偏好，也不自动发送结果。</p>
<div><button id="previous">上一项</button><select id="case"></select><button id="next">下一项</button>
<select id="display"><option value="roi">固定原生细节ROI</option><option value="0">标准OBJ 0°</option>
<option value="1">标准OBJ 120°</option><option value="2">标准OBJ 240°</option></select></div>
<div id="status"></div><main><figure><figcaption>输入参照</figcaption><img id="reference"></figure>
<figure><figcaption>左</figcaption><img id="left"></figure><figure><figcaption>右</figcaption><img id="right"></figure></main>
<div id="answers"></div><button id="export">导出本机记录</button>
<p><small>标准OBJ仅显示所列三个实际方位，不代表连续视频或全部表面检查。输入QA不合格视角仍保留，但不进入主指标。
记录只有在你实际选择后才产生；此页面的生成不等于已完成人类盲评。</small></p>
<script>
const cases=__CASES__, responses={}; let index=0;
const picker=document.getElementById('case'), display=document.getElementById('display');
cases.forEach((c,i)=>{const o=document.createElement('option');o.value=i;o.textContent=(i+1)+' / '+cases.length+' — '+c.object+' / view '+c.view+' / '+c.id.slice(0,6);picker.appendChild(o)});
const criteria=[['naturalness','清晰与自然程度'],['input_consistency','颜色/图案与输入的一致性'],['visible_continuity','当前可见表面的连续性']];
const choices=[['left','左更好'],['tie','平局'],['right','右更好'],['uncertain','无法判断']];
function show(){const c=cases[index];picker.value=index;const mode=display.value;
for(const side of ['reference','left','right'])document.getElementById(side).src=mode==='roi'?c[side]:c['standard_'+side][Number(mode)];
document.getElementById('status').textContent=c.object+' / 固定view '+c.view+(c.metric_eligible?'':' / 输入QA不合格，主指标排除');
const answers=document.getElementById('answers');answers.replaceChildren();
criteria.forEach(([id,label])=>{const f=document.createElement('fieldset'),l=document.createElement('legend');l.textContent=label;f.appendChild(l);
choices.forEach(([value,text])=>{const b=document.createElement('button');b.textContent=text;b.onclick=()=>{responses[c.id]=responses[c.id]||{};responses[c.id][id]=value;responses[c.id].display=mode;show()};
if(responses[c.id]&&responses[c.id][id]===value){b.style.background='#203b65';b.style.color='white'}f.appendChild(b)});answers.appendChild(f)})}
picker.onchange=()=>{index=Number(picker.value);show()};display.onchange=show;
document.getElementById('previous').onclick=()=>{index=(index+cases.length-1)%cases.length;show()};
document.getElementById('next').onclick=()=>{index=(index+1)%cases.length;show()};
document.getElementById('export').onclick=()=>{const data={recorded_at:new Date().toISOString(),scope:'Voluntary local visual observations; incomplete cases remain absent',responses};
const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='visual_observations.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};show();
</script>'''
    (output / 'index.html').write_text(html.replace('__CASES__', json.dumps(cases, ensure_ascii=False).replace('</', '<\\/')))
    with (destination / 'README.md').open('a') as stream:
        stream.write('\n[隐藏方法名、可记录平局的本地比较页](blind_comparison/index.html)。尚未收集人类偏好；请在评判时保持操作员答案键关闭。\n')


def package_models(args, protocol, methods, records, summary, qa_files):
    destination = output_path(args.root / 'cloudcompare_models', args.root)
    archive = destination.with_suffix('.zip')
    if destination.exists() or archive.exists():
        raise FileExistsError('Final package must be created only once in a fresh destination')
    for method in methods:
        for name in protocol['validation_objects']:
            run = run_path(args, method, name)
            export_qa(run)
            record = records[method, name]
            if sha(run / 'viewer_models/model_normalized.obj') != record['standard_obj_sha256'] or sha(run / 'viewer_models/model_normalized.png') != record['standard_texture_sha256']:
                raise RuntimeError('A standard model changed after independent Blender inspection')
    destination.mkdir()
    packaged = []
    for method in methods:
        tag = 'R00_195_input' if method == 'R00' else 'MB_shared_train_033000' if method == 'MB' else f'{method}_atlas_updates_{args.step:06d}'
        for name in protocol['validation_objects']:
            source = run_path(args, method, name) / 'viewer_models'
            target = destination / tag / name; target.mkdir(parents=True)
            files = []
            for ext in ('obj', 'mtl', 'png'):
                path = source / f'model_normalized.{ext}'
                copy = target / (f'{name}_{tag}.obj' if ext == 'obj' else path.name)
                shutil.copy2(path, copy)
                if sha(copy) != sha(path):
                    raise RuntimeError('Package copy fingerprint mismatch')
                files.append({'path': str(copy.relative_to(destination)), 'source': str(path), 'sha256': sha(copy)})
            obj = target / f'{name}_{tag}.obj'
            if 'mtllib model_normalized.mtl' not in obj.read_text() or 'map_Kd model_normalized.png' not in (target / 'model_normalized.mtl').read_text():
                raise RuntimeError('Package material/texture references do not resolve')
            packaged.append({'method': method, 'object': name, **budget(method, args.step), 'obj': str(obj.relative_to(destination)),
                             'independent_blender_import_passed': True, 'files': files})
    evidence = destination / 'evidence'; evidence.mkdir()
    shutil.copy2(args.protocol, evidence / args.protocol.name)
    for index, path in enumerate(qa_files):
        shutil.copy2(path, evidence / f'blender_qa_{index:02d}.json')
    shutil.copytree(summary, evidence / 'summary')
    manifest = {'study': STUDY, 'passed': True, 'models': len(packaged), 'validation_objects': protocol['validation_objects'],
                'all_models_independently_imported_including_R00': True, 'cloudcompare_gui_tested': False,
                'uv_convention': 'standard_obj_v_up', 'records': packaged}
    dump(destination / 'manifest_and_qa.json', manifest)
    lines = ['# 预训练先验与观测约束：CloudCompare 模型包', '',
             '完整解压，打开带方法名的OBJ并保留同目录MTL、PNG。全部模型采用standard OBJ UV，R00输入也经过独立Blender导入。'
             '本机没有运行CloudCompare GUI。R00输入、MB历史共享训练与新组每对象atlas优化的预算分别记录，未混成相同训练步数。', '',
             '[模型及文件指纹](manifest_and_qa.json)', '']
    for record in packaged:
        lines.append(f'- {record["method"]} / [{record["object"]}]({record["obj"]})')
    (destination / 'README.md').write_text('\n'.join(lines) + '\n')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for path in sorted(destination.rglob('*')):
            if path.is_file():
                output.write(path, path.relative_to(destination.parent))
    with zipfile.ZipFile(archive) as output:
        if output.testzip() is not None:
            raise RuntimeError('Package ZIP CRC check failed')
    return {'package': str(destination), 'zip': str(archive), 'models': len(packaged)}


def cpu_stage(args, protocol):
    methods = ['R00', 'MB', *args.methods]; names = protocol['validation_objects']
    for name in names:
        for method in methods:
            run = run_path(args, method, name)
            if method in NEW:
                validate_new_run(args, method, name)
            check_native(run, name, protocol); export_qa(run)
            if not (run / 'evaluation/metrics.json').is_file():
                raise FileNotFoundError(run / 'evaluation/metrics.json')
    summary = args.root / 'summary' / f'step_{args.step:06d}'
    output_path(summary, args.root)
    old_qa = args.reference_root / 'viewer_qa/MB_step_033000/blender_qa.json'
    wanted = {(method, name) for method in methods for name in names}
    records = check_blender(old_qa, args, protocol, wanted); qa_files = [old_qa]
    for marker in sorted(args.root.rglob('completed.json')):
        prior = read(marker)
        if prior.get('study') != STUDY or not prior.get('passed'):
            continue
        for path in prior.get('blender_qa_files', []):
            path = Path(path)
            new_records = check_blender(path, args, protocol, wanted)
            records.update(new_records)
            if new_records and path not in qa_files:
                qa_files.append(path)
    for method in ['R00', *args.methods]:
        expected = {(method, name) for name in names}
        if expected <= records.keys():
            continue
        step = 0 if method == 'R00' else args.step
        viewer = args.out / 'viewer_qa' / method
        command = [str(args.blender), '-b', '--python', str(ROOT / 'scripts/validate_surface_detail_broad_blender.py'), '--',
                   '--root', str(args.root), '--steps', str(step), '--variants', method,
                   '--protocol', str(args.protocol), '--turntable', '--threads', '2', '--out', str(viewer)]
        log = args.out / f'blender_{method}.log'
        with log.open('x') as stream:
            stream.write('COMMAND ' + json.dumps(command) + '\n'); stream.flush()
            code = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}).returncode
        if code:
            raise RuntimeError(f'Blender failed with code {code}; inspect {log}; no automatic retry')
        qa_file = viewer / 'blender_qa.json'; records.update(check_blender(qa_file, args, protocol, wanted)); qa_files.append(qa_file)
    if set(records) != wanted:
        raise RuntimeError('Missing standard OBJ imports')
    # Generate a fresh snapshot first; update the new-root summary only on success.
    snapshot = args.out / 'summary_snapshot'; snapshot.mkdir(exist_ok=False)
    summarize_primary(args, protocol, snapshot, methods)
    summarize_native(args, protocol, snapshot / 'native_roi', methods)
    standard_figures(snapshot, protocol, methods, records)
    if set(args.methods) == set(NEW):
        blind_comparison_page(args, protocol, snapshot, records)
    if summary.exists():
        previous = args.out / 'previous_summary_snapshot'
        shutil.copytree(summary, previous)
        shutil.rmtree(summary)
    shutil.copytree(snapshot, summary)
    package = package_models(args, protocol, methods, records, summary, qa_files) if set(args.methods) == set(NEW) else None
    return {'study': STUDY, 'passed': True, 'methods': methods, 'new_methods': args.methods,
            'summary_root': str(summary), 'summary_snapshot': str(snapshot), 'native_roi_root': str(summary / 'native_roi'),
            'blender_qa_files': [str(path) for path in qa_files], 'package': package}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--step', type=int, default=300)
    parser.add_argument('--methods', nargs='+', choices=NEW, default=list(NEW))
    parser.add_argument('--phase', choices=['metrics', 'evaluate', 'cpu', 'all'], required=True)
    parser.add_argument('--out', type=Path, required=True, help='Fresh log/QA directory below new root')
    parser.add_argument('--objects', nargs='+', help='Evaluation smoke subset only; CPU report always requires all nine')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu', help='Float primary metric device; actual OBJ rasterizer always uses CUDA')
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--protocol', type=Path, default=PROTOCOL)
    parser.add_argument('--reference-root', type=Path, default=OLD)
    parser.add_argument('--blender', type=Path, default=Path('/usr/local/bin/blender'))
    args = parser.parse_args()
    if len(args.methods) != len(set(args.methods)) or args.step <= 0:
        parser.error('Unique new methods and a positive per-object atlas update budget are required')
    args.methods = [method for method in NEW if method in args.methods]
    args.root, args.out, args.cache, args.protocol, args.reference_root = [path.resolve() for path in (args.root, args.out, args.cache, args.protocol, args.reference_root)]
    if not args.root.is_dir() or args.root == args.reference_root or args.root.is_relative_to(args.reference_root):
        parser.error('--root must be an existing, separate new experiment directory')
    output_path(args.out, args.root)
    if args.out.exists():
        parser.error('--out must be fresh; failures are not silently overwritten')
    protocol = read(args.protocol); names = args.objects or protocol['validation_objects']
    engineering = read(args.root / 'protocol.json').get('engineering_only') is True
    if args.phase in ('metrics', 'evaluate', 'all') and args.device == 'cpu' and not engineering:
        parser.error('Formal primary metrics require --device cuda to match the historical VGG backend; CPU metrics are for engineering_only roots')
    if len(protocol['validation_objects']) != 9 or protocol['views'] != VIEWS:
        parser.error('Expected frozen nine-object/six-view protocol')
    if len(names) != len(set(names)) or not set(names) <= set(protocol['validation_objects']):
        parser.error('Only registered validation objects are allowed')
    if args.phase in ('cpu', 'all') and names != protocol['validation_objects']:
        parser.error('CPU/complete reports require all nine objects in frozen order')
    torch.set_num_threads(2); torch.set_num_interop_threads(2)
    fingerprints = {str(ROOT / name): sha(ROOT / name) for name in FROZEN}
    fingerprints[str(args.protocol)] = sha(args.protocol)
    fingerprints[str(Path(__file__).resolve())] = sha(__file__)
    lock = output_path(args.root / '.pretrained_surface_postprocess.lock', args.root)
    with lock.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another postprocess is running for this root')
        # Fail before creating logs if any requested new object is absent/invalid.
        for method in args.methods:
            for name in names:
                validate_new_run(args, method, name)
        args.out.mkdir(parents=True, exist_ok=False)
        started = time.perf_counter()
        status = {'study': STUDY, 'phase': args.phase, 'root': str(args.root), 'methods': args.methods,
                  'objects': names, 'atlas_updates_per_object': args.step, 'passed': False,
                  'started_at_utc': datetime.now(timezone.utc).isoformat(), 'script_sha256': sha(__file__),
                  'frozen_source_sha256': fingerprints, 'shared_model_training_performed': False}
        manifest = args.out / 'postprocess_manifest.json'; dump(manifest, status)
        try:
            prepare_r00(args, names)
            if args.phase in ('metrics', 'evaluate', 'all'):
                with (args.out / 'evaluation.log').open('x') as log, redirect_stdout(log), redirect_stderr(log):
                    evaluate_primary(args, protocol, names)
                    if args.phase in ('evaluate', 'all'):
                        for method in ('R00', *args.methods):
                            for name in names:
                                render_actual_obj(args, protocol, method, name)
            result = cpu_stage(args, protocol) if args.phase in ('cpu', 'all') else {'study': STUDY, 'passed': True, 'phase': args.phase, 'objects': names}
            if any(sha(path) != digest for path, digest in fingerprints.items()):
                raise RuntimeError('A frozen tool or visual protocol changed')
            status.update(passed=True, elapsed_seconds=time.perf_counter() - started, frozen_sources_unchanged=True)
            dump(manifest, status)
            result['manifest'] = str(manifest); dump(args.out / 'completed.json', result)
            print(json.dumps(result), flush=True)
        except BaseException as error:
            status.update(failure=str(error), traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - started)
            dump(manifest, status); dump(args.out / 'FAILED.json', {'passed': False, 'error': str(error), 'manifest': str(manifest)})
            raise


if __name__ == '__main__':
    main()
