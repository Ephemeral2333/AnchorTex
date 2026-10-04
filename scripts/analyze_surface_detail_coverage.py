#!/usr/bin/env python3
"""Input-only, CPU coverage decomposition for surface-detail P0 experiments.

Distinguishes camera visibility, candidate-window generation, and patch-budget
losses. Uses the exact current trainer's candidate selection and strict depth /
triangle test. No labels or restoration checkpoints are loaded.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointdreamer.surface_detail_sampling import make_atlas_patch_map
from scripts.train_surface_detail import ObjectData, project_atlas


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def metric(mask, valid, area):
    selected = mask & valid
    return {'atlas_texel_fraction': float(selected.sum() / valid.sum()),
            'represented_surface_area_fraction': float(area[selected].sum() / area[valid].sum()),
            'texels': int(selected.sum())}


def save_mask(path, mask, size):
    Image.fromarray(mask.reshape(size).numpy().astype(np.uint8) * 255).save(path)


def one_object(path, args):
    started = time.time()
    manifest = json.loads((path / 'manifest.json').read_text())
    atlas = load(path / 'geometry_cache/atlas.pt')
    original = load(path / 'input/object.pt')
    valid = atlas['valid'].reshape(-1).bool()
    atlas_size = tuple(atlas['position'].shape[:2])
    count = valid.numel()
    faces = original['faces'].long()
    vertices = original['vertices'].float()
    triangles = vertices[faces]
    world_area = torch.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=-1).norm(dim=-1) / 2
    fid = atlas['face_id'].reshape(-1).long()
    face_counts = torch.bincount(fid[valid], minlength=len(faces)).float()
    per_face_weight = world_area / face_counts.clamp_min(1)
    area = torch.zeros(count)
    area[valid] = per_face_weight[fid[valid]]
    represented = face_counts > 0
    del original, triangles, vertices
    out = args.out / path.name
    out.mkdir(parents=True, exist_ok=True)
    view_ids = args.views or [0, 4, 9, 14]
    missing = set(view_ids) - set(manifest['view_ids'])
    if missing:
        raise ValueError(f'{path.name}: missing view caches {missing}')
    inspect_ids = sorted(set(view_ids) | (set(manifest['view_ids']) if args.extra_views else set()))
    report = {'object': path.name, 'device': 'cpu', 'labels_loaded': False,
              'reference_views': view_ids, 'cached_views_inspected': inspect_ids,
              'atlas_size': atlas_size, 'crop': args.crop, 'depth_tolerance': args.depth_tolerance,
              'valid_atlas_texels': int(valid.sum()),
              'mesh_area_missing_any_atlas_texel_fraction': float(world_area[~represented].sum() / world_area.sum()),
              'area_definition': 'world triangle area divided equally among its valid atlas texels; denominator excludes unrepresented triangles',
              'views': [], 'budgets': {}}
    union_visible = torch.zeros(count, dtype=torch.bool)
    union_all_cached = torch.zeros_like(union_visible)
    union_depth_only = torch.zeros_like(union_visible)
    budget_weights = {str(b): torch.zeros(count) for b in args.budgets}
    budget_weights['all'] = torch.zeros(count)
    candidates = []
    patches_by_budget = {str(b): [] for b in args.budgets}
    patches_by_budget['all'] = []
    base_budget_key = str(min(args.budgets))
    contribution_count = torch.zeros(count, dtype=torch.int16)
    single_patch_fractions = []
    for vi in inspect_ids:
        view = load(path / f'geometry_cache/view_{vi:03d}.pt')
        h, w = view['mask'].shape[-2:]
        ndc = project_atlas(atlas, view)
        mapping = make_atlas_patch_map(ndc[None], view['depth'].float()[None], [[0, 0, w, h]], atlas['valid'], view['mask'].float()[None],
                                       depth_tolerance=args.depth_tolerance, edge_window='none',
                                       atlas_face_ids=atlas['face_id'], reference_face_ids=view['face_id'][None, None])
        visible = mapping.weight.reshape(-1) > 0
        union_all_cached |= visible
        vr = {'view': vi, 'is_reference_view': vi in view_ids, 'strict_visible': metric(visible, valid, area)}
        if vi not in view_ids:
            report['views'].append(vr)
            del mapping, ndc, view
            continue
        union_visible |= visible
        depth_only = make_atlas_patch_map(ndc[None], view['depth'].float()[None], [[0, 0, w, h]], atlas['valid'], view['mask'].float()[None],
                                          depth_tolerance=args.depth_tolerance, edge_window='none').weight.reshape(-1) > 0
        union_depth_only |= depth_only
        vr['depth_only_visible'] = metric(depth_only, valid, area)
        idx = torch.where(visible)[0]
        grid = mapping.grid.reshape(-1, 2)[idx]
        pixels = (grid + 1) * grid.new_tensor([w, h]) / 2
        dummy = ObjectData.__new__(ObjectData)
        dummy.views = {vi: view}
        selections = {str(b): dummy.make_patches(vi, args.crop, b) for b in args.budgets}
        selections['all'] = dummy.make_patches(vi, args.crop, 1000000)
        all_entries = {}
        for item in selections['all']:
            _, box = item
            x0, y0, x1, y1 = box
            uv = (pixels - pixels.new_tensor([x0, y0])) / pixels.new_tensor([x1 - x0, y1 - y0])
            inside = ((uv > 0) & (uv < 1)).all(dim=1)
            weights = torch.sin(torch.pi * uv[inside]).square().prod(dim=1)
            ids = idx[inside]
            all_entries[box] = (ids, weights)
            if args.greedy_budget:
                supported = weights > 1e-8
                candidates.append({'view': vi, 'box': box, 'ids': ids[supported], 'area': area[ids[supported]], 'weights': weights[supported]})
        vr['candidate_count'] = len(selections['all'])
        vr['budgets'] = {}
        for key, selected in selections.items():
            local = torch.zeros(count)
            for _, box in selected:
                ids, weights = all_entries[box]
                local.index_add_(0, ids, weights)
                if key == base_budget_key:
                    supported_ids = ids[weights > 1e-8]
                    contribution_count.index_add_(0, supported_ids, torch.ones_like(supported_ids, dtype=torch.int16))
                    single_patch_fractions.append(float(supported_ids.numel() / valid.sum()))
                patches_by_budget[key].append({'view': vi, 'box': list(box)})
            budget_weights[key].add_(local)
            vr['budgets'][key] = dict(metric(local > 1e-8, valid, area), patches=len(selected))
        report['views'].append(vr)
        del mapping, ndc, view, dummy, all_entries, pixels, grid, idx
        print(json.dumps({'object': path.name, 'view': vi, 'candidate_count': vr['candidate_count'], 'visibility': vr['strict_visible']['atlas_texel_fraction']}), flush=True)
    report['reference_camera_visibility_upper_bound'] = metric(union_visible, valid, area)
    report['all_cached_camera_visibility_upper_bound'] = metric(union_all_cached, valid, area)
    report['reference_depth_only_upper_bound_diagnostic_not_safe_visibility'] = metric(union_depth_only, valid, area)
    for key, weights in budget_weights.items():
        covered = weights > 1e-8
        report['budgets'][key] = dict(metric(covered, valid, area), patches=len(patches_by_budget[key]),
                                      visible_texel_fraction=float(covered.sum() / union_visible.sum()))
        save_mask(out / f'coverage_{key}.png', covered, atlas_size)
    base_key = base_budget_key
    small = budget_weights[base_key] > 1e-8
    full = budget_weights['all'] > 1e-8
    report['single_patch_training_vs_fused_inference'] = {
        'uniform_training_update_touched_atlas_fraction_mean': float(np.mean(single_patch_fractions)),
        'uniform_training_update_touched_atlas_fraction_min': float(np.min(single_patch_fractions)),
        'uniform_training_update_touched_atlas_fraction_max': float(np.max(single_patch_fractions)),
        'inference_touched_atlas_fraction': float(small.sum() / valid.sum()),
        'mean_contributing_patches_per_covered_texel': float(contribution_count[small].float().mean()),
        'covered_texel_fraction_with_multiple_patches': float((contribution_count[small] > 1).float().mean()),
        'training_semantics': 'one independent residual patch per update; inference normalizes all overlapping patch predictions together; P0 has no joint overlap loss',
    }
    report['uncovered_decomposition_at_base_budget'] = {
        'budget': int(base_key),
        'not_visible_in_reference_cameras': metric(valid & ~union_visible, valid, area),
        'visible_but_outside_all_candidates': metric(union_visible & ~full, valid, area),
        'lost_only_to_patch_budget': metric(full & ~small, valid, area),
    }
    if args.greedy_budget:
        covered = torch.zeros(count, dtype=torch.bool)
        weights = torch.zeros(count)
        view_counts = {vi: 0 for vi in view_ids}
        remaining = sorted(candidates, key=lambda c: (c['view'], c['box']))
        selected = []
        while remaining:
            best = None
            best_gain = 0.0
            for i, c in enumerate(remaining):
                if view_counts[c['view']] >= args.greedy_budget:
                    continue
                gain = float(c['area'][~covered[c['ids']]].sum())
                if gain > best_gain:
                    best, best_gain = i, gain
            if best is None:
                break
            c = remaining.pop(best)
            weights.index_add_(0, c['ids'], c['weights'])
            covered[c['ids']] = True
            view_counts[c['view']] += 1
            selected.append({'view': c['view'], 'box': list(c['box']), 'new_world_area': best_gain})
        key = f'geometry_greedy_{args.greedy_budget}'
        report[key] = dict(metric(weights > 1e-8, valid, area), patches=len(selected), patches_per_view=view_counts,
                           selection='greedy incremental represented world area, <=budget per view; ties sorted by view then box; uses no GT or restored output')
        patches_by_budget[key] = selected
        save_mask(out / f'coverage_{key}.png', weights > 1e-8, atlas_size)
    if args.run_root is not None:
        saved = args.run_root / path.name / 'coverage.png'
        if saved.exists():
            arr = np.array(Image.open(saved).convert('L')) > 127
            reference = torch.from_numpy(arr.reshape(-1))
            report['saved_base_coverage_qa'] = {'path': str(saved), 'differing_texels': int((reference != small).sum()),
                                                'saved_fraction': float((reference & valid).sum() / valid.sum())}
    for label, mask in [('valid', valid), ('camera_visibility', union_visible), ('all_cached_visibility', union_all_cached), ('missing_budget', full & ~small), ('missing_visibility', valid & ~union_visible)]:
        save_mask(out / f'{label}.png', mask, atlas_size)
    report['elapsed_seconds'] = time.time() - started
    (out / 'patches.json').write_text(json.dumps(patches_by_budget, indent=2) + '\n')
    (out / 'coverage_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'object': path.name, 'budgets': report['budgets'], 'visibility': report['reference_camera_visibility_upper_bound'], 'seconds': report['elapsed_seconds']}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=ROOT / 'datasets/surface_detail_v1_p0')
    parser.add_argument('--run-root', type=Path, default=ROOT / 'output/12_surface_detail_v1/p0_overfit_v2')
    parser.add_argument('--out', type=Path, default=ROOT / 'output/12_surface_detail_v1/p0_coverage_audit')
    parser.add_argument('--objects', nargs='+', default=['Crosley_Alarm_Clock_Vintage_Metal', 'Tag_Dishtowel_Basket_Weave_Red_18_x_26', 'Threshold_Porcelain_Teapot_White', 'Sushi_Mat'])
    parser.add_argument('--views', nargs='+', type=int)
    parser.add_argument('--budgets', nargs='+', type=int, default=[12, 24])
    parser.add_argument('--crop', type=int, default=256)
    parser.add_argument('--depth-tolerance', type=float, default=0.0005)
    parser.add_argument('--greedy-budget', type=int, default=12)
    parser.add_argument('--extra-views', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    reports = []
    for name in args.objects:
        reports.append(one_object(args.dataset_root / name, args))
        gc.collect()
    summary = {'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'trainer_sha256': hashlib.sha256((ROOT / 'scripts/train_surface_detail.py').read_bytes()).hexdigest(), 'label_free': True, 'objects': reports}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
