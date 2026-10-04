#!/usr/bin/env python3
"""Export immutable input/label caches for surface-detail P0 diagnostics.

All saved images and dense maps have top-down rows. UV remains OBJ v-up;
source PNGs use the project's legacy bottom-up convention and are flipped once.
P0 uses five recorded official cameras, not the independent P1 camera split.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import kaolin as kal
import nvdiffrast.torch as dr
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.camera_utils import create_cameras, render_textured_mesh
from utils.other_utils import read_ply_xyzrgb


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rgb(path, size=None):
    image = Image.open(path).convert('RGB')
    if size is not None and image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255


def save_rgb(t, path, mask=None):
    arr = (t.detach().cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255 + .5).astype(np.uint8)
    if mask is not None:
        arr = np.concatenate([arr, (mask.cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)], -1)
    Image.fromarray(arr).save(path)


def cpu_cache(d):
    # Keep correspondence and depth FP32; half only appearance conditions.
    half = {'reference', 'normal', 'source', 'source_valid'}
    return {k: (v.detach().cpu().half() if k in half and v.is_floating_point() else v.detach().cpu())
            if torch.is_tensor(v) else v for k, v in d.items()}


def raster_mesh(mesh, vertices, camera, res, ctx):
    ndc = camera.transform(vertices)
    pos = F.pad(ndc, (0, 1), value=1.).unsqueeze(0).contiguous()
    faces = mesh.faces.to(vertices.device).int()
    rast = dr.rasterize(ctx, pos, faces, resolution=[res, res], grad_db=False)[0]
    face_id = rast[0, ..., 3].long() - 1
    mask = face_id >= 0
    uv_idx = mesh.face_uvs_idx.to(vertices.device).int().clone()
    uv_idx[uv_idx < 0] = 0
    uv = dr.interpolate(mesh.uvs.to(vertices.device)[None], rast, uv_idx)[0][0]
    position = dr.interpolate(vertices[None], rast, faces)[0][0]
    normals = F.normalize(torch.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                                     vertices[faces[:, 2]] - vertices[faces[:, 0]], dim=-1), dim=-1)
    normal = normals[face_id.clamp_min(0)] * mask[..., None]
    bary = torch.cat([rast[0, ..., :2], 1 - rast[0, ..., :2].sum(-1, keepdim=True)], -1)
    return {'uv': uv.flip(0), 'position': position.flip(0), 'normal': normal.flip(0).permute(2, 0, 1),
            'mask': mask.flip(0)[None], 'face_id': face_id.flip(0).int(),
            'barycentric': bary.flip(0), 'depth': rast[0, ..., 2].flip(0)[None],
            'camera_matrix': camera.view_projection_matrix()[0],
            'camera_view_matrix': camera.extrinsics.view_matrix()[0]}


def raster_atlas(mesh, vertices, res, ctx):
    faces = mesh.faces.to(vertices.device).int()
    uv_idx = mesh.face_uvs_idx.to(vertices.device).int()
    uvs = mesh.uvs.to(vertices.device)
    pos = torch.cat([uvs * 2 - 1, torch.zeros_like(uvs[:, :1]), torch.ones_like(uvs[:, :1])], -1)[None]
    rast = dr.rasterize(ctx, pos.contiguous(), uv_idx, resolution=[res, res], grad_db=False)[0]
    fid = (rast[0, ..., 3].long() - 1).flip(0)
    position = dr.interpolate(vertices[None], rast, faces)[0][0].flip(0)
    normals = F.normalize(torch.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                                     vertices[faces[:, 2]] - vertices[faces[:, 0]], dim=-1), dim=-1)
    mask = fid >= 0
    normal = normals[fid.clamp_min(0)] * mask[..., None]
    return {'position': position, 'normal': normal.permute(2, 0, 1), 'face_id': fid.int(), 'mask': mask[None], 'valid': mask[None]}


def project(xyz, camera):
    ndc = camera.transform(xyz.reshape(-1, 3)).reshape(*xyz.shape[:-1], 3)
    grid = ndc[..., :2].clone()
    grid[..., 1] *= -1
    return ndc, grid


def raw_projection(points, colors, camera, geom, tolerance=0.0005):
    h, w = geom['mask'].shape[-2:]
    ndc, grid = project(points, camera)
    xy = ((grid + 1) * torch.tensor([w, h], device=points.device) / 2).floor().long()
    inside = ((xy >= 0) & (xy < torch.tensor([w, h], device=points.device))).all(-1)
    xx, yy = xy[:, 0].clamp(0, w - 1), xy[:, 1].clamp(0, h - 1)
    err = ndc[:, 2] - geom['depth'][0, yy, xx]
    visible = inside & geom['mask'][0, yy, xx] & (err.abs() < tolerance)
    ids = yy[visible] * w + xx[visible]
    accum = torch.zeros(h*w, 3, device=points.device)
    counts = torch.zeros(h*w, 1, device=points.device)
    deptherr = torch.zeros(h*w, 1, device=points.device)
    accum.index_add_(0, ids, colors[visible])
    counts.index_add_(0, ids, torch.ones_like(ids[:, None], dtype=torch.float))
    deptherr.index_add_(0, ids, err[visible, None])
    return ((accum / counts.clamp_min(1)).reshape(h, w, 3).permute(2, 0, 1),
            (counts > 0).reshape(1, h, w),
            (deptherr / counts.clamp_min(1)).reshape(1, h, w))


def sample_texture(texture, uv, mask):
    grid = (uv % 1) * 2 - 1
    grid[..., 1] *= -1
    out = F.grid_sample(texture[None], grid[None], align_corners=False, padding_mode='border')[0]
    return out * mask


def reference_conditions(geom, base, points, colors, tree, camera):
    h, w = geom['mask'].shape[-2:]
    valid = geom['mask'][0]
    positions = geom['position'][valid].cpu().numpy()
    distance, idx = tree.query(positions, k=8, workers=4)
    weights = 1 / np.maximum(distance, 1e-4)
    weights /= weights.sum(-1, keepdims=True)
    prior_values = (colors.cpu().numpy()[idx] * weights[..., None]).sum(1)
    prior = torch.zeros(h, w, 3, device=base.device)
    nearest = torch.zeros(h, w, 1, device=base.device)
    density = torch.zeros_like(nearest)
    prior[valid] = torch.as_tensor(prior_values, device=base.device, dtype=torch.float)
    nearest[valid] = torch.as_tensor(np.minimum(distance[:, :1] / .02, 1), device=base.device, dtype=torch.float)
    density[valid] = torch.as_tensor((distance < .02).mean(1, keepdims=True), device=base.device, dtype=torch.float)
    sparse, known, _ = raw_projection(points, colors, camera, geom)
    base_rgb = sample_texture(base, geom['uv'], geom['mask'])
    cond = torch.cat([base_rgb, prior.permute(2, 0, 1), sparse, known.float(),
                      nearest.permute(2, 0, 1), geom['normal'], geom['mask'].float(), density.permute(2, 0, 1)], 0)
    assert cond.shape[0] == 16
    return cond, base_rgb


def source_features(mesh, vertices, points, colors, cams, eyes, files, ctx):
    features, geoms = [], []
    for i, cam in enumerate(cams):
        g = raster_mesh(mesh, vertices, cam, 256, ctx)
        source = rgb(files[f'source_view_{i}']['path']).to(vertices.device).flip(1)
        _, known, depth_error = raw_projection(points, colors, cam, g)
        eye = torch.as_tensor(eyes[i], device=vertices.device, dtype=torch.float)
        direction = F.normalize(eye - g['position'], dim=-1)
        cosine = (g['normal'].permute(1, 2, 0) * direction).sum(-1).abs()[None] * g['mask']
        # Local surface-space pixel footprint, normalized to the canonical 256 view.
        delta = torch.linalg.vector_norm(g['position'][:, 1:] - g['position'][:, :-1], dim=-1)
        footprint = F.pad(delta[None], (0, 1))
        logfoot = torch.log2((footprint * 256).clamp_min(1e-4)).clamp(-8, 8) / 8 * g['mask']
        features.append(torch.cat([source, g['mask'].float(), known.float(), cosine, logfoot, depth_error / .0005], 0))
        geoms.append(g)
    return torch.stack(features), geoms


def label_directory(entry, args, view_id):
    if args.stage == 'p1' and (entry['split'] != 'train' or view_id not in args.train_view_ids):
        return 'labels_eval'
    return 'labels_train'


def export_one(entry, args, ctx):
    started = time.time()
    name = entry['object']; files = entry['files']
    out = Path(args.out_root) / name
    manifest_file = out / 'manifest.json'
    previous = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    if args.append_views and not previous.get('complete'):
        raise RuntimeError('--append-views requires an existing complete object cache')
    if args.append_views and (previous.get('resolution') != args.res or previous.get('atlas_resolution') != args.atlas_res):
        raise RuntimeError('--append-views must retain the original resolutions')
    views_to_export = [v for v in args.view_ids if not (args.append_views and v in previous.get('view_ids', []))]
    combined_view_ids = list(dict.fromkeys(previous.get('view_ids', []) + args.view_ids)) if args.append_views else args.view_ids
    if manifest_file.exists() and not args.overwrite:
        old = json.loads(manifest_file.read_text())
        if old.get('complete') and (old.get('labels_exported') or args.inputs_only) and old.get('view_ids') == args.view_ids and old.get('resolution') == args.res and old.get('atlas_resolution') == args.atlas_res and old.get('exporter_sha256') == sha(__file__) and old.get('label_role_stage', 'p0') == args.stage:
            expected = old.get('input_fingerprints', {})
            matches = all(Path(f['path']).is_file() and sha(f['path']) == f['sha256']
                          for key, f in expected.items() if not (args.inputs_only and key.startswith('gt_')))
            raw = old.get('normalization', {})
            matches &= sha(raw['raw_pc']) == raw['raw_pc_sha256']
            matches &= old.get('split_sha256') == sha(args.split)
            if matches:
                print(f'[skip] complete {name}', flush=True); return old
    if args.append_views:
        for key, info in previous['input_fingerprints'].items():
            if args.inputs_only and key.startswith('gt_'):
                continue
            if sha(info['path']) != info['sha256']:
                raise RuntimeError(f'Cannot append after input changed: {name} {key}')
        if not views_to_export:
            print(f'[skip] no new views {name}', flush=True)
            return previous
    for subdir in ['input', 'geometry_cache', 'previews']:
        (out / subdir).mkdir(parents=True, exist_ok=True)
    if not args.inputs_only:
        for view_id in combined_view_ids:
            (out / label_directory(entry, args, view_id)).mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps({'complete': False, 'object': name}) + '\n')
    fingerprints = {}
    for key, info in files.items():
        if args.inputs_only and key.startswith('gt_'):
            continue
        actual = sha(info['path'])
        if info.get('sha256') and actual != info['sha256']:
            raise RuntimeError(f'Input fingerprint changed: {name} {key}')
        fingerprints[key] = {'path': info['path'], 'sha256': actual}
    device = torch.device('cuda')
    mesh = kal.io.obj.import_mesh(files['geometry']['path'], with_materials=True)
    vertices = mesh.vertices.to(device)
    points_np, colors_np = read_ply_xyzrgb(files['pc']['path'])
    points = torch.as_tensor(points_np, device=device).float()
    colors = torch.as_tensor(colors_np, device=device).float()/255
    raw_path = ROOT/'datasets/google_scanned_objects/pc_ply'/f'{name}.ply'
    raw_points, _ = read_ply_xyzrgb(str(raw_path))
    center = (raw_points.min(0) + raw_points.max(0))/2
    scale = (raw_points.max(0) - raw_points.min(0)).max()
    pc_transform_error = float(np.abs((raw_points-center)/scale - points_np).max())
    if pc_transform_error > 1e-5:
        raise RuntimeError(f'{name}: original PC transform does not match saved PC ({pc_transform_error})')
    base_native = rgb(files['atlas']['path']).to(device)
    base = rgb(files['atlas']['path'], args.atlas_res).to(device)
    source_cams, _, source_eyes, _ = create_cameras(8, 1.6, 256, 'fibonacci_sphere', device)
    all_cams, _, ref_eyes, _ = create_cameras(20, 1.6, args.res, 'self_defined', device)
    source, source_geoms = source_features(mesh, vertices, points, colors, source_cams, source_eyes, files, ctx)
    object_data = {'base_atlas': base.cpu(), 'base_atlas_native': base_native.cpu(), 'source': source,
                   'points_xyz': points, 'points_rgb': colors, 'vertices': vertices, 'faces': mesh.faces,
                   'uvs': mesh.uvs, 'face_uvs_idx': mesh.face_uvs_idx,
                   'source_camera_matrix': torch.stack([c.view_projection_matrix()[0] for c in source_cams])}
    if not args.append_views:
        torch.save(cpu_cache(object_data), out/'input/object.pt')
        atlas = raster_atlas(mesh, vertices, args.atlas_res, ctx)
        torch.save(cpu_cache(atlas), out/'geometry_cache/atlas.pt')
        del atlas
    if not args.inputs_only:
        gt_mesh = kal.io.obj.import_mesh(files['gt_mesh']['path'], with_materials=True)
        gt_vertices = (gt_mesh.vertices.to(device) - torch.as_tensor(center, device=device)) / float(scale)
        gt_images = render_textured_mesh(files['gt_mesh']['path'], [all_cams[i] for i in views_to_export], device,
                                        str(out/'labels_train'), ctx, save=False, vertices=gt_vertices,
                                        normalize_mesh=False, texture_flip_v=False)
    tree = cKDTree(points_np)
    qa = list(previous.get('views', [])) if args.append_views else []
    for seq, view_id in enumerate(views_to_export):
        cam = all_cams[view_id]
        geom = raster_mesh(mesh, vertices, cam, args.res, ctx)
        reference, base_rgb = reference_conditions(geom, base, points, colors, tree, cam)
        grids, valid_sources = [], []
        for sc, sg in zip(source_cams, source_geoms):
            ndc, grid = project(geom['position'], sc)
            sd = F.grid_sample(sg['depth'][None], grid[None], mode='nearest', align_corners=False)[0]
            sm = F.grid_sample(sg['mask'].float()[None], grid[None], mode='nearest', align_corners=False)[0] > .5
            valid = (grid.abs() <= 1).all(-1)[None] & sm & geom['mask'] & ((ndc[..., 2][None] - sd).abs() < .0005)
            grids.append(grid); valid_sources.append(valid)
        geom.update(reference=reference, base_rgb=base_rgb, source_grid=torch.stack(grids), source_valid=torch.stack(valid_sources), view_id=view_id)
        torch.save(cpu_cache(geom), out/f'geometry_cache/view_{view_id:03d}.pt')
        save_rgb(base_rgb, out/f'previews/base_{view_id:03d}.png', geom['mask'])
        save_rgb(reference[3:6], out/f'previews/point_prior_{view_id:03d}.png', geom['mask'])
        row = {'view_id': view_id, 'foreground_pixels': int(geom['mask'].sum()),
               'source_coverage': float((geom['source_valid'].any(0) & geom['mask']).sum()/geom['mask'].sum().clamp_min(1)),
               'point_support_fraction': float(reference[9].sum()/geom['mask'].sum().clamp_min(1))}
        if not args.inputs_only:
            label_dir = out / label_directory(entry, args, view_id)
            gg = raster_mesh(gt_mesh, gt_vertices, cam, args.res, ctx)
            # Geometry QA uses world-space discrepancy and unoriented normal angle.
            # GT normals often have opposite winding, so compare absolute cosine.
            gap = torch.linalg.vector_norm(geom['position'] - gg['position'], dim=-1)[None]
            cosine = (geom['normal'] * gg['normal']).sum(0).abs()[None]
            diagonal = float(torch.linalg.vector_norm(vertices.max(0).values - vertices.min(0).values))
            valid = geom['mask'] & gg['mask'] & (gap < .01*diagonal) & (cosine > math.cos(math.pi/6))
            interior = binary_erosion((geom['mask'] & gg['mask'])[0].cpu().numpy(), iterations=2)
            valid &= torch.as_tensor(interior, device=device)[None]
            coverage = float(valid.sum()/geom['mask'].sum().clamp_min(1))
            accepted = coverage >= .5
            labels = {'target': gt_images[seq].cpu(), 'valid': valid.cpu(), 'gt_mask': gg['mask'].cpu(),
                      'geometry_gap': gap.cpu(), 'normal_cosine_abs': cosine.cpu(), 'accepted': accepted,
                      'reliable_foreground_fraction': coverage}
            torch.save(labels, label_dir/f'view_{view_id:03d}.pt')
            save_rgb(gt_images[seq], label_dir/f'target_{view_id:03d}.png', gg['mask'])
            save_rgb(valid.float().expand(3, -1, -1), label_dir/f'valid_{view_id:03d}.png')
            row.update(reliable_foreground_fraction=coverage, accepted=accepted,
                       baseline_reliable_rgb_mae=float(((base_rgb-gt_images[seq]).abs()*valid).sum()/(valid.sum()*3).clamp_min(1)))
        qa.append(row)
        print(f'[view] {name} {view_id:03d}: {json.dumps(row)}', flush=True)
    normalization = np.eye(4); normalization[:3,:3] /= scale; normalization[:3,3] = -center/scale
    manifest = {'complete': True, 'object': name, 'split': entry['split'], 'stage': 'P1_multioject_train_and_pilot_validation' if args.stage == 'p1' else 'P0_training_only_overfit',
                'label_role_stage': args.stage,
                'train_view_ids': args.train_view_ids if entry['split'] == 'train' else [],
                'label_layout': {str(i): label_directory(entry, args, i) for i in combined_view_ids},
                'resolution': args.res, 'atlas_resolution': args.atlas_res, 'view_ids': combined_view_ids,
                'camera_distribution': 'self_defined20_subset', 'source_distribution': 'fibonacci_sphere8',
                'conventions': {'images': 'top_down', 'uv': 'OBJ_bottom_left_v_up', 'atlas_png': 'top_down_sample_with_negated_v',
                                'gt_texture_flip_v': False, 'source_png_flip_rows': True, 'color': 'RGB_0_1_no_gamma',
                                'raster': 'legacy_NDC_fake_w_1_affine_interpolation', 'grid_sample': 'align_corners_false',
                                'normal_qa': 'unoriented_absolute_dot'},
                'normalization': {'raw_pc_to_saved_frame': normalization.tolist(), 'raw_pc': str(raw_path),
                                  'raw_pc_sha256': sha(raw_path), 'pc_transform_max_error': pc_transform_error,
                                  'recon_and_saved_pc_transform': 'identity',
                                  'GT_transform': 'same_original_PC_affine_not_independent_GT_bbox'},
                'deviations_from_P1': ['P0 selected official views; not 32 independent Fibonacci cameras',
                                       'legacy affine raster interpolation retained to match PointDreamer renderer',
                                       'training GT uses exact original PC affine; official metrics normalize separately',
                                       'GT normal check uses abs dot to tolerate mesh winding',
                                       'P0 PC correspondence uses Euclidean k8 prior and projected depth support'],
                'input_fingerprints': fingerprints, 'exporter_sha256': sha(__file__),
                'split_sha256': sha(args.split), 'elapsed_seconds': time.time()-started,
                'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__), 'views': qa,
                'labels_exported': not args.inputs_only,
                'append_history': previous.get('append_history', []) + ([{'previous_exporter_sha256': previous.get('exporter_sha256'), 'appended_view_ids': views_to_export, 'original_core_tensors_preserved': True}] if args.append_views else [])}
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',default='docs/experiments/surface_detail_split_v1.json')
    p.add_argument('--out-root',default='datasets/surface_detail_v1_p0')
    p.add_argument('--objects',nargs='+')
    p.add_argument('--view-ids',nargs='+',type=int,default=[0,4,9,14,2])
    p.add_argument('--res',type=int,default=1024)
    p.add_argument('--atlas-res',type=int,default=2048)
    p.add_argument('--inputs-only',action='store_true')
    p.add_argument('--stage',choices=['p0','p1'],default='p0')
    p.add_argument('--train-view-ids',nargs='+',type=int,default=[0,4,9,14])
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--append-views',action='store_true',help='Keep existing object/atlas/view caches and append only new camera IDs')
    args=p.parse_args()
    if not all(0 <= i < 20 for i in args.view_ids):
        p.error('view IDs must be 0..19')
    split=json.loads(Path(args.split).read_text())
    selected=args.objects or split['pilot_train']
    lookup={e['object']:e for e in split['objects']}
    if not args.inputs_only and any(lookup[n]['split']=='test' for n in selected):
        p.error('Test labels are blocked in this development exporter; use --inputs-only')
    torch.set_num_threads(4)
    ctx=dr.RasterizeCudaContext(device=torch.device('cuda'))
    results=[]
    with torch.no_grad():
        for name in selected:
            results.append(export_one(lookup[name],args,ctx))
    Path(args.out_root).mkdir(parents=True,exist_ok=True)
    complete = [json.loads(path.read_text()) for path in sorted(Path(args.out_root).glob('*/manifest.json'))]
    (Path(args.out_root)/'export_summary.json').write_text(json.dumps(complete,indent=2,ensure_ascii=False)+'\n')
    print(f'[done] {len(results)} objects -> {args.out_root}',flush=True)

if __name__=='__main__':
    main()
