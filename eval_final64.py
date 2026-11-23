"""Official Final-64 frozen test evaluation for AnchorTex (173 Smooth-Sharp, POCO & +NKSR) vs PointDreamer."""
import json
from pathlib import Path
import shutil
import sys
import time

import lpips
import nvdiffrast.torch as dr
import numpy as np
from PIL import Image
import torch
import trimesh

ROOT = Path(__file__).resolve().parent
RUNTIME = Path('/media/data2/liyh/AnchorTex/runtime')
sys.path.insert(0, str(ROOT))

from data.splits import independent_names
from data.uv import build_uv_input, raster_uv_geometry
from evaluation.metrics import render, score, views
import inference.surface as surf_mod
from inference.surface import ColorField, RES, Surface, save_mesh
from models.restormer import UVResidualRestormer
from utils.camera_utils import create_cameras
from utils.files import save_json
from utils.geometry import normalized, refine_vertices
from utils.harmonic import read_obj_mesh
from utils.metric_utils.fid import (
    calculate_frechet_distance,
    calculate_stats,
    forward_inception_batch,
    init_inception,
)
from utils.other_utils import read_ply_xyzrgb
from utils.projection import UVObservations, project_points_to_uv


def write_refined_obj(src_obj: Path, dst_obj: Path, new_vertices: np.ndarray):
    """Replace only 'v ' lines in an OBJ file, preserving exact faces, UVs, and material refs."""
    idx = 0
    lines = []
    with src_obj.open() as f:
        for line in f:
            if line.startswith('v '):
                vx, vy, vz = new_vertices[idx]
                lines.append(f'v {vx:.8f} {vy:.8f} {vz:.8f}\n')
                idx += 1
            else:
                lines.append(line)
    assert idx == len(new_vertices), (idx, len(new_vertices))
    dst_obj.write_text(''.join(lines))


def main():
    DATA = RUNTIME / 'datasets/gso_independent_v1'
    PD_BASE = RUNTIME / 'runs/independent_test_baseline_v1'
    NKSR_RUN = RUNTIME / 'runs/independent_test_nksr_detail1_v1'
    OUT = RUNTIME / 'runs/final64_test_results_v1'
    OUT.mkdir(parents=True, exist_ok=True)

    split = json.loads((DATA / 'split.json').read_text())
    names = independent_names(split, 'test')
    assert len(names) == 64
    assert json.loads((PD_BASE / 'complete.json').read_text())['objects'] == 64

    ctx = dr.RasterizeCudaContext(device='cuda')
    lpips_fn = lpips.LPIPS(net='vgg', verbose=False).cuda().eval()
    inception = init_inception().cuda().eval()
    cams_1024, *_ = create_cameras(num_views=20, distance=1.6, res=1024, device='cuda', distribution='self_defined')

    # Load frozen final checkpoints (zero tuning on test!)
    s1_model = ColorField().cuda().eval()
    s1_model.load_state_dict(
        torch.load(ROOT / 'output/diffusionnet_pilot_v2/best.pt', map_location='cpu', weights_only=True)['model'],
        strict=True,
    )
    s2_model = UVResidualRestormer(pretrained=False).cuda().eval().requires_grad_(False)
    s2_ckpt = torch.load(
        RUNTIME / 'runs/surface_uv_smooth_sharp_173_v1/latest.pt', map_location='cpu', weights_only=True
    )
    s2_model.load_state_dict(s2_ckpt['model'], strict=True)
    print(f'Loaded frozen final weights: DiffusionNet v2 + Smooth-Sharp 173 (step {s2_ckpt["step"]})', flush=True)

    feats = {'gt': [], 'pd': [], 'poco': [], 'nksr': []}
    per_obj = {}
    times_pd, times_s1, times_s2, times_nksr_refine = [], [], [], []

    for idx, name in enumerate(names, 1):
        pd_complete = json.loads((PD_BASE / 'meshes' / name / 'complete.json').read_text())
        times_pd.append(float(pd_complete['seconds']))

        poco_models = OUT / 'poco' / name / 'models'
        nksr_models = OUT / 'nksr' / name / 'models'

        if not (poco_models / 'model_normalized.png').exists() or not (nksr_models / 'model_normalized.png').exists():
            xyz, rgb = read_ply_xyzrgb(str(DATA / 'test_inputs' / f'{name}.ply'))
            xyz = ((xyz - (xyz.min(0) + xyz.max(0)) / 2.0) / np.ptp(xyz, axis=0).max()).astype(np.float32)
            rgb01 = (rgb / 255.0).astype(np.float32)

            # Stage 1: Harmonic + DiffusionNet v2
            t0 = time.monotonic()
            old_base = surf_mod.BASELINE
            surf_mod.BASELINE = PD_BASE
            try:
                surf = Surface(name, ctx, custom_points=(xyz, rgb01))
            finally:
                surf_mod.BASELINE = old_base
            with torch.no_grad():
                latent = s1_model.encode(surf)
                rows, cols = surf.mask.nonzero(as_tuple=True)
                s1_tex = torch.zeros((3, RES, RES), device='cuda')
                for r, c in zip(rows.split(8192), cols.split(8192)):
                    q = tuple(x.cuda() for x in surf.queries(r, c))
                    s1_tex[:, r, c] = s1_model.query(surf, latent, q).clamp(0, 1).T
            s1_dir = OUT / 'stage1' / name / 'models'
            s1_saved = save_mesh(s1_tex, surf.mask[None], PD_BASE / 'meshes' / name / 'models', s1_dir)
            t_s1 = time.monotonic() - t0
            times_s1.append(t_s1)

            # Stage 2: Native 1024 UV Smooth-Sharp Restormer
            t1 = time.monotonic()
            mesh = trimesh.load(s1_dir / 'model_normalized.obj', process=False)
            uv, dist, _ = project_points_to_uv(mesh.vertices, mesh.faces, mesh.visual.uv, mesh.faces, xyz)
            op = UVObservations(torch.tensor(uv, device='cuda'), RES)
            colors_t = torch.tensor(rgb01, device='cuda').float()
            conf_t = torch.tensor(np.exp(-(dist / 0.01) ** 2).clip(0.05, 1.0), device='cuda').float()
            verts_t = torch.tensor(np.asarray(mesh.vertices), device='cuda').float()
            faces_t = torch.tensor(np.asarray(mesh.faces), device='cuda').int()
            uvs_t = torch.tensor(np.asarray(mesh.visual.uv), device='cuda').float()
            _, fg = raster_uv_geometry(verts_t, faces_t, uvs_t, RES, ctx)
            inp = build_uv_input(s1_saved, op, colors_t, conf_t, fg)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                pred = s2_model(inp[None])[0].float().clamp(0, 1)
            save_mesh(pred, fg, s1_dir, poco_models)
            t_s2 = time.monotonic() - t1
            times_s2.append(t_s2)

            # Bounded NKSR vertex refinement (exact topology & UV preserved)
            t2 = time.monotonic()
            guide = trimesh.load(NKSR_RUN / '30k' / name / 'nksr/models/model_normalized.ply', process=False)
            src_v, src_f, _, _ = read_obj_mesh(poco_models / 'model_normalized.obj')
            src_v = src_v.astype(np.float64)
            src_f = src_f.astype(np.int64)
            g_v = np.asarray(guide.vertices, dtype=np.float64)
            g_f = np.asarray(guide.faces, dtype=np.int64)
            refined_v, _ = refine_vertices(src_v, src_f, g_v, g_f)
            nksr_models.mkdir(parents=True, exist_ok=True)
            write_refined_obj(poco_models / 'model_normalized.obj', nksr_models / 'model_normalized.obj', refined_v)
            shutil.copy2(poco_models / 'model_normalized.mtl', nksr_models / 'model_normalized.mtl')
            shutil.copy2(poco_models / 'model_normalized.png', nksr_models / 'model_normalized.png')
            times_nksr_refine.append(time.monotonic() - t2)

        # Render 20 views at 1024x1024 (official protocol)
        gt_r = PD_BASE / 'rendered/gt' / name
        if not (gt_r / 'albedo_020.png').exists():
            render(DATA / 'test_meshes' / name / 'meshes/model.obj', gt_r, cams_1024, ctx)
        pd_r = PD_BASE / 'rendered/pred' / name
        if not (pd_r / 'albedo_020.png').exists():
            render(PD_BASE / 'meshes' / name / 'models/model_normalized.obj', pd_r, cams_1024, ctx)
        poco_r = OUT / 'poco' / name / 'rendered'
        if not (poco_r / 'albedo_020.png').exists():
            render(poco_models / 'model_normalized.obj', poco_r, cams_1024, ctx)
        nksr_r = OUT / 'nksr' / name / 'rendered'
        if not (nksr_r / 'albedo_020.png').exists():
            render(nksr_models / 'model_normalized.obj', nksr_r, cams_1024, ctx)

        gt_imgs, _ = views(gt_r)
        pd_imgs, _ = views(pd_r)
        poco_imgs, _ = views(poco_r)
        nksr_imgs, _ = views(nksr_r)

        per_obj[name] = {
            'pd': score(gt_imgs, pd_imgs, lpips_fn),
            'poco': score(gt_imgs, poco_imgs, lpips_fn),
            'nksr': score(gt_imgs, nksr_imgs, lpips_fn),
        }
        with torch.no_grad():
            feats['gt'].append(forward_inception_batch(inception, torch.tensor(gt_imgs).float().cuda()))
            feats['pd'].append(forward_inception_batch(inception, torch.tensor(pd_imgs).float().cuda()))
            feats['poco'].append(forward_inception_batch(inception, torch.tensor(poco_imgs).float().cuda()))
            feats['nksr'].append(forward_inception_batch(inception, torch.tensor(nksr_imgs).float().cuda()))

        mp, mn = per_obj[name]['pd'], per_obj[name]['nksr']
        if idx % 8 == 0 or idx == 64:
            print(
                f'[{idx:2d}/64] {name[:30]:30s} PD={mp["PSNR"]:.2f}/{mp["LPIPS"]:.4f} '
                f'-> Ours+NKSR={mn["PSNR"]:.2f}/{mn["LPIPS"]:.4f}',
                flush=True,
            )

    gt_mu, gt_sig = calculate_stats(np.concatenate(feats['gt'], axis=0))
    means = {}
    for key in ('pd', 'poco', 'nksr'):
        mu, sig = calculate_stats(np.concatenate(feats[key], axis=0))
        m = {k: float(np.mean([per_obj[n][key][k] for n in names])) for k in ('PSNR', 'SSIM', 'LPIPS')}
        m['FID'] = float(calculate_frechet_distance(gt_mu, gt_sig, mu, sig))
        if key != 'pd':
            m['wins_vs_pd'] = {
                'PSNR': sum(per_obj[n][key]['PSNR'] > per_obj[n]['pd']['PSNR'] for n in names),
                'SSIM': sum(per_obj[n][key]['SSIM'] > per_obj[n]['pd']['SSIM'] for n in names),
                'LPIPS': sum(per_obj[n][key]['LPIPS'] < per_obj[n]['pd']['LPIPS'] for n in names),
            }
        means[key] = m

    timing = {
        'pd_mean_sec': float(np.mean(times_pd)),
        'ours_stage1_mean_sec': float(np.mean(times_s1)) if times_s1 else 0.0,
        'ours_stage2_mean_sec': float(np.mean(times_s2)) if times_s2 else 0.0,
        'ours_nksr_refine_mean_sec': float(np.mean(times_nksr_refine)) if times_nksr_refine else 0.0,
        'ours_texture_total_mean_sec': float(np.mean(times_s1) + np.mean(times_s2)) if times_s1 else 0.0,
    }
    print('\n=== FINAL 64 FROZEN TEST SUMMARY ===')
    print(json.dumps({'means': means, 'timing': timing}, indent=2), flush=True)
    save_json(OUT / 'summary.json', {'n_objects': 64, 'means': means, 'timing': timing, 'per_object': per_obj})


if __name__ == '__main__':
    main()
