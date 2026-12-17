"""Official Final-64 frozen test evaluation for Single-Network Conditional Flow Matching (Zero DiffusionNet, Zero NKSR)."""
import json
from pathlib import Path
import shutil
import sys
import time

import lpips
import nvdiffrast.torch as dr
import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parent
RUNTIME = Path('/media/data2/liyh/AnchorTex/runtime')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.splits import independent_names
from data.uv import build_uv_input, raster_uv_geometry
from evaluation.metrics import render, score, views
from inference.surface import RES, save_mesh
from models.flow import UVBridgeFlow
from utils.camera_utils import create_cameras
from utils.files import save_json
from utils.geometry import refine_vertices_from_points
from utils.harmonic import read_obj_mesh
from utils.metric_utils.fid import (
    calculate_frechet_distance,
    calculate_stats,
    forward_inception_batch,
    init_inception,
)
from utils.other_utils import read_ply_xyzrgb
from utils.projection import UVObservations, project_points_to_uv
from utils.surface_init import bake_surface_initial_uv


def write_refined_obj(src_obj: Path, dst_obj: Path, new_vertices: np.ndarray):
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
    OUT = RUNTIME / 'runs/c2f_flow_v3_final64'
    OUT.mkdir(parents=True, exist_ok=True)

    split = json.loads((DATA / 'split.json').read_text())
    names = independent_names(split, 'test')
    assert len(names) == 64

    ctx = dr.RasterizeCudaContext(device='cuda')
    lpips_fn = lpips.LPIPS(net='vgg', verbose=False).cuda().eval()
    inception = init_inception().cuda().eval()
    cams_1024, *_ = create_cameras(num_views=20, distance=1.6, res=1024, device='cuda', distribution='self_defined')

    ckpt = torch.load(ROOT / 'output/uv_flow_173/latest.pt', map_location='cpu', weights_only=True)
    flow_model = UVBridgeFlow().cuda().eval().requires_grad_(False)
    flow_model.load_state_dict(ckpt['model'], strict=True)
    print(f'Loaded single neural network UVBridgeFlow (step {ckpt["step"]}) — Zero DiffusionNet, Zero NKSR', flush=True)

    feats = {'gt': [], 'pd': [], 'poco': [], 'point_refined': []}
    per_obj = {}
    t_inits, t_flows, t_refs = [], [], []

    for idx, name in enumerate(names, 1):
        pd_mesh_dir = PD_BASE / 'meshes' / name
        src_models = pd_mesh_dir / 'models'
        poco_m = OUT / 'poco' / name / 'models'
        ptref_m = OUT / 'point_refined' / name / 'models'

        if not (poco_m / 'model_normalized.png').exists() or not (ptref_m / 'model_normalized.obj').exists():
            xyz, rgb = read_ply_xyzrgb(str(pd_mesh_dir / 'input_pc.ply'))
            xyz = xyz.astype(np.float32)
            rgb01 = (rgb / 255.0 if rgb.max() > 1.5 else rgb).astype(np.float32)

            torch.cuda.synchronize()
            t0 = time.monotonic()
            x_0, _ = bake_surface_initial_uv(src_models / 'model_normalized.obj', xyz, rgb01, ctx, res=RES)
            torch.cuda.synchronize()
            t_inits.append(time.monotonic() - t0)

            t1 = time.monotonic()
            mesh = trimesh.load(src_models / 'model_normalized.obj', process=False)
            uv, dist, _ = project_points_to_uv(mesh.vertices, mesh.faces, mesh.visual.uv, mesh.faces, xyz)
            op = UVObservations(torch.tensor(uv, device='cuda'), RES)
            colors_t = torch.tensor(rgb01, device='cuda').float()
            conf_t = torch.tensor(np.exp(-(dist / 0.01) ** 2).clip(0.05, 1.0), device='cuda').float()
            verts_t = torch.tensor(np.asarray(mesh.vertices), device='cuda').float()
            faces_t = torch.tensor(np.asarray(mesh.faces), device='cuda').int()
            uvs_t = torch.tensor(np.asarray(mesh.visual.uv), device='cuda').float()
            _, fg = raster_uv_geometry(verts_t, faces_t, uvs_t, RES, ctx)
            cond = build_uv_input(x_0.clamp(0.0, 1.0), op, colors_t, conf_t, fg)[None]

            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                pred = flow_model.sample_ode(cond, steps=4)[0].float().clamp(0.0, 1.0)
            torch.cuda.synchronize()
            t_flows.append(time.monotonic() - t1)

            save_mesh(pred, fg, src_models, poco_m)

            t2 = time.monotonic()
            v_poco, f_poco, _, _ = read_obj_mesh(poco_m / 'model_normalized.obj')
            v_ref, _ = refine_vertices_from_points(v_poco, f_poco, xyz)
            t_refs.append(time.monotonic() - t2)

            ptref_m.mkdir(parents=True, exist_ok=True)
            shutil.copy2(poco_m / 'model_normalized.mtl', ptref_m / 'model_normalized.mtl')
            shutil.copy2(poco_m / 'model_normalized.png', ptref_m / 'model_normalized.png')
            write_refined_obj(poco_m / 'model_normalized.obj', ptref_m / 'model_normalized.obj', v_ref)

        gt_imgs, _ = views(PD_BASE / 'rendered/gt' / name)
        pd_imgs, _ = views(PD_BASE / 'rendered/pred' / name)
        poco_r = OUT / 'poco' / name / 'rendered'
        if not (poco_r / 'albedo_020.png').exists():
            render(poco_m / 'model_normalized.obj', poco_r, cams_1024, ctx)
        ptref_r = OUT / 'point_refined' / name / 'rendered'
        if not (ptref_r / 'albedo_020.png').exists():
            render(ptref_m / 'model_normalized.obj', ptref_r, cams_1024, ctx)

        poco_imgs, _ = views(poco_r)
        ptref_imgs, _ = views(ptref_r)

        per_obj[name] = {
            'pd': score(gt_imgs, pd_imgs, lpips_fn),
            'poco': score(gt_imgs, poco_imgs, lpips_fn),
            'point_refined': score(gt_imgs, ptref_imgs, lpips_fn),
        }
        with torch.no_grad():
            feats['gt'].append(forward_inception_batch(inception, torch.tensor(gt_imgs).float().cuda()))
            feats['pd'].append(forward_inception_batch(inception, torch.tensor(pd_imgs).float().cuda()))
            feats['poco'].append(forward_inception_batch(inception, torch.tensor(poco_imgs).float().cuda()))
            feats['point_refined'].append(forward_inception_batch(inception, torch.tensor(ptref_imgs).float().cuda()))

        if idx % 16 == 0 or idx == 64:
            print(
                f'[{idx:2d}/64] {name[:28]:28s} PD={per_obj[name]["pd"]["PSNR"]:.2f}/{per_obj[name]["pd"]["LPIPS"]:.4f} '
                f'-> Flow+PtRef={per_obj[name]["point_refined"]["PSNR"]:.2f}/{per_obj[name]["point_refined"]["LPIPS"]:.4f}',
                flush=True,
            )

    gt_mu, gt_sig = calculate_stats(np.concatenate(feats['gt'], axis=0))
    means = {}
    for key in ('pd', 'poco', 'point_refined'):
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

    # POCO and xatlas are not run here; meshes are the precomputed PointDreamer geometry.
    texture_sec = float(np.mean(t_inits) + np.mean(t_flows)) if t_inits else 0.0
    refinement_sec = float(np.mean(t_refs)) if t_refs else 0.0
    timing = {
        'surface_init_sec': float(np.mean(t_inits)) if t_inits else 0.0,
        'flow_4step_sec': float(np.mean(t_flows)) if t_flows else 0.0,
        'geometry_uv_sec': None,
        'texture_sec': texture_sec,
        'refinement_sec': refinement_sec,
        'total_sec': texture_sec + refinement_sec,
    }
    print(json.dumps({'means': means, 'timing': timing}, indent=2), flush=True)
    save_json(OUT / 'summary.json', {'n_objects': 64, 'means': means, 'timing': timing, 'per_object': per_obj})


if __name__ == '__main__':
    main()
