"""AnchorTex standalone demo: reconstruct a 1024x1024 UV textured mesh from a colored point cloud (.ply)."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import nvdiffrast.torch as dr
import torch
import trimesh

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'models/POCO') not in sys.path:
    sys.path.insert(0, str(ROOT / 'models/POCO'))

from data.uv import build_uv_input, raster_uv_geometry
from inference.surface import ColorField, RES, Surface, save_mesh
from models.get3d.extract_texture_map import xatlas_uvmap_w_face_id
from models.get3d.get3d_utils.utils_3d import savemeshtes2
from models.POCO.generate_1 import POCO_config, POCO_get_geo, create_POCO_network
from models.restormer import UVResidualRestormer
from utils.geometry import refine_vertices_from_points
from utils.harmonic import read_obj_mesh
from utils.other_utils import read_ply_xyzrgb, save_colored_pc_ply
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


def reconstruct_one(
    pc_file: Path,
    out_dir: Path,
    poco_net,
    s1_model: ColorField,
    s2_model: UVResidualRestormer,
    ctx: dr.RasterizeCudaContext,
    refine: bool = True,
    is_noisy: bool = False,
):
    name = pc_file.stem
    obj_out = out_dir / name
    geo_dir = obj_out / 'geo'
    models_dir = obj_out / 'models'
    geo_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()

    # 1. Load & normalize colored point cloud
    xyz, rgb = read_ply_xyzrgb(str(pc_file))
    if len(xyz) > 30000:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(xyz), size=30000, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    xyz = ((xyz - (xyz.min(0) + xyz.max(0)) / 2.0) / np.ptp(xyz, axis=0).max()).astype(np.float32)
    rgb01 = (rgb / 255.0 if rgb.max() > 1.5 else rgb).astype(np.float32)
    save_colored_pc_ply(xyz, rgb01, str(obj_out / 'input_pc.ply'))

    # 2. Geometry (POCO) + UV unwrap (xatlas)
    t0 = time.monotonic()
    xyz_t = torch.from_numpy(xyz).cuda()
    vertices, faces = POCO_get_geo(
        POCO_config,
        xyz_t,
        poco_net,
        savedir_mesh_root=str(geo_dir),
        object_name=f'{name}_untextured',
        is_noisy=is_noisy,
    )
    uvs, mesh_tex_idx, _, _, _ = xatlas_uvmap_w_face_id(ctx, vertices, faces, resolution=RES)
    init_obj = models_dir / 'model_normalized.obj'
    savemeshtes2(
        vertices.detach().cpu().numpy(),
        uvs.detach().cpu().numpy(),
        faces.detach().cpu().numpy(),
        mesh_tex_idx.detach().cpu().numpy(),
        str(init_obj),
    )
    t_geo = time.monotonic() - t0

    # 3. Stage 1: Harmonic surface diffusion + DiffusionNet v2
    t1 = time.monotonic()
    surf = Surface(name, ctx, custom_points=(xyz, rgb01), obj_path=init_obj)
    with torch.no_grad():
        latent = s1_model.encode(surf)
        rows, cols = surf.mask.nonzero(as_tuple=True)
        s1_tex = torch.zeros((3, RES, RES), device='cuda')
        for r, c in zip(rows.split(8192), cols.split(8192)):
            q = tuple(x.cuda() for x in surf.queries(r, c))
            s1_tex[:, r, c] = s1_model.query(surf, latent, q).clamp(0, 1).T
    s1_dir = obj_out / 'stage1' / 'models'
    s1_saved = save_mesh(s1_tex, surf.mask[None], models_dir, s1_dir)
    t_s1 = time.monotonic() - t1

    # 4. Stage 2: Native 1024x1024 UV Smooth-Sharp Restormer
    t2 = time.monotonic()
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
    save_mesh(pred, fg, s1_dir, models_dir)
    t_s2 = time.monotonic() - t2

    # 5. Optional 13ms point-anchored bounded vertex refinement
    t_ref = 0.0
    if refine:
        t3 = time.monotonic()
        src_v, src_f, _, _ = read_obj_mesh(models_dir / 'model_normalized.obj')
        refined_v, info = refine_vertices_from_points(src_v, src_f, xyz)
        write_refined_obj(models_dir / 'model_normalized.obj', models_dir / 'model_normalized.obj', refined_v)
        t_ref = time.monotonic() - t3

    t_total = time.monotonic() - t_all
    print(
        f'[AnchorTex] {name}: geo+uv={t_geo:.2f}s | stage1={t_s1:.2f}s | stage2={t_s2:.2f}s | '
        f'refine={t_ref * 1000:.1f}ms | total={t_total:.2f}s -> {models_dir / "model_normalized.obj"}',
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description='AnchorTex single-object or directory reconstruction demo')
    parser.add_argument('--pc_file', type=Path, required=True, help='Input colored point cloud (.ply) or directory')
    parser.add_argument('--out', type=Path, default=Path('output/demo'), help='Output directory')
    parser.add_argument(
        '--stage1_ckpt',
        type=Path,
        default=ROOT / 'output/diffusionnet_pilot_v2/best.pt',
        help='Stage 1 DiffusionNet v2 checkpoint',
    )
    parser.add_argument(
        '--stage2_ckpt',
        type=Path,
        default=ROOT / 'output/stage2_smooth_sharp_173/latest.pt',
        help='Stage 2 Smooth-Sharp UV Restormer checkpoint',
    )
    parser.add_argument('--no-refine', action='store_true', help='Disable 13ms point-anchored vertex refinement')
    parser.add_argument('--noisy', action='store_true', help='Enable POCO noisy point cloud mode')
    args = parser.parse_args()

    if args.pc_file.is_dir():
        pc_files = sorted(args.pc_file.glob('*.ply'))
    else:
        pc_files = [args.pc_file]
    if not pc_files:
        raise FileNotFoundError(f'No .ply files found at {args.pc_file}')

    ctx = dr.RasterizeCudaContext(device='cuda')
    poco_net = create_POCO_network(POCO_config)

    s1_model = ColorField().cuda().eval()
    s1_model.load_state_dict(torch.load(args.stage1_ckpt, map_location='cpu', weights_only=True)['model'], strict=True)

    s2_model = UVResidualRestormer(pretrained=False).cuda().eval().requires_grad_(False)
    s2_model.load_state_dict(torch.load(args.stage2_ckpt, map_location='cpu', weights_only=True)['model'], strict=True)

    for pc in pc_files:
        reconstruct_one(
            pc_file=pc,
            out_dir=args.out,
            poco_net=poco_net,
            s1_model=s1_model,
            s2_model=s2_model,
            ctx=ctx,
            refine=not args.no_refine,
            is_noisy=args.noisy,
        )


if __name__ == '__main__':
    main()
