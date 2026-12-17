"""AnchorTex standalone demo: reconstruct a 1024x1024 UV textured mesh from a colored point cloud (.ply) via Single-Network Conditional Flow Matching."""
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
from inference.surface import RES, save_mesh
from models.flow import UVBridgeFlow
from models.get3d.extract_texture_map import xatlas_uvmap_w_face_id
from models.get3d.get3d_utils.utils_3d import savemeshtes2
from models.POCO.generate_1 import POCO_config, POCO_get_geo, create_POCO_network
from utils.geometry import refine_vertices_from_points
from utils.harmonic import read_obj_mesh
from utils.other_utils import read_ply_xyzrgb, save_colored_pc_ply
from utils.projection import UVObservations, project_points_to_uv
from utils.surface_init import bake_surface_initial_uv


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
    flow_model: UVBridgeFlow,
    ctx: dr.RasterizeCudaContext,
    ode_steps: int = 4,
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

    # 3. Parameter-free 3D Surface Color Initialization -> Coarse UV X_0 (Zero DiffusionNet!)
    torch.cuda.synchronize()
    t1 = time.monotonic()
    x_0, _ = bake_surface_initial_uv(init_obj, xyz, rgb01, ctx, res=RES)
    torch.cuda.synchronize()
    t_init = time.monotonic() - t1

    # 4. Single-Network Conditional Flow Matching -> High-Res 1024x1024 UV X_1
    t2 = time.monotonic()
    mesh = trimesh.load(init_obj, process=False)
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
        pred = flow_model.sample_ode(cond, steps=ode_steps)[0].float().clamp(0.0, 1.0)
    save_mesh(pred, fg, models_dir, models_dir)
    torch.cuda.synchronize()
    t_flow = time.monotonic() - t2

    # 5. Optional bounded point-constrained vertex refinement
    t_ref = 0.0
    if refine:
        t3 = time.monotonic()
        src_v, src_f, _, _ = read_obj_mesh(init_obj)
        refined_v, _ = refine_vertices_from_points(src_v, src_f, xyz)
        write_refined_obj(init_obj, init_obj, refined_v)
        t_ref = time.monotonic() - t3

    t_total = time.monotonic() - t_all
    print(
        f'[AnchorTex] {name}: geo+uv={t_geo:.2f}s | surf_init={t_init:.2f}s | flow_{ode_steps}step={t_flow:.2f}s | '
        f'refine={t_ref * 1000:.1f}ms | total={t_total:.2f}s -> {init_obj}',
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description='AnchorTex single-network Conditional Flow Matching demo')
    parser.add_argument('--pc_file', type=Path, required=True, help='Input colored point cloud (.ply) or directory')
    parser.add_argument('--out', type=Path, default=Path('output/demo'), help='Output directory')
    parser.add_argument(
        '--flow_ckpt',
        type=Path,
        default=ROOT / 'output/uv_flow_173/latest.pt',
        help='Conditional UV Flow Matching checkpoint',
    )
    parser.add_argument('--ode_steps', type=int, default=4, help='Number of Euler ODE integration steps (1, 2, 4, or 8)')
    parser.add_argument('--no-refine', action='store_true', help='Disable point-constrained vertex refinement')
    parser.add_argument('--noisy', action='store_true', help='Enable POCO noisy point cloud mode')
    args = parser.parse_args()

    pc_files = sorted(args.pc_file.glob('*.ply')) if args.pc_file.is_dir() else [args.pc_file]
    if not pc_files:
        raise FileNotFoundError(f'No .ply files found at {args.pc_file}')

    ctx = dr.RasterizeCudaContext(device='cuda')
    poco_net = create_POCO_network(POCO_config)

    flow_model = UVBridgeFlow().cuda().eval().requires_grad_(False)
    flow_model.load_state_dict(torch.load(args.flow_ckpt, map_location='cpu', weights_only=True)['model'], strict=True)

    for pc in pc_files:
        reconstruct_one(
            pc_file=pc,
            out_dir=args.out,
            poco_net=poco_net,
            flow_model=flow_model,
            ctx=ctx,
            ode_steps=args.ode_steps,
            refine=not args.no_refine,
            is_noisy=args.noisy,
        )


if __name__ == '__main__':
    main()
