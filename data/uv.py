"""Build UV model inputs from PointDreamer textures, geometry and measured point colors."""
import hashlib
import numpy as np
from PIL import Image
import torch
import trimesh
from utils.projection import UVObservations, project_points_to_uv
from utils.other_utils import read_ply_xyzrgb


def build_uv_input(texture, operator, colors, confidence, foreground):
    if texture.shape != (3, operator.size, operator.size) or foreground.shape != (1, operator.size, operator.size):
        raise ValueError('Invalid atlas or foreground shape')
    if colors.shape != (len(operator.indices), 3) or confidence.shape != (len(colors),):
        raise ValueError('Invalid observations')
    if (not all(torch.isfinite(x).all() for x in (texture, colors, confidence))
            or texture.min() < 0 or texture.max() > 1 or colors.min() < 0 or colors.max() > 1
            or confidence.min() <= 0 or confidence.max() > 1 or foreground.dtype != torch.bool):
        raise ValueError('Invalid input values')
    weights = operator.adjoint(confidence[:, None])
    known = (weights > 0) & foreground
    sparse = operator.adjoint(colors*confidence[:, None])/weights.clamp_min(1e-8)
    sparse = torch.where(known, sparse, 0.)
    return torch.cat((texture, sparse, known.float(), foreground.float()), 0)


def raster_uv_geometry(vertices, faces, uvs, size, context):
    import nvdiffrast.torch as dr
    clip = torch.cat((uvs*2-1, torch.zeros_like(uvs[:, :1]), torch.ones_like(uvs[:, :1])), 1)
    rast, _ = dr.rasterize(context, clip[None].contiguous(), faces.int(), resolution=[size, size])
    positions, _ = dr.interpolate(vertices[None].contiguous(), rast, faces.int())
    return positions[0], (rast[0, ..., 3] > 0)[None]


def input_hashes(models, points):
    paths = [models/f'model_normalized{s}' for s in ('.obj', '.mtl', '.png')] + [points]
    return {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def load_point_observations(points, raw_points=None):
    xyz, rgb = read_ply_xyzrgb(str(points))
    if raw_points is not None:
        raw_xyz, rgb = read_ply_xyzrgb(str(raw_points))
        np.testing.assert_allclose((raw_xyz-(raw_xyz.min(0)+raw_xyz.max(0))/2)/np.ptp(raw_xyz, axis=0).max(), xyz, atol=1e-6)
    if xyz.shape != (30000, 3) or rgb.shape != xyz.shape: raise ValueError('Expected 30k XYZRGB')
    if not np.isfinite(xyz).all() or not np.isfinite(rgb).all(): raise ValueError('Nonfinite observations')
    return xyz, rgb


def load_uv_input(models, points, context, raw_points=None):
    mesh = trimesh.load(models/'model_normalized.obj', process=False)
    xyz, rgb = load_point_observations(points, raw_points)
    uv, distance, _ = project_points_to_uv(mesh.vertices, mesh.faces, mesh.visual.uv, mesh.faces, xyz)
    operator = UVObservations(torch.tensor(uv, device='cuda'), 1024)
    array = np.array(Image.open(models/'model_normalized.png').convert('RGB'))
    if array.shape != (1024, 1024, 3): raise ValueError('Expected original 1024 atlas')
    texture = torch.tensor(array[::-1].copy(), device='cuda').float().permute(2, 0, 1)/255
    colors = torch.tensor(rgb, device='cuda').float()/255
    confidence = torch.tensor(np.exp(-(distance/.01)**2).clip(.05, 1), device='cuda')
    vertices = torch.tensor(np.asarray(mesh.vertices), device='cuda').float()
    faces = torch.tensor(np.asarray(mesh.faces), device='cuda').int()
    uvs = torch.tensor(np.asarray(mesh.visual.uv), device='cuda').float()
    positions, foreground = raster_uv_geometry(vertices, faces, uvs, 1024, context)
    inputs = build_uv_input(texture, operator, colors, confidence, foreground)
    low, high = vertices.min(0).values, vertices.max(0).values
    hashes = input_hashes(models, points)
    if raw_points is not None:
        hashes[str(raw_points.resolve())] = hashlib.sha256(raw_points.read_bytes()).hexdigest()
    return {'input': inputs, 'positions': (positions-(high+low)/2)/(high-low).max(),
            'operator': operator, 'colors': colors, 'confidence': confidence,
            'audit': {'GT_in_inference': False, 'source_sha256': hashes,
                      'foreground_texels': int(foreground.sum()), 'observed_texels': int(inputs[6].sum()),
                      'point_distance_quantiles': np.quantile(distance, [0, .5, .9, .99, 1]).tolist()}}
