"""Zero-network 3D surface color initialization (Harmonic propagation + geodesic-aware 3D kernel).

Computes a seamless, hole-free 1024x1024 initial UV map X_0 directly on the 3D triangle mesh
in < 0.8s without DiffusionNet or spectral eigendecomposition, serving as the source distribution
for Conditional UV Flow Matching.
"""
from pathlib import Path
import numpy as np
import nvdiffrast.torch as dr
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix, eye
from scipy.spatial import cKDTree
import torch

from utils.geometry import closest
from utils.harmonic import build_mesh_laplacian, harmonic_vertex_colors, read_obj_mesh

RES = 1024
NEIGHBORS = 16


def _face_neighborhood_reach(faces: np.ndarray, n_verts: int) -> np.ndarray:
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    same = (edges[order[1:]] == edges[order[:-1]]).all(1)
    a, b = order[:-1][same] // 3, order[1:][same] // 3
    same_group = np.r_[False, same[:-1]] | np.r_[same[1:], False]
    unambiguous = ~same_group[same]
    a, b = a[unambiguous], b[unambiguous]
    n_faces = len(faces)
    graph = eye(n_faces, dtype=bool, format='csr') + coo_matrix(
        (np.ones(2 * len(a), dtype=bool), (np.r_[a, b], np.r_[b, a])), shape=(n_faces, n_faces)
    ).tocsr()
    reach = graph @ graph
    reach = (reach @ reach).tocoo()
    return np.unique(faces[reach.row.astype(np.int64)] * n_faces + reach.col.astype(np.int64)[:, None])


@torch.no_grad()
def bake_surface_initial_uv(
    obj_path: Path,
    xyz: np.ndarray,
    rgb01: np.ndarray,
    ctx: dr.RasterizeCudaContext,
    res: int = RES,
    smoothness: float = 0.05,
    chunk: int = 32768,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bake seamless initial UV X_0 (3, res, res) and foreground mask (1, res, res) on GPU/CPU."""
    vertices, faces, uvs, uv_faces = read_obj_mesh(obj_path)
    vertices = vertices.astype(np.float32)
    faces = faces.astype(np.int64)
    uvs = uvs.astype(np.float32)
    uv_faces = uv_faces.astype(np.int32)

    xyz = np.asarray(xyz, dtype=np.float32)
    rgb01 = np.asarray(rgb01, dtype=np.float32)
    if rgb01.max() > 1.5:
        rgb01 = rgb01 / 255.0

    # 1. Project points to closest 3D mesh triangles & solve Graph-Laplacian Harmonic color field
    point_faces, point_bary = closest(vertices, faces, xyz)
    point_corners = faces[point_faces]
    proj_pts = (vertices[point_corners] * point_bary[..., None]).sum(1)
    confidence = np.exp(-np.square(np.linalg.norm(xyz - proj_pts, axis=1) / 0.01)).astype(np.float32)

    lap, n_comp, labels = build_mesh_laplacian(len(vertices), faces)
    harm_rgb, _ = harmonic_vertex_colors(
        lap, n_comp, labels, point_corners, point_bary, rgb01, confidence, smoothness=smoothness
    )

    # 2. Rasterize UV foreground & interpolate 3D surface query positions
    uv_t = torch.from_numpy(uvs).cuda()
    clip = torch.cat((uv_t * 2.0 - 1.0, torch.zeros_like(uv_t[:, :1]), torch.ones_like(uv_t[:, :1])), dim=1)
    rast = dr.rasterize(ctx, clip[None].contiguous(), torch.from_numpy(uv_faces).cuda(), resolution=[res, res], grad_db=False)[0][0].cpu()
    fg_mask = rast[..., 3] > 0
    rows, cols = fg_mask.nonzero(as_tuple=True)

    # 3. Geodesic-gated local adaptive 3D kernel residual over harmonic base
    tree = cKDTree(proj_pts)
    n_faces = len(faces)
    vertex_reach = _face_neighborhood_reach(faces, len(vertices))

    harm_cuda = torch.from_numpy(harm_rgb).cuda()
    pts_cuda = torch.from_numpy(proj_pts).cuda()
    rgb_cuda = torch.from_numpy(rgb01).cuda()
    conf_cuda = torch.from_numpy(confidence).cuda()
    p_corners_cuda = torch.from_numpy(point_corners).cuda()
    p_bary_cuda = torch.from_numpy(point_bary.astype(np.float32)).cuda()

    point_base = (harm_cuda[p_corners_cuda] * p_bary_cuda[..., None]).sum(1)
    point_res = rgb_cuda - point_base

    k_nn = min(NEIGHBORS, len(proj_pts))
    tex = torch.zeros((3, res, res), device='cuda', dtype=torch.float32)

    # Query KDTree in batch on all foreground texels at once for maximum speed!
    rast_fg = rast[rows, cols]
    q_face = rast_fg[:, 3].long().numpy() - 1
    q_bary = torch.cat((rast_fg[:, :2], 1.0 - rast_fg[:, :2].sum(1, keepdim=True)), dim=1).numpy().astype(np.float32)
    q_corners = faces[q_face]
    q_pos = (vertices[q_corners] * q_bary[..., None]).sum(1)
    _, q_idx = tree.query(q_pos, k=k_nn, workers=4)
    if q_idx.ndim == 1:
        q_idx = q_idx[:, None]

    total_fg = len(rows)
    for s in range(0, total_fg, chunk):
        e = min(total_fg, s + chunk)
        c_sub = q_corners[s:e]
        b_sub = q_bary[s:e]
        idx_sub = q_idx[s:e]

        keys = c_sub[:, :, None] * n_faces + point_faces[idx_sub][:, None, :]
        offsets = np.searchsorted(vertex_reach, keys).clip(max=len(vertex_reach) - 1)
        allowed = vertex_reach[offsets] == keys
        affinity = torch.from_numpy((allowed * b_sub[:, :, None].clip(0.0, 1.0)).sum(1).astype(np.float32)).cuda()

        corners_t = torch.from_numpy(c_sub).cuda()
        bary_t = torch.from_numpy(b_sub).cuda()
        pos_t = torch.from_numpy(q_pos[s:e]).cuda()
        pid_t = torch.from_numpy(idx_sub).cuda()

        base = (harm_cuda[corners_t] * bary_t[..., None]).sum(1)
        d2 = (pts_cuda[pid_t] - pos_t[:, None]).square().sum(-1)
        evidence = affinity * conf_cuda[pid_t] * (1.0 - d2 / (0.018 ** 2)).clamp_min(0.0).square()
        nearby = rgb_cuda[pid_t]
        mean = (nearby * evidence[..., None]).sum(1) / evidence.sum(1, keepdim=True).clamp_min(1e-8)
        spread = ((nearby - mean[:, None]).square().mean(-1) * evidence).sum(1)
        spread = (spread / evidence.sum(1).clamp_min(1e-8)).clamp_min(1e-8).sqrt()
        width = 0.007 - 0.003 * (spread / 0.14).clamp(0.0, 1.0)
        weights = evidence * (-0.5 * d2 / width[:, None].square()).exp() / (1.0 + d2 / (0.0025 ** 2)).square()
        corr = (point_res[pid_t] * weights[..., None]).sum(1) / (weights.sum(1, keepdim=True) + 0.035)

        tex[:, rows[s:e].cuda(), cols[s:e].cuda()] = (base + corr).clamp(0.0, 1.0).T

    # Voronoi-pad UV background (~fg_mask) so multi-scale UV convolutions never bleed black across chart seams
    rgb_np = tex.permute(1, 2, 0).cpu().numpy()
    mask_np = fg_mask.numpy()
    edt_idx = distance_transform_edt(~mask_np, return_distances=False, return_indices=True)
    rgb_np[~mask_np] = rgb_np[edt_idx[0][~mask_np], edt_idx[1][~mask_np]]
    tex_padded = torch.from_numpy(rgb_np).permute(2, 0, 1).cuda()

    return tex_padded, fg_mask[None].cuda()

