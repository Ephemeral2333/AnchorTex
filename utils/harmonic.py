"""Fast 3D harmonic Laplacian surface color field and UV baking for arbitrary point densities."""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
import torch

from utils.geometry import closest


def read_obj_mesh(path):
    """Read vertices, faces, uvs, uv_faces from an OBJ file without loading materials."""
    vertices, uvs, faces, uv_faces = [], [], [], []
    with Path(path).open() as stream:
        for line in stream:
            row = line.split()
            if not row:
                continue
            if row[0] == 'v':
                vertices.append([float(x) for x in row[1:4]])
            elif row[0] == 'vt':
                uvs.append([float(x) for x in row[1:3]])
            elif row[0] == 'f':
                corners = [c.split('/')[:2] for c in row[1:]]
                faces.append([int(v) - 1 for v, _ in corners])
                uv_faces.append([int(vt) - 1 for _, vt in corners])
    return (
        np.asarray(vertices, dtype=np.float32),
        np.asarray(faces, dtype=np.int64),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(uv_faces, dtype=np.int64),
    )


def build_mesh_laplacian(n_verts, faces):
    """Build combinatorial graph Laplacian L = D - A on mesh vertices."""
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    adj = coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_verts, n_verts)).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    lap = diags(deg) - adj
    n_comp, labels = connected_components(adj, directed=False)
    return lap.tocsc(), n_comp, labels


def harmonic_vertex_colors(lap, n_comp, labels, corners, bary, colors, confidence, smoothness=0.05):
    """Solve (smoothness * L + diag(support)) C = accum_rgb for hole-free surface colors.

    Where points are observed (support > 0), colors stay close to observations.
    Where points are missing (1k gaps or cap holes), L*C = 0 smoothly propagates
    local boundary surface colors with zero global-mean gray patches.
    """
    n_verts = lap.shape[0]
    w = (bary.clip(0.0, 1.0) * confidence[:, None]).astype(np.float64)
    accum_rgb = np.zeros((n_verts, 3), dtype=np.float64)
    support = np.zeros(n_verts, dtype=np.float64)
    flat_c = corners.ravel()
    flat_w = w.ravel()
    np.add.at(support, flat_c, flat_w)
    for ch in range(3):
        np.add.at(accum_rgb[:, ch], flat_c, (w * colors[:, ch:ch + 1]).ravel())

    mean_color = colors.mean(axis=0).astype(np.float64) if len(colors) > 0 else np.full(3, 0.5)
    # Only anchor completely unobserved disconnected components to global mean
    eps_diag = np.full(n_verts, 1e-8, dtype=np.float64)
    if n_comp > 1:
        comp_sup = np.bincount(labels, weights=support, minlength=n_comp)
        empty_mask = comp_sup[labels] < 1e-8
        if empty_mask.any():
            eps_diag[empty_mask] = 1e-3
            accum_rgb[empty_mask] += 1e-3 * mean_color
    elif support.sum() < 1e-8:
        return np.broadcast_to(mean_color.astype(np.float32), (n_verts, 3)).copy(), np.zeros(n_verts, dtype=np.float32)

    system = (smoothness * lap + diags(support + eps_diag)).tocsc()
    solved = spsolve(system, accum_rgb)
    if solved.ndim == 1:
        solved = solved[:, None]
    return np.clip(solved, 0.0, 1.0).astype(np.float32), support.astype(np.float32)


def rasterize_uv_geometry(vertices, faces, uvs, uv_faces, res=1024, ctx=None):
    """Rasterize UV grid to get mask_map (1,H,W), position_map (3,H,W), face_id (H,W), bary (H,W,3)."""
    import nvdiffrast.torch as dr
    if ctx is None:
        ctx = dr.RasterizeCudaContext()
    uv_t = torch.from_numpy(uvs).cuda()
    uv_clip = torch.cat([uv_t * 2.0 - 1.0, torch.zeros_like(uv_t[:, :1]), torch.ones_like(uv_t[:, :1])], dim=1)
    uv_f_t = torch.from_numpy(uv_faces.astype(np.int32)).cuda()
    rast, _ = dr.rasterize(ctx, uv_clip[None].contiguous(), uv_f_t, resolution=[res, res], grad_db=False)
    v_t = torch.from_numpy(vertices).cuda()
    f_t = torch.from_numpy(faces.astype(np.int32)).cuda()
    pos, _ = dr.interpolate(v_t[None].contiguous(), rast, f_t)
    mask = (rast[0, ..., 3] > 0)
    pos_map = (pos[0] * mask[..., None]).permute(2, 0, 1).contiguous()
    face_id = (rast[0, ..., 3].long() - 1).clamp_min(0)
    u = rast[0, ..., 0]
    v = rast[0, ..., 1]
    bary = torch.stack([u, v, (1.0 - u - v).clamp_min(0.0)], dim=-1)
    return mask[None].float(), pos_map, face_id, bary


def splat_points_to_uv(uv_coords, colors, confidence, res=1024, radius=1):
    """Fast bilinear + optional 3x3 splat of observed points onto UV grid.

    Returns (splat_rgb (3,H,W), splat_weight (1,H,W)) on CPU float32.
    """
    uv = np.asarray(uv_coords, dtype=np.float32)
    rgb = np.asarray(colors, dtype=np.float32)
    conf = np.asarray(confidence, dtype=np.float32)
    x = uv[:, 0] * res - 0.5
    y = uv[:, 1] * res - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    dx = x - x0
    dy = y - y0

    accum = np.zeros((res * res, 4), dtype=np.float32)
    for ox, wx in ((0, 1.0 - dx), (1, dx)):
        for oy, wy in ((0, 1.0 - dy), (1, dy)):
            w = wx * wy * conf
            idx = ((y0 + oy) % res) * res + ((x0 + ox) % res)
            np.add.at(accum[:, 3], idx, w)
            for ch in range(3):
                np.add.at(accum[:, ch], idx, w * rgb[:, ch])

    accum = accum.reshape(res, res, 4)
    w_map = accum[..., 3]
    rgb_map = np.divide(accum[..., :3], w_map[..., None], out=np.zeros_like(accum[..., :3]), where=w_map[..., None] > 1e-6)
    return (
        torch.from_numpy(rgb_map).permute(2, 0, 1).contiguous(),
        torch.from_numpy(w_map)[None].contiguous(),
    )


def bake_harmonic_uv(
    vertices,
    faces,
    uvs,
    uv_faces,
    lap,
    n_comp,
    labels,
    mask_map_cpu,
    face_id_cpu,
    bary_cpu,
    point_faces,
    point_bary,
    colors,
    confidence,
    res=1024,
    smoothness=0.05,
):
    """Bake a hole-free harmonic surface texture + continuous observation weight map onto UV.

    Returns:
        baked_rgb: (3, H, W) float32 in [0, 1], masked to foreground
        baked_weights: (1, H, W) float32 in [0, 1], masked to foreground
    """
    corners = faces[point_faces]
    v_rgb, v_sup = harmonic_vertex_colors(lap, n_comp, labels, corners, point_bary, colors, confidence, smoothness=smoothness)

    # Interpolate harmonic vertex colors & vertex support onto UV grid
    f_corners = faces[face_id_cpu.numpy()]  # (H, W, 3)
    b = bary_cpu.numpy()  # (H, W, 3)
    uv_harmonic = (v_rgb[f_corners] * b[..., None]).sum(axis=2)  # (H, W, 3)
    uv_vsup = (v_sup[f_corners] * b).sum(axis=2)  # (H, W)

    # Also splat exact point colors directly onto UV pixels for sharp high-res details where observed
    point_uv = (uvs[uv_faces[point_faces]] * point_bary[..., None]).sum(axis=1)
    splat_rgb, splat_w = splat_points_to_uv(point_uv, colors, confidence, res=res)

    # Blend direct UV splat (sharp) over harmonic vertex field (smooth, hole-free)
    alpha_splat = (splat_w / (splat_w + 0.25)).clamp(0.0, 1.0)
    harmonic_t = torch.from_numpy(uv_harmonic).permute(2, 0, 1).contiguous()
    baked_rgb = alpha_splat * splat_rgb + (1.0 - alpha_splat) * harmonic_t

    # Continuous observation confidence in [0, 1]: high where points exist, ~0 in 1k gaps / cap holes
    vsup_conf = 1.0 - torch.exp(-torch.from_numpy(uv_vsup)[None] * 1.5)
    splat_conf = 1.0 - torch.exp(-splat_w * 3.0)
    baked_w = torch.maximum(vsup_conf, splat_conf).clamp(0.0, 1.0)

    baked_rgb = (baked_rgb * mask_map_cpu).clamp(0.0, 1.0)
    baked_w = (baked_w * mask_map_cpu).clamp(0.0, 1.0)
    return baked_rgb, baked_w


def project_point_cloud(vertices, faces, xyz, rgb):
    """Project 3D point cloud onto mesh triangles and compute distance confidence."""
    point_faces, bary = closest(vertices, faces, xyz)
    corners = faces[point_faces]
    snapped = (vertices[corners] * bary[..., None]).sum(1)
    conf = np.exp(-np.square(np.linalg.norm(xyz - snapped, axis=1) / 0.01)).astype(np.float32)
    colors = rgb.astype(np.float32)
    if colors.max() > 1.5:
        colors = colors / 255.0
    return point_faces, bary.astype(np.float32), np.clip(colors, 0.0, 1.0), conf

