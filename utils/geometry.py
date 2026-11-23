"""Shared surface correspondence, normalization and bounded vertex refinement."""
import numpy as np


def closest(vertices,faces,queries):
    import open3d as o3d
    scene=o3d.t.geometry.RaycastingScene(nthreads=8)
    scene.add_triangles(o3d.core.Tensor(np.asarray(vertices,np.float32)),o3d.core.Tensor(np.asarray(faces,np.uint32)))
    hit=scene.compute_closest_points(o3d.core.Tensor(np.asarray(queries,np.float32)),nthreads=8)
    b=hit['primitive_uvs'].numpy();return hit['primitive_ids'].numpy().astype(np.int64),np.column_stack((1-b.sum(1),b))


def normalized(v,ref=None):
    # Same normalization as utils.camera_utils.render_textured_mesh, using the bbox of `ref` mesh vertices.
    ref=v if ref is None else ref;lo,hi=ref.min(0),ref.max(0);return (v-(lo+hi)/2)/(hi-lo).max()


def refine_vertices(vertices, faces, guide_vertices, guide_faces):
    """Move a fixed topology toward nearby guide surfaces in a shared unit frame."""
    from scipy.sparse import coo_matrix
    for v, f in ((vertices, faces), (guide_vertices, guide_faces)):
        if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
                or f.ndim != 2 or f.shape[1] != 3 or not len(f)
                or not np.issubdtype(f.dtype, np.integer) or f.min() < 0 or f.max() >= len(v)):
            raise ValueError('Invalid refinement mesh')
    face, bary = closest(guide_vertices, guide_faces, vertices)
    nearest = (guide_vertices[guide_faces[face]]*bary[..., None]).sum(1)
    distance = np.linalg.norm(nearest-vertices, axis=1)
    raw = (nearest-vertices)*np.exp(-(distance/.01)**2)[:, None]
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.concatenate((edges, edges[:, ::-1]))
    adjacency = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(vertices), len(vertices))).tocsr()
    adjacency.data[:] = 1
    degree = np.asarray(adjacency.sum(1))
    delta = raw.copy()
    for _ in range(3):
        neighbors = (adjacency@delta)/degree.clip(1)
        delta = .5*raw+.5*np.where(degree > 0, neighbors, raw)
    triangles = vertices[faces]
    before = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    area = np.linalg.norm(before, axis=1)
    valid = area > 1e-15
    if not valid.any(): raise ValueError('Degenerate source mesh')
    step = .5
    # Backtracking protects existing faces from flips or severe collapse.
    for _ in range(20):
        candidate = vertices+step*delta
        triangles = candidate[faces]
        after = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        if (np.all((before[valid]*after[valid]).sum(1) > 0)
                and np.all(np.linalg.norm(after[valid], axis=1) >= .25*area[valid])):
            break
        step *= .5
    else:
        step = 0.
        candidate = vertices.copy()
    displacement = np.linalg.norm(candidate-vertices, axis=1)
    assert np.isfinite(candidate).all() and displacement.max() <= .5*.01/np.sqrt(2*np.e)+1e-7
    return candidate, {'step': step, 'smoothing_iterations': 3, 'distance_scale': .01,
        'guide_distance_quantiles': np.quantile(distance, [0, .5, .9, .99, 1]).tolist(),
        'displacement_quantiles': np.quantile(displacement, [0, .5, .9, .99, 1]).tolist(),
        'preexisting_degenerate_faces': int((~valid).sum())}


def refine_vertices_from_points(vertices, faces, points, k=12, dist_scale=0.01):
    """Point-anchored bounded vertex refinement using ONLY the raw input point cloud (no second mesh reconstructor)."""
    from scipy.sparse import coo_matrix
    from scipy.spatial import cKDTree

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    points = np.asarray(points, dtype=np.float64)

    # Distance-weighted local point surface target around each mesh vertex
    tree = cKDTree(points)
    dists, idx = tree.query(vertices, k=min(k, len(points)), workers=4)
    if dists.ndim == 1:
        dists, idx = dists[:, None], idx[:, None]
    d_min = dists[:, 0]
    w = np.exp(-np.square(dists / 0.006))
    w_sum = w.sum(axis=1, keepdims=True).clip(min=1e-12)
    target = (points[idx] * w[..., None]).sum(axis=1) / w_sum

    raw = (target - vertices) * np.exp(-np.square(d_min / dist_scale))[:, None]

    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.concatenate((edges, edges[:, ::-1]))
    adjacency = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(vertices), len(vertices))).tocsr()
    adjacency.data[:] = 1
    degree = np.asarray(adjacency.sum(1))
    delta = raw.copy()
    for _ in range(3):
        neighbors = (adjacency @ delta) / degree.clip(1)
        delta = 0.5 * raw + 0.5 * np.where(degree > 0, neighbors, raw)

    triangles = vertices[faces]
    before = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(before, axis=1)
    valid = area > 1e-15
    step = 0.75
    for _ in range(20):
        candidate = vertices + step * delta
        triangles = candidate[faces]
        after = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        if (np.all((before[valid] * after[valid]).sum(1) > 0)
                and np.all(np.linalg.norm(after[valid], axis=1) >= 0.25 * area[valid])):
            break
        step *= 0.5
    else:
        step = 0.0
        candidate = vertices.copy()
    return candidate, {'step': step, 'mean_disp': float(np.linalg.norm(candidate - vertices, axis=1).mean())}
