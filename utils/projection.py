"""Continuous point-color observations on a shared UV texture, with no GT input."""
import numpy as np
import torch


def project_points_to_uv(vertices, faces, uvs, uv_faces, points):
    """Closest triangle correspondence; return UV, distance and triangle id."""
    import open3d as o3d
    vertices, points = [np.asarray(x, dtype=np.float32) for x in (vertices, points)]
    faces, uv_faces = [np.asarray(x, dtype=np.int64) for x in (faces, uv_faces)]
    uvs = np.asarray(uvs, dtype=np.float32)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or points.ndim != 2 or points.shape[1] != 3
            or faces.ndim != 2 or faces.shape[1] != 3 or uv_faces.shape != faces.shape
            or uvs.ndim != 2 or uvs.shape[1] != 2 or not len(points) or not len(faces)
            or not all(np.isfinite(x).all() for x in (vertices, points, uvs))
            or faces.min() < 0 or faces.max() >= len(vertices)
            or uv_faces.min() < 0 or uv_faces.max() >= len(uvs)):
        raise ValueError('Invalid mesh or point arrays')
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(faces.astype(np.uint32)))
    hit = scene.compute_closest_points(o3d.core.Tensor(points), nthreads=4)
    ids = hit['primitive_ids'].numpy().astype(np.int64)
    bary = hit['primitive_uvs'].numpy()
    bary = np.column_stack((1-bary.sum(1), bary))
    uv = (uvs[uv_faces[ids]]*bary[..., None]).sum(1)
    distance = np.linalg.norm(points-hit['points'].numpy(), axis=1)
    return uv, distance, ids


class UVObservations:
    """Bilinear sampling A and its exact adjoint; row zero is v=0, wrap boundaries."""
    def __init__(self, uv, size):
        if (uv.ndim != 2 or uv.shape[1] != 2 or not len(uv) or not uv.is_floating_point()
                or not torch.isfinite(uv).all() or torch.any((uv < 0) | (uv > 1))
                or not isinstance(size, int) or size < 2):
            raise ValueError('Expected finite normalized UV coordinates and texture size >= 2')
        self.size = size
        position = uv*size-.5
        base = position.floor().long()
        fraction = position-base
        x, y = base.unbind(1); dx, dy = fraction.unbind(1)
        self.indices = torch.stack(((y % size)*size+x % size, (y % size)*size+(x+1) % size,
                                    ((y+1) % size)*size+x % size, ((y+1) % size)*size+(x+1) % size), 1)
        self.weights = torch.stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy), 1)

    def sample(self, texture):
        if texture.ndim != 3 or texture.shape[1:] != (self.size, self.size):
            raise ValueError('Expected CHW texture')
        return (texture.flatten(1)[:, self.indices]*self.weights).sum(-1).T

    def adjoint(self, values):
        if values.ndim != 2 or len(values) != len(self.indices):
            raise ValueError('Expected one color vector per observation')
        result = values.new_zeros((self.size*self.size, values.shape[1]))
        result.index_add_(0, self.indices.flatten(),
                          (values[:, None, :]*self.weights[..., None]).reshape(-1, values.shape[1]))
        return result.reshape(self.size, self.size, -1).permute(2, 0, 1)

    @torch.no_grad()
    def project(self, texture, colors, confidence, regularization=.01, iterations=80, tolerance=1e-5):
        """Proximal correction: A.T (A A.T + lambda/confidence I)^-1 (y-Ax)."""
        if (colors.shape != (len(self.indices), texture.shape[0]) or confidence.shape != (len(colors),)
                or not torch.isfinite(colors).all() or not torch.isfinite(texture).all()
                or not torch.isfinite(confidence).all() or torch.any((confidence <= 0) | (confidence > 1))
                or regularization <= 0 or not np.isfinite(regularization) or iterations < 1
                or tolerance <= 0 or not np.isfinite(tolerance)):
            raise ValueError('Invalid colors, confidence or solver settings')
        residual = colors-self.sample(texture)
        before = residual.abs().mean().item()
        solution = torch.zeros_like(residual)
        direction = residual.clone()
        rr = residual.square().sum()
        initial = rr.clone()
        completed = 0
        for step in range(iterations):
            if rr <= initial*tolerance*tolerance or rr == 0: break
            product = self.sample(self.adjoint(direction)) + (regularization/confidence[:, None])*direction
            alpha = rr/(direction*product).sum()
            solution += alpha*direction
            residual -= alpha*product
            next_rr = residual.square().sum()
            direction = residual+(next_rr/rr)*direction
            rr = next_rr
            completed = step+1
        result = texture+self.adjoint(solution)
        if not torch.isfinite(result).all(): raise FloatingPointError('UV projection diverged')
        return result, {'iterations': completed, 'before_mae': before,
                        'after_mae': (colors-self.sample(result)).abs().mean().item(),
                        'relative_linear_residual': (rr/initial.clamp_min(1e-30)).sqrt().item()}
