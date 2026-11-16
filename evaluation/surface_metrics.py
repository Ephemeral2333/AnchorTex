"""GT-assisted surface diagnostics, separated from inference and rendered-image metrics."""
from pathlib import Path
import numpy as np
from evaluation.metrics import sample_texture
from utils.geometry import closest, normalized


def load_surface(path):
    path = Path(path)
    if path.suffix == '.ply':
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(str(path))
        result = {'vertices': np.asarray(mesh.vertices), 'faces': np.asarray(mesh.triangles),
                  'colors': np.asarray(mesh.vertex_colors)*255}
        if result['colors'].shape != result['vertices'].shape: raise ValueError('Missing vertex RGB')
    else:
        import kaolin as kal
        mesh = kal.io.obj.import_mesh(str(path), with_materials=True)
        result = {'vertices': mesh.vertices.numpy(), 'faces': mesh.faces.numpy(),
            'uvs': mesh.uvs.numpy(), 'face_uvs': mesh.face_uvs_idx.numpy(),
            'material_ids': mesh.material_assignments.numpy(), 'materials': mesh.materials}
    vertices, faces = result['vertices'], result['faces']
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.min() < 0 or faces.max() >= len(vertices) or np.ptp(vertices, axis=0).max() <= 0):
        raise ValueError('Invalid surface geometry')
    result['vertices'] = normalized(vertices)
    return result


def sample_surface(mesh, count, seed):
    triangles = mesh['vertices'][mesh['faces']]
    areas = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)
    if count < 1 or not np.isfinite(areas).all() or areas.sum() <= 0: raise ValueError('Need positive-area surface and sample count')
    rng = np.random.default_rng(seed)
    faces = rng.choice(len(triangles), size=count, p=areas/areas.sum())
    root = np.sqrt(rng.random(count)); second = rng.random(count)
    bary = np.column_stack((1-root, root*(1-second), root*second))
    return (triangles[faces]*bary[..., None]).sum(1), faces, bary


def surface_colors(mesh, faces, bary):
    if 'colors' in mesh:
        return (mesh['colors'][mesh['faces'][faces]]*bary[..., None]).sum(1).clip(0, 255)
    ids = mesh['material_ids'][faces]
    if ids.min() < 0 or ids.max() >= len(mesh['materials']): raise ValueError('Missing surface material')
    colors = np.zeros((len(faces), 3))
    for index, material in enumerate(mesh['materials']):
        selected = ids == index
        if not selected.any(): continue
        if 'map_Kd' not in material:
            colors[selected] = material['Kd'].numpy()*255
        else:
            indices = mesh['face_uvs'][faces[selected]]
            if indices.min() < 0: raise ValueError('Textured face has no UV')
            uv = (mesh['uvs'][indices]*bary[selected, :, None]).sum(1)
            # Kaolin already flips OBJ V to image coordinates, as in the renderer.
            colors[selected] = sample_texture(material['map_Kd'].numpy(), uv, flip_v=False)
    return colors.clip(0, 255)


def compare_surfaces(gt, prediction, count=100000, seed=417):
    result = {}
    for name, source, target in (('gt_to_pred', gt, prediction), ('pred_to_gt', prediction, gt)):
        points, face, bary = sample_surface(source, count, seed)
        target_face, target_bary = closest(target['vertices'], target['faces'], points)
        projected = (target['vertices'][target['faces'][target_face]]*target_bary[..., None]).sum(1)
        distance = np.linalg.norm(points-projected, axis=1)
        error = np.abs(surface_colors(source, face, bary)-surface_colors(target, target_face, target_bary)).mean(1)
        valid = distance <= .01
        if not np.isfinite(distance).all() or not np.isfinite(error).all(): raise ValueError('Nonfinite surface metrics')
        result[name+'_distance'] = float(distance.mean())
        result[name+'_color_mae_255'] = float(error.mean())
        result[name+'_within_001_fraction'] = float(valid.mean())
        result[name+'_trusted_color_mae_255'] = float(error[valid].mean()) if valid.any() else None
    result['symmetric_surface_distance'] = (result['gt_to_pred_distance']+result['pred_to_gt_distance'])/2
    a, b = result['gt_to_pred_within_001_fraction'], result['pred_to_gt_within_001_fraction']
    result['surface_fscore_001'] = 2*a*b/(a+b) if a+b else 0.
    return result
