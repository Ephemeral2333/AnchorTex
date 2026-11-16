"""GT-assisted native UV training targets; never used by inference."""
import numpy as np
import torch
from utils.geometry import closest, normalized
from utils.other_utils import read_ply_xyzrgb

RES=1024


def texel_positions(mesh):
    """3D point of every atlas texel center (kaolin tensor rows: v=(r+.5)/H). Gutters snap to nearest chart."""
    g=(np.arange(RES)+.5)/RES;u,v=np.meshgrid(g,g)
    uv=mesh.uvs.numpy();f,b=closest(np.column_stack((uv,np.zeros(len(uv)))),mesh.face_uvs_idx.numpy(),
                                     np.column_stack((u.ravel(),v.ravel(),np.zeros(u.size))))
    return (mesh.vertices.numpy()[mesh.faces.numpy()[f]]*b[...,None]).sum(1)


def oracle_texture(points,gt):
    """GT albedo at the closest GT surface point, sampled exactly like the renderer samples GT."""
    f,b=closest(normalized(gt.vertices.numpy()),gt.faces.numpy(),points)
    uv=(gt.uvs.numpy()[gt.face_uvs_idx.numpy()[f]]*b[...,None]).sum(1)%1
    mats=gt.material_assignments.numpy()[f];out=np.zeros((len(points),3),np.float32)
    for i,m in enumerate(gt.materials):
        sel=mats==i
        if 'map_Kd' not in m:out[sel]=m['Kd'].numpy();continue
        image=m['map_Kd'].permute(2,0,1)[None].float()/255
        grid=torch.tensor(uv[sel]*2-1,dtype=torch.float32).reshape(1,1,-1,2)
        out[sel]=torch.nn.functional.grid_sample(image,grid,mode='bilinear',align_corners=False,
                                                 padding_mode='border')[0,:,0].T.numpy()
    return out.reshape(RES,RES,3)


def point_cloud_frame(path):
    xyz, _ = read_ply_xyzrgb(str(path))
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('Invalid source point coordinates')
    center, scale = (xyz.min(0)+xyz.max(0))/2, np.ptp(xyz, axis=0).max()
    if scale <= 0: raise ValueError('Degenerate source point frame')
    return center, scale


def generated_oracle_target(models, gt_path, raw_points=None):
    import kaolin as kal
    predicted = kal.io.obj.import_mesh(str(models/'model_normalized.obj'), with_materials=True)
    gt = kal.io.obj.import_mesh(str(gt_path), with_materials=True)
    positions = texel_positions(predicted)
    if raw_points is None:
        positions = normalized(positions, predicted.vertices.numpy())
    else:
        center, scale = point_cloud_frame(raw_points)
        positions = normalized(positions*scale+center, gt.vertices.numpy())
    colors = oracle_texture(positions, gt)
    if not np.isfinite(colors).all(): raise ValueError('Nonfinite oracle target')
    array = (colors.clip(0, 1)*255).round().astype(np.uint8)
    return torch.tensor(array[::-1].copy()).permute(2, 0, 1).float()/255
