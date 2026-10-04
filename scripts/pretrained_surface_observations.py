#!/usr/bin/env python3
"""Input-only raw-point observations for a fixed, legacy-orientation atlas.

Associates original colored PLY measurements with closest reconstructed-mesh
triangles on CPU. The footprint is a conservative point-spacing approximation,
not sensor PSF. GT meshes, textures and labels are never read.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
import hashlib, json, math, sys, time
from pathlib import Path
from typing import Any
import numpy as np
import torch
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.other_utils import read_ply_xyzrgb


@dataclass(frozen=True)
class ObservationConfig:
    max_distance: float = 0.01
    distance_sigma_floor: float = 0.001
    normal_neighbors: int = 16
    spacing_neighbors: int = 4
    footprint_radius_multiplier: float = 0.5
    boundary_radius_multiplier: float = 1.0
    boundary_weight_floor: float = 0.1
    sharp_edge_degrees: float = 60.0
    min_interpolation_coverage: float = 1e-6
    normalization_tolerance: float = 1e-5
    cpu_threads: int = 2

    def validate(self):
        positive = ('max_distance', 'distance_sigma_floor', 'footprint_radius_multiplier',
                    'boundary_radius_multiplier', 'normalization_tolerance')
        if any(not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0 for k in positive):
            raise ValueError('Distance, footprint and normalization settings must be finite and positive')
        if not 0 <= self.boundary_weight_floor <= 1 or not 0 < self.min_interpolation_coverage < 1:
            raise ValueError('Invalid boundary/interpolation settings')
        if not 0 < self.sharp_edge_degrees < 90 or self.normal_neighbors < 3 or self.spacing_neighbors < 1 or self.cpu_threads < 1:
            raise ValueError('Invalid neighborhood, angle or thread configuration')


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def _input_path(path):
    path = Path(path).resolve()
    gt_root = (ROOT / 'datasets/google_scanned_objects/meshes').resolve()
    if any(p in {'labels_train', 'labels_eval'} for p in path.parts) or path == gt_root or gt_root in path.parents:
        raise PermissionError('Raw observations forbid GT/labels: ' + str(path))
    return path


def _load_input(path):
    return torch.load(_input_path(path), map_location='cpu', weights_only=False)


def _normalize_raw(raw, affine):
    raw, affine = np.asarray(raw, dtype=np.float64), np.asarray(affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or not np.allclose(affine[3], [0, 0, 0, 1]):
        raise ValueError('Expected finite raw-PC affine normalization')
    return (raw @ affine[:3, :3].T + affine[:3, 3]).astype(np.float32)


def _uv_components(face_uvs):
    """UV edge-connected faces; point contacts do not join islands."""
    parent = np.arange(len(face_uvs))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    owners = {}
    for face, tri in enumerate(face_uvs):
        for a,b in [(tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])]:
            edge = (min(int(a),int(b)),max(int(a),int(b)))
            if edge in owners:
                x,y = find(face),find(owners[edge])
                if x != y: parent[x] = y
            else: owners[edge] = face
    _, labels = np.unique([find(i) for i in range(len(parent))], return_inverse=True)
    return labels.astype(np.int32)


def _boundary_edges(faces, normals, components, angle):
    """Mark open/nonmanifold/sharp edges and UV seams opposite each vertex."""
    owners = {}; bad = np.zeros((len(faces),3), dtype=bool)
    for face,tri in enumerate(faces):
        for opposite,(a,b) in enumerate([(tri[1],tri[2]),(tri[2],tri[0]),(tri[0],tri[1])]):
            owners.setdefault((min(int(a),int(b)),max(int(a),int(b))),[]).append((face,opposite))
    limit = math.cos(math.radians(angle))
    counts = {'open_or_nonmanifold_edges':0, 'sharp_or_uv_seam_edges':0}
    for adjacent in owners.values():
        if len(adjacent) != 2:
            counts['open_or_nonmanifold_edges'] += 1; mark = True
        else:
            a,b = adjacent[0][0],adjacent[1][0]
            mark = components[a] != components[b] or abs(float(normals[a] @ normals[b])) < limit
            counts['sharp_or_uv_seam_edges'] += int(mark)
        if mark:
            for face,opposite in adjacent: bad[face,opposite] = True
    return bad,counts


def _closest_triangles(vertices, faces, points, threads):
    import open3d as o3d
    cpu = o3d.core.Device('CPU:0')
    scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
    scene.add_triangles(o3d.core.Tensor(vertices,dtype=o3d.core.Dtype.Float32,device=cpu),
                        o3d.core.Tensor(faces.astype(np.uint32),dtype=o3d.core.Dtype.UInt32,device=cpu))
    result = scene.compute_closest_points(o3d.core.Tensor(points,dtype=o3d.core.Dtype.Float32,device=cpu),nthreads=threads)
    ids = result['primitive_ids'].numpy().astype(np.int64)
    if (ids<0).any() or (ids>=len(faces)).any(): raise RuntimeError('Invalid closest triangle')
    uv = result['primitive_uvs'].numpy().astype(np.float64)
    bary = np.column_stack((1-uv.sum(axis=1),uv))
    return ids,bary,result['points'].numpy().astype(np.float64)


def _point_neighborhoods(points,config):
    k = min(len(points),max(config.normal_neighbors,config.spacing_neighbors+1))
    distances,indices = cKDTree(points).query(points,k=k,workers=config.cpu_threads)
    if k<3: raise ValueError('At least three raw measurements required')
    spacing = np.median(distances[:,1:min(k,config.spacing_neighbors+1)],axis=1)
    neighbors = points[indices[:,:min(k,config.normal_neighbors)]].astype(np.float64)
    centered = neighbors-neighbors.mean(axis=1,keepdims=True)
    cov = np.einsum('nki,nkj->nij',centered,centered)/neighbors.shape[1]
    values,vectors = np.linalg.eigh(cov)
    planarity = np.clip((values[:,1]-values[:,0])/np.maximum(values[:,2],1e-12),0,1)
    return spacing,vectors[:,:,0],planarity


def _footprint(triangles,bary,radius):
    """Five tangent samples, clipped along their rays inside the SAME triangle.

    Return retained radius fractions so a clipped sampling approximation cannot
    be confused with a complete isotropic footprint or a measured sensor PSF.
    """
    e1,e2 = triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]
    normal = np.cross(e1,e2);normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    t1 = e1/np.maximum(np.linalg.norm(e1,axis=1,keepdims=True),1e-12);t2 = np.cross(normal,t1)
    offsets = np.stack((np.zeros_like(t1),t1,-t1,t2,-t2),axis=1)*radius[:,None,None]
    aa,ab,bb = [np.einsum('ni,ni->n',a,b) for a,b in [(e1,e1),(e1,e2),(e2,e2)]]
    gram = np.stack((np.stack((aa,ab),-1),np.stack((ab,bb),-1)),1)
    rhs = np.stack((np.einsum('nsi,ni->ns',offsets,e1),np.einsum('nsi,ni->ns',offsets,e2)),-1)
    co = np.einsum('nij,nsj->nsi',np.linalg.pinv(gram,rcond=1e-12),rhs)
    delta = np.concatenate((-co.sum(axis=-1,keepdims=True),co),axis=-1)
    limits = np.where(delta < -1e-12,bary[:,None,:]/np.maximum(-delta,1e-12),np.inf)
    scales = np.minimum(1.,np.maximum(0.,limits.min(axis=-1)))
    scales = np.where(scales<1,.999*scales,scales)
    samples = np.maximum(bary[:,None,:]+delta*scales[...,None],0)
    samples /= np.maximum(samples.sum(axis=-1,keepdims=True),1e-12)
    return samples,scales


def _bilinear_plan(uv,point_islands,atlas_face_ids,components):
    """Top-down taps with normalized weights excluding other islands/gutters."""
    h,w = atlas_face_ids.shape
    x,y = uv[...,0]*w-.5,(1-uv[...,1])*h-.5
    left,top = np.floor(x).astype(np.int64),np.floor(y).astype(np.int64)
    dx,dy = x-left,y-top
    xx = np.stack((left,left+1,left,left+1),-1);yy = np.stack((top,top,top+1,top+1),-1)
    weights = np.stack(((1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy),-1)
    inside = (xx>=0)&(xx<w)&(yy>=0)&(yy<h)
    xx,yy = np.clip(xx,0,w-1),np.clip(yy,0,h-1)
    faces = atlas_face_ids[yy,xx];islands = components[np.maximum(faces,0)]
    valid = inside&(faces>=0)&(islands==point_islands[:,None,None])
    weights *= valid;coverage = weights.sum(axis=-1)
    weights /= np.maximum(coverage[...,None],1e-12)
    return yy*w+xx,weights,coverage


def _summary(values):
    a=np.asarray(values)
    return {'min':float(a.min()),'p10':float(np.quantile(a,.1)),'median':float(np.median(a)),
            'p90':float(np.quantile(a,.9)),'max':float(a.max()),'mean':float(a.mean())}


def build_observations(dataset_object: str|Path,config: ObservationConfig|None=None)->dict[str,Any]:
    """Build CPU tensors solely from raw observations and reconstructed geometry.

    Confidence is an input-geometric heuristic, not a probability. No GT field
    of the manifest is dereferenced; colors come directly from original PLY.
    """
    started=time.perf_counter();config=config or ObservationConfig();config.validate()
    path=_input_path(dataset_object);manifest_path=_input_path(path/'manifest.json')
    manifest=json.loads(manifest_path.read_text());name=manifest['object']
    if not manifest.get('complete'):raise ValueError('Incomplete object input manifest')
    raw_path=_input_path(manifest['normalization']['raw_pc'])
    expected=(ROOT/'datasets/google_scanned_objects/pc_ply'/(name+'.ply')).resolve()
    if raw_path!=expected:raise ValueError('Expected original object-specific PLY: '+str(expected))
    if _sha(raw_path)!=manifest['normalization']['raw_pc_sha256']:raise ValueError('Raw PLY changed')
    object_path,atlas_path=path/'input/object.pt',path/'geometry_cache/atlas.pt'
    cache,atlas_cache=_load_input(object_path),_load_input(atlas_path)
    raw_xyz,raw_rgb=read_ply_xyzrgb(str(raw_path))
    points=_normalize_raw(raw_xyz,manifest['normalization']['raw_pc_to_saved_frame'])
    colors=np.asarray(raw_rgb,dtype=np.float32)/255
    saved_xyz,saved_rgb=cache['points_xyz'].numpy(),cache['points_rgb'].numpy()
    if points.shape!=saved_xyz.shape or colors.shape!=saved_rgb.shape:raise ValueError('Raw/cache point counts differ')
    normalization_error=float(np.abs(points-saved_xyz).max());color_error=float(np.abs(colors-saved_rgb).max())
    if normalization_error>config.normalization_tolerance or color_error>1e-7:raise ValueError(f'Raw/cache mismatch: xyz {normalization_error}, RGB {color_error}')
    vertices=cache['vertices'].numpy().astype(np.float32);faces=cache['faces'].numpy().astype(np.int64)
    uvs=cache['uvs'].numpy().astype(np.float64);face_uvs=cache['face_uvs_idx'].numpy().astype(np.int64)
    atlas_faces=atlas_cache['face_id'].numpy().astype(np.int64)
    if not all(np.isfinite(x).all() for x in [points,colors,vertices,uvs]):raise ValueError('Nonfinite input')
    if faces.ndim!=2 or faces.shape[1]!=3 or face_uvs.shape!=faces.shape:raise ValueError('Expected triangular geometry with UV indices')
    triangles=vertices[faces].astype(np.float64)
    cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]);twice_area=np.linalg.norm(cross,axis=1)
    normals=cross/np.maximum(twice_area[:,None],1e-12)
    face_ids,bary,query_xyz=_closest_triangles(vertices,faces,points,config.cpu_threads)
    surface_xyz=np.einsum('ni,nij->nj',bary,triangles[face_ids])
    query_error=float(np.linalg.norm(surface_xyz-query_xyz,axis=1).max())
    if query_error>2e-5 or bary.min() < -1e-5:raise RuntimeError('Closest-triangle barycentric convention mismatch')
    bary=np.maximum(bary,0);bary/=bary.sum(axis=1,keepdims=True)
    distance=np.linalg.norm(points-surface_xyz,axis=1)
    spacing,point_normal,planarity=_point_neighborhoods(points,config)
    cosine=np.abs(np.einsum('ni,ni->n',point_normal,normals[face_ids])).clip(0,1)
    # Unstable PCA normals are blended toward half-cosine neutral support.
    normal_weight=(planarity*cosine+(1-planarity)*.5)**2
    distance_weight=np.exp(-.5*(distance/np.maximum(spacing,config.distance_sigma_floor))**2)
    distance_ok=distance<=config.max_distance
    radius=np.maximum(spacing,1e-6)*config.footprint_radius_multiplier
    components=_uv_components(face_uvs)
    boundary,boundary_stats=_boundary_edges(faces,normals,components,config.sharp_edge_degrees)
    tri=triangles[face_ids]
    lengths=np.stack((np.linalg.norm(tri[:,2]-tri[:,1],axis=1),np.linalg.norm(tri[:,0]-tri[:,2],axis=1),np.linalg.norm(tri[:,1]-tri[:,0],axis=1)),-1)
    edge_dist=bary*twice_area[face_ids,None]/np.maximum(lengths,1e-12)
    boundary_dist=np.where(boundary[face_ids],edge_dist,np.inf).min(axis=1)
    boundary_weight=np.clip(boundary_dist/np.maximum(radius*config.boundary_radius_multiplier,1e-12),config.boundary_weight_floor,1)
    sample_bary,retained=_footprint(tri,bary,radius)
    uv=np.einsum('nsi,nij->nsj',sample_bary,uvs[face_uvs[face_ids]])
    sample_xyz=np.einsum('nsi,nij->nsj',sample_bary,tri)
    uv_inside=((uv>=0)&(uv<=1)).all(axis=-1)
    ids,tap_weight,coverage=_bilinear_plan(uv,components[face_ids],atlas_faces,components)
    kernel=np.array([.5,.125,.125,.125,.125])
    sample_weight=kernel[None]*retained*coverage*uv_inside
    sample_weight[:,0]=kernel[0]*coverage[:,0]*uv_inside[:,0]
    sample_weight*=coverage>config.min_interpolation_coverage
    support=sample_weight.sum(axis=1);sample_weight/=np.maximum(support[:,None],1e-12)
    confidence=distance_weight*normal_weight*boundary_weight*distance_ok*(support>0)*(twice_area[face_ids]>1e-12)
    arrays={'uv':uv,'center_uv':uv[:,0],'colors':colors,'sample_weight':sample_weight,'confidence':confidence,
            'atlas_indices':ids,'bilinear_weights':tap_weight,'raw_point_index':np.arange(len(points),dtype=np.int64),
            'raw_points_normalized':points,'surface_xyz':surface_xyz,'face_id':face_ids,'barycentric':bary,
            'surface_distance':distance,'normal_cos_abs':cosine,'normal_planarity':planarity,
            'distance_weight':distance_weight,'normal_weight':normal_weight,'boundary_weight':boundary_weight,
            'local_point_spacing':spacing,'footprint_radius_world':radius,'footprint_retained_scale':retained,
            'footprint_effective_radius_world':np.linalg.norm(sample_xyz-surface_xyz[:,None],axis=-1).max(axis=1),
            'sample_interpolation_coverage':coverage}
    tensors={k:torch.from_numpy(np.ascontiguousarray(v)).to(torch.long if np.asarray(v).dtype.kind in 'iu' else torch.float32) for k,v in arrays.items()}
    if not (confidence>0).any():raise RuntimeError('No geometrically supported raw observations')
    files=[manifest_path,raw_path,object_path,atlas_path]
    report={'object':name,'point_count':len(points),'positive_confidence_points':int((confidence>0).sum()),
            'distance_rejected_points':int((~distance_ok).sum()),'no_atlas_interpolation_points':int((support<=0).sum()),
            'normalization_max_error':normalization_error,'raw_RGB_max_error':color_error,
            'closest_point_barycentric_max_error':query_error,'UV_islands':int(components.max()+1),
            'surface_distance':_summary(distance),'confidence':_summary(confidence),'normal_cos_abs':_summary(cosine),
            'normal_planarity':_summary(planarity),'local_point_spacing':_summary(spacing),
            'requested_footprint_radius':_summary(radius),'footprint_offset_retained_scale':_summary(retained[:,1:]),
            'fraction_offset_samples_clipped_to_triangle':float((retained[:,1:]<1).mean()),
            'boundary_weights':_summary(boundary_weight),'boundary_edge_counts':boundary_stats,
            'atlas_shape':list(atlas_faces.shape),'config':asdict(config),'device':'CPU','elapsed_seconds':time.perf_counter()-started,
            'labels_or_GT_files_read':False,'source_files':[str(f) for f in files],'source_sha256':{str(f):_sha(f) for f in files},
            'module_sha256':_sha(__file__),'coordinate_convention':'Original PLY affine equals saved input-PC frame',
            'texture_convention':'Broad legacy top-down PNG; original OBJ UV bottom-left; y=1-2*v; no modulo',
            'confidence_interpretation':'Distance x unoriented-PCA-normal x open/sharp/UV-boundary geometric heuristic; not probability',
            'footprint_interpretation':'Five point-spacing tangent samples clipped inside closest triangle, island-normalized bilinear taps; conservative approximation, not sensor PSF'}
    return {**tensors,'atlas_shape':tuple(atlas_faces.shape),'report':report}


def observations_to(observations:dict[str,Any],device)->dict[str,Any]:
    """Move cached tensors once before optimization; retain report metadata."""
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in observations.items()}


def sample_observation_colors(atlas:torch.Tensor,observations:dict[str,Any])->torch.Tensor:
    """Differentiably return footprint-averaged Nx3 raw-point predictions."""
    if atlas.ndim==4 and atlas.shape[0]==1:atlas=atlas[0]
    if atlas.ndim!=3 or atlas.shape[0]!=3 or tuple(atlas.shape[-2:])!=tuple(observations['atlas_shape']):raise ValueError('Expected RGB atlas matching observation cache')
    ids=observations['atlas_indices'].to(atlas.device)
    weights=observations['bilinear_weights'].to(device=atlas.device,dtype=atlas.dtype)
    samples=atlas.reshape(3,-1)[:,ids.reshape(-1)].reshape(3,*ids.shape)
    rgb=(samples*weights[None]).sum(dim=-1).permute(1,2,0)
    kernel=observations['sample_weight'].to(device=atlas.device,dtype=atlas.dtype)
    return (rgb*kernel[...,None]).sum(dim=1)


def point_observation_loss(atlas:torch.Tensor,observations:dict[str,Any],*,charbonnier_epsilon:float=.001,reduction:str='mean')->torch.Tensor:
    """Confidence-normalized raw RGB loss; only atlas receives gradients.

    Mean = sum(confidence * mean_RGB rho(pred-color))/sum(confidence).
    Reduction none returns weighted per-point errors. Zero support is a
    differentiable zero; points are never randomly resampled inside this loss.
    """
    if not math.isfinite(charbonnier_epsilon) or charbonnier_epsilon<0 or reduction not in {'mean','none'}:raise ValueError('Invalid epsilon or reduction')
    prediction=sample_observation_colors(atlas.float(),observations)
    target=observations['colors'].to(device=atlas.device,dtype=prediction.dtype)
    confidence=observations['confidence'].to(device=atlas.device,dtype=prediction.dtype)
    residual=prediction-target
    rho=torch.sqrt(residual.square()+charbonnier_epsilon**2)-charbonnier_epsilon if charbonnier_epsilon else residual.abs()
    weighted=rho.mean(dim=-1)*confidence
    return weighted if reduction=='none' else weighted.sum()/confidence.sum().clamp_min(1e-12)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root',type=Path,default=ROOT/'datasets/surface_detail_v1_broad_v1')
    p.add_argument('--object',required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error('Observation output must be new')
    observations=build_observations(a.dataset_root/a.object)
    a.out.mkdir(parents=True,exist_ok=False);torch.save(observations,a.out/'observations.pt')
    (a.out/'report.json').write_text(json.dumps(observations['report'],indent=2)+'\n')
    print(json.dumps(observations['report'],indent=2),flush=True)

if __name__=='__main__':main()
