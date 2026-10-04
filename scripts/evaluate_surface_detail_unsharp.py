#!/usr/bin/env python3
"""Island-confined ordinary sharpening control on four P1 validation objects.

Six fixed parameter pairs are evaluated under the shared study's diagnostic
protocol. One parameter pair is selected by the average over objects, then views.
This is validation selection, not an unbiased test-set result.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import find_objects, gaussian_filter
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def face_uv_components(face_uvs_idx):
    """UV islands are edge-connected faces; touching at one vertex is insufficient."""
    faces=np.asarray(face_uvs_idx,dtype=np.int64)
    if faces.ndim!=2 or faces.shape[1]!=3 or (faces<0).any():
        raise ValueError('Expected nonnegative triangular face UV indices')
    parent=np.arange(len(faces));rank=np.zeros(len(faces),dtype=np.int16)
    def root(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a=root(a);b=root(b)
        if a==b:return
        if rank[a]<rank[b]:a,b=b,a
        parent[b]=a
        if rank[a]==rank[b]:rank[a]+=1
    owners={}
    for face_id,tri in enumerate(faces):
        for a,b in [(tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])]:
            if a==b:continue
            key=(min(a,b),max(a,b))
            if key in owners:union(face_id,owners[key])
            else:owners[key]=face_id
    roots=np.array([root(i) for i in range(len(faces))]);_,labels=np.unique(roots,return_inverse=True)
    return labels.astype(np.int32)


def atlas_island_ids(face_id,face_uvs_idx):
    face_id=np.asarray(face_id,dtype=np.int64);components=face_uv_components(face_uvs_idx)
    valid=face_id>=0
    if valid.any() and face_id[valid].max()>=len(components):raise ValueError('Atlas face ID exceeds geometry face count')
    island_ids=np.full(face_id.shape,-1,dtype=np.int32)
    island_ids[valid]=components[face_id[valid]]
    return island_ids,components


def island_unsharp(atlas_hwc,island_ids,amount,radius):
    """Mask-normalized Gaussian unsharp; radius is sigma in atlas texels.

    Each ROI excludes every other island and invalid texel from its convolution.
    Gutter/background pixels are copied verbatim from the base atlas.
    """
    atlas=np.asarray(atlas_hwc,dtype=np.float32);ids=np.asarray(island_ids,dtype=np.int32)
    if atlas.shape[:2]!=ids.shape or atlas.shape[-1]!=3:raise ValueError('Expected HWC RGB and matching HW island IDs')
    if amount<0 or radius<=0:raise ValueError('amount must be nonnegative and Gaussian sigma positive')
    output=atlas.copy()
    boxes=find_objects(ids+1)
    for island,box in enumerate(boxes):
        if box is None:continue
        labels=ids[box];mask=(labels==island).astype(np.float32)
        crop=atlas[box]
        numerator=gaussian_filter(crop*mask[...,None],sigma=(radius,radius,0),mode='constant',cval=0,truncate=3)
        denominator=gaussian_filter(mask,sigma=radius,mode='constant',cval=0,truncate=3)
        blurred=numerator/np.maximum(denominator[...,None],1e-12)
        sharpened=np.clip(crop+float(amount)*(crop-blurred),0,1)
        target=output[box];target[mask>0]=sharpened[mask>0]
    return output


def cpu_self_test(out):
    triangles=np.array([[0,1,2],[2,1,3],[4,5,6],[6,5,7],[7,8,9]])
    components=face_uv_components(triangles)
    assert components[0]==components[1] and components[2]==components[3]
    assert components[1]!=components[2] and components[3]!=components[4], 'UV vertex-only contact must not merge islands'
    ids=np.full((12,15),-1,dtype=np.int32);ids[2:10,2:7]=0;ids[2:10,7:12]=1
    atlas=np.full((12,15,3),.37,dtype=np.float32);atlas[ids==0]=[.7,.1,.2];atlas[ids==1]=[.1,.2,.8]
    flat_errors=[]
    for amount in [.25,.5,1.]:
        for radius in [.5,1.]:
            result=island_unsharp(atlas,ids,amount,radius)
            error=float(np.abs(result-atlas).max());flat_errors.append(error);assert error<3e-7
            assert np.array_equal(result[ids<0],atlas[ids<0]), 'Background/gutters must remain bytewise unchanged'
    pattern=atlas.copy();pattern[5,5,1]=.6
    result=island_unsharp(pattern,ids,1.,1.)
    assert result[5,5,1]>pattern[5,5,1], 'Impulse must be sharpened'
    assert np.max(np.abs(result[ids==1]-atlas[ids==1]))<3e-7,'Sharpening must not affect adjacent island'
    brute=pattern.copy()
    for island in [0,1]:
        mask=(ids==island).astype(np.float32)
        blur=gaussian_filter(pattern*mask[...,None],sigma=(1.,1.,0),mode='constant',truncate=3)/np.maximum(gaussian_filter(mask,sigma=1.,mode='constant',truncate=3)[...,None],1e-12)
        candidate=np.clip(pattern+(pattern-blur),0,1);brute[mask>0]=candidate[mask>0]
    brute_error=float(np.abs(result-brute).max());assert brute_error<3e-7
    identity=island_unsharp(pattern,ids,0.,.5);assert np.array_equal(identity,pattern)
    report={'passed':True,'device':'cpu','uv_components':components.tolist(),'constant_preservation_max_abs_error':max(flat_errors),
            'cropped_vs_full_masked_gaussian_max_abs_error':brute_error,'background_exactly_preserved':True,
            'adjacent_island_isolation':True,'corner_only_uv_contact_does_not_merge':True,'identity_amount_zero_exact':True,
            'script_sha256':sha(__file__)}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'datasets/surface_detail_v1_p1')
    parser.add_argument('--split',type=Path,default=ROOT/'docs/experiments/surface_detail_split_v1.json')
    parser.add_argument('--out',type=Path,default=ROOT/'output/12_surface_detail_v1/p1_unsharp_validation')
    parser.add_argument('--cpu-self-test',action='store_true')
    parser.add_argument('--render-size',type=int,default=512)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();torch.set_num_threads(4)
    if args.cpu_self_test:
        cpu_self_test(args.out/'cpu_self_test.json');return
    if args.out.exists() and not args.resume:parser.error('Choose a fresh output directory or pass --resume')
    args.out.mkdir(parents=True,exist_ok=True);cpu_self_test(args.out/'cpu_self_test.json')
    from scripts.train_surface_detail_study import evaluate_one
    import lpips
    split=json.loads(args.split.read_text());names=split['pilot_validation']
    if len(names)!=4 or set(names)&set(split['train']+split['test']):raise RuntimeError('Expected exactly four frozen validation objects')
    for name in names:
        m=json.loads((args.dataset/name/'manifest.json').read_text())
        if m['split']!='validation' or m['split_sha256']!=sha(args.split):raise RuntimeError('Validation manifest role/hash mismatch')
    study_args=SimpleNamespace(dataset=args.dataset,train_views=[0,4,9,14],eval_views=[0,4,9,14,2,5],
                               crop=256,render_size=args.render_size,sources=4,patches_per_view=12,
                               point_distance=.02,depth_tolerance=.0005,patch_selection='geometry',condition='multiview',amp=False)
    params=[(amount,radius) for amount in [.25,.5,1.] for radius in [.5,1.]]
    resolved={'method':'B2 ordinary UV-island-confined unsharp','candidate_parameters':[{'amount':a,'radius_sigma_texels':r} for a,r in params],
              'validation_objects':names,'selection':'one global parameter pair minimizes mean(per-object mean(six-view diagnostic LPIPS crop)); ties prefer smaller amount then radius',
              'selection_bias':'Parameters are selected on these four validation objects. Report all candidates; selected score is not a test estimate.',
              'source':'Frozen195 base2048; no learned weights, no GT read by atlas_transform',
              'island_definition':'edge connectivity of face_uvs_idx; atlas pixels inherit island from atlas face_id',
              'blur':'per-island normalized Gaussian; sigma in 2048-atlas texels; truncate3; constant outside mask; invalid texels unchanged',
              'render_size':args.render_size,'views':study_args.eval_views,'split_sha256':sha(args.split),
              'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/train_surface_detail_study.py',ROOT/'scripts/train_surface_detail.py']},
              'cache_manifests':{name:sha(args.dataset/name/'manifest.json') for name in names}}
    resolved_path=args.out/'resolved_run.json'
    if args.resume and resolved_path.exists() and json.loads(resolved_path.read_text())!=resolved:
        raise RuntimeError('Cannot resume after control parameters, code, split or input manifests changed')
    resolved_path.write_text(json.dumps(resolved,indent=2,ensure_ascii=False)+'\n')
    lpips_fn=lpips.LPIPS(net='vgg').cuda().eval()
    for parameter in lpips_fn.parameters():parameter.requires_grad_(False)
    start=time.perf_counter();candidates=[];island_cache={}
    for amount,radius in params:
        tag=f'amount_{amount:g}_radius_{radius:g}';folder=args.out/tag;folder.mkdir(exist_ok=True);objects={}
        for name in names:
            destination=folder/name
            if args.resume and (destination/'evaluation/metrics.json').is_file():
                metrics=json.loads((destination/'evaluation/metrics.json').read_text())
            else:
                def transform(data):
                    if name not in island_cache:
                        ids,components=atlas_island_ids(data.atlas['face_id'].cpu().numpy(),data.input['face_uvs_idx'].cpu().numpy())
                        island_cache[name]=(ids,int(components.max())+1)
                    ids,island_count=island_cache[name]
                    base=data.base.detach().cpu().permute(1,2,0).numpy();before=time.perf_counter()
                    restored=island_unsharp(base,ids,amount,radius)
                    atlas=torch.from_numpy(restored).permute(2,0,1).to(data.device)
                    manifest={'amount':amount,'radius_sigma_texels':radius,'island_count':island_count,'valid_texels':int((ids>=0).sum()),
                              'background_max_abs_change':float(np.abs(restored[ids<0]-base[ids<0]).max()) if (ids<0).any() else 0.,
                              'valid_mean_abs_change':float(np.abs(restored[ids>=0]-base[ids>=0]).mean()),
                              'filter_cpu_seconds':time.perf_counter()-before,'GT_loaded_for_transform':False}
                    destination.mkdir(exist_ok=True);(destination/'unsharp_metadata.json').write_text(json.dumps(manifest,indent=2)+'\n')
                    return atlas,data.valid
                metrics=evaluate_one(name,None,lpips_fn,study_args,[],destination,atlas_transform=transform)
            rows=metrics['views'];objects[name]={'baseline_lpips':float(np.mean([r['baseline_lpips_crop'] for r in rows])),
                                               'restored_lpips':float(np.mean([r['restored_lpips_crop'] for r in rows])),
                                               'baseline_mae':float(np.mean([r['baseline_mae'] for r in rows])),
                                               'restored_mae':float(np.mean([r['restored_mae'] for r in rows])),
                                               'baseline_psnr':float(np.mean([r['baseline_psnr'] for r in rows])),
                                               'restored_psnr':float(np.mean([r['restored_psnr'] for r in rows])),
                                               'point_mae_baseline':metrics['point_mae_baseline'],'point_mae_restored':metrics['point_mae_restored']}
        row={'tag':tag,'amount':amount,'radius_sigma_texels':radius,'objects':objects,
             'mean_diagnostic_lpips':float(np.mean([o['restored_lpips'] for o in objects.values()])),
             'baseline_mean_diagnostic_lpips':float(np.mean([o['baseline_lpips'] for o in objects.values()]))}
        candidates.append(row);(folder/'summary.json').write_text(json.dumps(row,indent=2,ensure_ascii=False)+'\n')
        print('[candidate] '+json.dumps({k:v for k,v in row.items() if k!='objects'}),flush=True)
    chosen=min(candidates,key=lambda c:(c['mean_diagnostic_lpips'],c['amount'],c['radius_sigma_texels']))
    result={'selected_global_parameters':{'amount':chosen['amount'],'radius_sigma_texels':chosen['radius_sigma_texels'],'tag':chosen['tag']},
            'selected_validation_mean_diagnostic_lpips':chosen['mean_diagnostic_lpips'],'baseline_mean_diagnostic_lpips':chosen['baseline_mean_diagnostic_lpips'],
            'candidates':candidates,'selection_bias':resolved['selection_bias'],'elapsed_seconds':time.perf_counter()-start,
            'all_static_meshes_and_atlases_saved':True,'gpu':torch.cuda.get_device_name(),'peak_gpu_memory_gib':torch.cuda.max_memory_allocated()/2**30}
    (args.out/'selection.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print('[done] '+json.dumps({k:v for k,v in result.items() if k!='candidates'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
