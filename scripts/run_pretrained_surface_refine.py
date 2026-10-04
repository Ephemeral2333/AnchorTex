#!/usr/bin/env python3
"""Input-only 2x2 frozen PiSA prior / raw colored point atlas refinement.

Each stage is resumable only when its saved provenance and payload hashes match.
No labels or original textured meshes may be opened in this process. Evaluation
is a separate executable launched after all fixed-budget optimization finishes.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, os, random, shutil, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.pretrained_surface_prior import sha, FrozenPisa
from pointdreamer.surface_detail_sampling import sample_atlas
from pointdreamer.surface_detail_export import export_standard_viewer_mesh


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)


def rgb(t):return Image.fromarray((t.detach().cpu().float().clamp(0,1).permute(1,2,0).numpy()*255+.5).astype(np.uint8))
def tensor(im):return torch.from_numpy(np.array(im.convert('RGB'),copy=True)).permute(2,0,1).float()/255

def load(path):return torch.load(path,map_location='cpu',weights_only=False)

def masked(error,mask):return (error*mask).sum()/(error.shape[-3]*mask.sum()).clamp_min(1)
def robust(a,b,mask):return masked(((a-b).square()+1e-6).sqrt()-1e-3,mask)

def install_guard():
    audit={'enabled':True,'forbidden_reads':[],'open_count':0,'scope':'Python audit open; optimization subprocess only'}
    gt=(ROOT/'datasets/google_scanned_objects/meshes/google_scanned_objects').resolve()
    def hook(event,args):
        if event!='open':return
        audit['open_count']+=1
        try:p=Path(os.fsdecode(args[0])).resolve()
        except (TypeError,ValueError):return
        if any(v in {'labels_train','labels_eval'} for v in p.parts) or p==gt or gt in p.parents:
            audit['forbidden_reads'].append(str(p));raise PermissionError('GT/label read forbidden: '+str(p))
    sys.addaudithook(hook);return audit


def render(atlas,view):return sample_atlas(atlas,view['uv'],view['mask'],background=(1,1,1),wrap_uv=True)[0]


def make_geometry(data_path,output):
    import nvdiffrast.torch as dr
    from utils.camera_utils import create_cameras
    from scripts.export_surface_detail_dataset import raster_mesh
    payload=load(data_path/'input/object.pt');ctx=dr.RasterizeCudaContext()
    mesh=SimpleNamespace(**{k:payload[k].cuda() for k in ['vertices','faces','uvs','face_uvs_idx']})
    cams,_,eyes,_=create_cameras(8,1.6,1024,'fibonacci_sphere',torch.device('cuda'))
    base=payload['base_atlas'].float().cuda();views=[]
    for i,cam in enumerate(cams):
        g=raster_mesh(mesh,mesh.vertices,cam,1024,ctx)
        mask=g['mask'].float();interior=1-F.max_pool2d((1-mask)[None],5,1,2)[0]
        eye=torch.as_tensor(eyes[i],device='cuda').float();direction=F.normalize(eye-g['position'],dim=-1)
        cosine=(g['normal'].permute(1,2,0)*direction).sum(-1).abs()[None]
        # Gentle grazing-angle downweight, independent of all RGB predictions.
        g['loss_mask']=interior*cosine.square();g['eye']=eye
        g['base_render']=render(base,g)
        low=F.interpolate(g['base_render'][None],size=(512,512),mode='area')[0]
        output.mkdir(parents=True,exist_ok=True);rgb(low).save(output/f'view_{i:03d}_input.png')
        rgb(g['base_render']).save(output/f'view_{i:03d}_base.png')
        keep=['uv','mask','depth','position','normal','face_id','camera_matrix','camera_view_matrix','loss_mask','base_render','eye']
        item={k:g[k].detach().cpu() for k in keep};torch.save(item,output/f'view_{i:03d}.pt');views.append(item)
    matrices=torch.stack([x['camera_matrix'] for x in views]);err=float((matrices-payload['source_camera_matrix'].float()).abs().max())
    if err>1e-5:raise RuntimeError('Fibonacci camera differs from input source cameras')
    write(output/'complete.json',{'complete':True,'camera_distribution':'fibonacci_sphere8','source_camera_matrix_max_error':err,'view_hashes':{p.name:sha(p) for p in output.iterdir() if p.suffix in ['.pt','.png']},'input_sha256':sha(data_path/'input/object.pt')})
    return views


def verify_geometry(data_path,directory):
    record=json.loads((directory/'complete.json').read_text())
    if record['input_sha256']!=sha(data_path/'input/object.pt'):raise RuntimeError('Changed input cache')
    for name,digest in record['view_hashes'].items():
        if sha(directory/name)!=digest:raise RuntimeError('Changed geometry/render '+name)


def seam_pairs(payload,device):
    faces=payload['faces'].numpy();uv_idx=payload['face_uvs_idx'].numpy();uv=payload['uvs'].float();edge_map={};pairs=[]
    for fi,face in enumerate(faces):
        for a,b in [(0,1),(1,2),(2,0)]:
            va,vb=int(face[a]),int(face[b]);ua,ub=int(uv_idx[fi,a]),int(uv_idx[fi,b])
            if va>vb:va,vb,ua,ub=vb,va,ub,ua
            key=(va,vb)
            if key in edge_map:
                oa,ob=edge_map[key]
                if (oa,ob)!=(ua,ub):
                    for t in [.25,.5,.75]:pairs.append(torch.stack([(1-t)*uv[ua]+t*uv[ub],(1-t)*uv[oa]+t*uv[ob]]))
            else:edge_map[key]=(ua,ub)
    return torch.stack(pairs).to(device) if pairs else torch.empty(0,2,2,device=device)


def prior_consistency(views,targets,atlas_geometry):
    """Input-geometry visible same-surface RGB disagreement before atlas fitting."""
    positions=atlas_geometry['position'].reshape(-1,3);ids=torch.where(atlas_geometry['valid'].flatten())[0][::97];xyz=positions[ids].cuda()
    colors=[];baseline=[];vis=[]
    for v,target in zip(views,targets):
        matrix=v['camera_matrix'].cuda();clip=F.pad(xyz,(0,1),value=1)@matrix.T;ndc=clip[:,:3]/clip[:,3:].clamp_min(1e-8)
        grid=ndc[:,:2].clone();grid[:,1]*=-1;grid=grid[None,None]
        depth=F.grid_sample(v['depth'].cuda()[None],grid,mode='nearest',align_corners=False)[0,0,0]
        mask=F.grid_sample(v['loss_mask'].cuda()[None],grid,mode='nearest',align_corners=False)[0,0,0]
        visible=(grid[0,0].abs()<1).all(-1)&((ndc[:,2]-depth).abs()<.0005)&(mask>.05)
        colors.append(F.grid_sample(target[None].cuda(),grid,align_corners=False)[0,:,0]);baseline.append(F.grid_sample(v['base_render'][None].cuda(),grid,align_corners=False)[0,:,0]);vis.append(visible)
    vis=torch.stack(vis);total=0;errs=[0.,0.]
    for a in range(8):
        for b in range(a+1,8):
            m=vis[a]&vis[b];total+=int(m.sum())
            for j,c in enumerate([baseline,colors]):errs[j]+=float((c[a][:,m]-c[b][:,m]).abs().sum())
    return {'pair_samples':total,'baseline_pair_rgb_mae':errs[0]/max(3*total,1),'prior_pair_rgb_mae':errs[1]/max(3*total,1),'interpretation':'same input surface; includes interpolation/resampling error; no GT, not shared-atlas tautology'}


def optimize(name,method,data_path,shared,out,config,steps,loss_fn):
    from scripts.pretrained_surface_observations import point_observation_loss
    start=time.perf_counter();out.mkdir(parents=True,exist_ok=True)
    payload=load(data_path/'input/object.pt');ag=load(data_path/'geometry_cache/atlas.pt')
    base=payload['base_atlas'].float().cuda();valid=ag['valid'].float().cuda();delta=torch.nn.Parameter(torch.zeros_like(base))
    observations=load(shared/'observations.pt');observations={k:(v.cuda() if torch.is_tensor(v) else v) for k,v in observations.items()}
    seams=seam_pairs(payload,'cuda');views=[load(shared/'geometry'/f'view_{i:03d}.pt') for i in range(8)]
    views=[{k:v.cuda() for k,v in x.items() if k in ['uv','mask','loss_mask','base_render']} for x in views]
    p=method in ['R10','R11'];o=method in ['R01','R11']
    targets=[tensor(Image.open(shared/'targets'/f'view_{i:03d}.png')).cuda() for i in range(8)] if p else None
    prior_hashes={f'view_{i:03d}.png':sha(shared/'targets'/f'view_{i:03d}.png') for i in range(8)} if p else {}
    opt=torch.optim.Adam([delta],lr=config['lr'],betas=(.9,.99));rng=random.Random(config['seed']);cycle=[];rows=[]
    lower=torch.maximum(torch.full_like(base,-config['residual_max']),-base);upper=torch.minimum(torch.full_like(base,config['residual_max']),1-base)
    init_point=float(point_observation_loss(base,observations).detach());pixel_count=float(valid.sum());flat_masks=[]
    for v in views:
        b=v['base_render'];gx=F.pad((b[:,:,1:]-b[:,:,:-1]).abs().mean(0,keepdim=True),(0,1));gy=F.pad((b[:,1:,:]-b[:,:-1,:]).abs().mean(0,keepdim=True),(0,0,0,1))
        flat_masks.append(v['loss_mask']*((gx+gy)<config['flat_edge_threshold']))
    with (out/'optimization_log.jsonl').open('a') as log:
        for step in range(1,steps+1):
            if not cycle:cycle=list(range(8));rng.shuffle(cycle)
            i=cycle.pop();v=views[i];atlas=base+delta*valid;pred=render(atlas,v);m=v['loss_mask'];b=v['base_render'];zero=delta.sum()*0
            color=robust(pred,targets[i],m) if p else zero
            if p:
                pp=pred*m+(1-m);tt=targets[i]*m+(1-m)
                lp=loss_fn(F.interpolate(pp[None],(512,512),mode='area')*2-1,F.interpolate(tt[None],(512,512),mode='area')*2-1).mean()
            else:lp=zero
            point=point_observation_loss(atlas,observations) if o else zero
            cm=F.avg_pool2d(m[None],32,32);coarse=robust(F.avg_pool2d(pred[None],32,32),F.avg_pool2d(b[None],32,32),cm)
            diff=pred-b;dx=(diff[:,:,1:]-diff[:,:,:-1]).abs();dy=(diff[:,1:,:]-diff[:,:-1,:]).abs();fm=flat_masks[i]
            flat=(masked(dx,fm[:,:,1:]*fm[:,:,:-1])+masked(dy,fm[:,1:,:]*fm[:,:-1,:]))*.5
            if len(seams):
                sp=sample_atlas(delta,seams[None],background=(0,0,0),wrap_uv=True)[0];seam=(sp[:,:,0]-sp[:,:,1]).abs().mean()
            else:seam=zero
            residual=(delta.abs()*valid).sum()/max(3*pixel_count,1)
            loss=color+config['lpips_weight']*lp+config['point_weight']*point+config['coarse_weight']*coarse+config['flat_weight']*flat+config['seam_weight']*seam+config['residual_weight']*residual
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective')
            opt.zero_grad(set_to_none=True);loss.backward()
            if step==1:
                grad=delta.grad
                if grad is None or not torch.isfinite(grad).all() or float(grad.abs().sum())==0:raise RuntimeError('No finite atlas gradient')
                write(out/'gradient_qa.json',{'passed':True,'gradient_abs_sum':float(grad.abs().sum()),'invalid_gradient_sum':float((grad.abs()*(1-valid)).sum())})
            opt.step()
            with torch.no_grad():delta.copy_(torch.maximum(torch.minimum(delta,upper),lower)*valid)
            if step==1 or step%25==0 or step==steps:
                torch.cuda.synchronize();row={'step':step,'view':i,'loss':float(loss),'prior_color':float(color),'prior_lpips':float(lp),'point':float(point),'coarse':float(coarse),'flat':float(flat),'seam':float(seam),'residual':float(residual),'seconds':time.perf_counter()-start};log.write(json.dumps(row)+'\n');log.flush();rows.append(row)
                print(json.dumps({'event':'optimize','object':name,'method':method,**row}),flush=True)
    atlas=(base+delta*valid).detach().clamp(0,1);torch.save({'atlas':atlas.cpu()},out/'restored_atlas.pt');rgb(atlas).save(out/'restored_atlas.png');rgb(base).save(out/'baseline_atlas.png')
    manifest=json.loads((data_path/'manifest.json').read_text());source=ROOT/manifest['input_fingerprints']['geometry']['path'];models=out/'models';models.mkdir(exist_ok=True)
    for suffix in ['obj','mtl']:shutil.copy2(source.with_suffix('.'+suffix),models/('model_normalized.'+suffix))
    rgb(atlas).save(models/'model_normalized.png');viewer=export_standard_viewer_mesh(models,out/'viewer_models')
    for i,v in enumerate(views):rgb(render(atlas,v)).save(out/f'optimization_view_{i:03d}.png')
    final_point=float(point_observation_loss(atlas,observations));record={'complete':True,'object':name,'method':method,'mode':'input_only_per_object_texture_optimization','shared_model_training':False,'GT_used_for_optimization':False,'atlas_updates':steps,'optimization_view_ids':list(range(8)),'optimization_camera_distribution':'fibonacci_sphere8','eval_views':[0,4,9,14,2,5],'prior_target_hashes':prior_hashes,'prior_enabled':p,'observations_enabled':o,'initial_atlas_sha256':sha(out/'baseline_atlas.png'),'final_atlas_sha256':sha(models/'model_normalized.png'),'float_atlas_sha256':sha(out/'restored_atlas.pt'),'observations_sha256':sha(shared/'observations.pt'),'config_sha256':sha(config['_config_path']),'initial_point_objective':init_point,'final_point_objective':final_point,'elapsed_seconds':time.perf_counter()-start,'valid_texel_count':int(pixel_count),'seam_samples':len(seams),'geometry_sha256':sha(models/'model_normalized.obj'),'viewer_mesh':viewer['viewer_mesh']}
    write(out/'optimization.json',record);write(out/'resolved_run.json',record);write(out/'result.json',record)
    return record


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,required=True);ap.add_argument('--dataset',type=Path,default=ROOT/'datasets/surface_detail_v1_broad_v1');ap.add_argument('--objects',nargs='+',required=True);ap.add_argument('--phase',choices=['prepare','prior','optimize','all'],default='all');ap.add_argument('--steps',type=int,default=300);ap.add_argument('--engineering',action='store_true');a=ap.parse_args()
    if a.steps<1 or (not a.engineering and a.steps!=300):ap.error('Frozen formal budget is 300')
    a.root.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.cuda.reset_peak_memory_stats();audit=install_guard();started=time.perf_counter()
    config={'seed':20260908,'steps':a.steps,'lr':.005,'residual_max':.25,'point_weight':1.,'lpips_weight':.1,'coarse_weight':.25,'flat_weight':.05,'seam_weight':.05,'residual_weight':.001,'flat_edge_threshold':.005,'prior':'PiSA-SR default pixel+semantic LoRA','prior_input':512,'prior_target':1024,'atlas':2048,'optimization_cameras':'fibonacci_sphere8 radius1.6 original source frame','prompt':'','precision':'BF16 prior / FP32 atlas','tiling':False,'target_reuse':'same PNG payload for R10/R11','loss_normalization':'color/point/coarse/flat normalized by weighted support and channels; seam mean over corresponding edge pairs; LPIPS 512 full render masked foreground','geometry':'fixed','methods':['R01','R10','R11'],'objects':a.objects,'engineering_only':a.engineering,'dataset':str(a.dataset.resolve()),'GT_used_for_optimization':False}
    cp=a.root/'protocol.json'
    if cp.exists() and json.loads(cp.read_text())!=config:raise RuntimeError('Existing protocol differs')
    if not cp.exists():write(cp,config)
    config['_config_path']=str(cp);results=[]
    tracked=['scripts/run_pretrained_surface_refine.py','scripts/pretrained_surface_prior.py','scripts/pretrained_surface_observations.py','scripts/export_surface_detail_dataset.py','pointdreamer/surface_detail_sampling.py','pointdreamer/surface_detail_export.py','utils/camera_utils.py','third_party/PiSA-SR/pisasr.py','third_party/PiSA-SR/src/my_utils/wavelet_color_fix.py']
    current={v:sha(ROOT/v) for v in tracked};sources=a.root/'source_hashes.json'
    if sources.exists() and json.loads(sources.read_text())!=current:raise RuntimeError('Implementation changed since run started; use a fresh root')
    if not sources.exists():write(sources,current)
    try:
        if a.phase in ['prepare','all']:
            from scripts.pretrained_surface_observations import build_observations
            for name in a.objects:
                if time.perf_counter()-started>14400:raise TimeoutError('Four-hour execution budget reached')
                shared=a.root/'shared'/name;shared.mkdir(parents=True,exist_ok=True);dp=a.dataset/name
                if (shared/'geometry/complete.json').exists():verify_geometry(dp,shared/'geometry')
                else:make_geometry(dp,shared/'geometry')
                if not (shared/'observations.pt').exists():
                    obs=build_observations(dp);torch.save(obs,shared/'observations.pt');write(shared/'observations_summary.json',{k:v for k,v in obs.items() if not torch.is_tensor(v)})
                print(json.dumps({'event':'prepared','object':name}),flush=True);gc.collect();torch.cuda.empty_cache()
        if a.phase in ['prior','all']:
            prior=FrozenPisa(ROOT/'pretrained_models/pisa_sr/sd21_base',ROOT/'pretrained_models/pisa_sr/pisa_sr.pkl');write(a.root/'pisa_merge_qa.json',prior.merge_qa);write(a.root/'prior_provenance.json',prior.provenance)
            for name in a.objects:
                if time.perf_counter()-started>14400:raise TimeoutError('Four-hour execution budget reached')
                shared=a.root/'shared'/name;target=shared/'targets';target.mkdir(exist_ok=True);verify_geometry(a.dataset/name,shared/'geometry')
                for i in range(8):
                    dest=target/f'view_{i:03d}.png';meta=dest.with_suffix('.json');seed=int(hashlib.sha256(f"{config['seed']}:{name}:{i}".encode()).hexdigest()[:8],16)
                    if dest.exists() and meta.exists():
                        if sha(dest)!=json.loads(meta.read_text())['sha256']:raise RuntimeError('Changed prior target')
                        continue
                    im,record=prior(Image.open(shared/'geometry'/f'view_{i:03d}_input.png'),seed);im.save(dest);record.update(prior_provenance_sha256=sha(a.root/'prior_provenance.json'),sha256=sha(dest),input_sha256=sha(shared/'geometry'/f'view_{i:03d}_input.png'));write(meta,record);print(json.dumps({'event':'prior','object':name,'view':i,**record}),flush=True)
                views=[load(shared/'geometry'/f'view_{i:03d}.pt') for i in range(8)];targets=[tensor(Image.open(target/f'view_{i:03d}.png')) for i in range(8)]
                write(shared/'prior_consistency.json',prior_consistency(views,targets,load(a.dataset/name/'geometry_cache/atlas.pt')));del views,targets;gc.collect()
            del prior;gc.collect();torch.cuda.empty_cache()
        if a.phase in ['optimize','all']:
            import lpips
            loss_fn=lpips.LPIPS(net='vgg').cuda().eval();loss_fn.requires_grad_(False)
            for name in a.objects:
                if time.perf_counter()-started>14400:raise TimeoutError('Four-hour execution budget reached')
                shared=a.root/'shared'/name;verify_geometry(a.dataset/name,shared/'geometry')
                for method in config['methods']:
                    dest=a.root/method/f'step_{a.steps:06d}'/name
                    if (dest/'optimization.json').exists():
                        r=json.loads((dest/'optimization.json').read_text())
                        if not r['complete'] or r['config_sha256']!=sha(cp) or sha(dest/'restored_atlas.pt')!=r['float_atlas_sha256']:raise RuntimeError('Existing result provenance mismatch')
                    else:
                        # Preserve interrupted attempts, restart same fixed schedule/init.
                        if dest.exists():dest.rename(dest.with_name(name+'.interrupted.'+str(time.time_ns())))
                        r=optimize(name,method,a.dataset/name,shared,dest,config,a.steps,loss_fn)
                    results.append(r);gc.collect();torch.cuda.empty_cache()
        write(a.root/f'{a.phase}_execution.json',{'complete':True,'phase':a.phase,'objects':a.objects,'results':results,'elapsed_seconds':time.perf_counter()-started,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'audit':audit})
    except Exception as e:
        write(a.root/f'{a.phase}_execution.json',{'complete':False,'phase':a.phase,'error':repr(e),'elapsed_seconds':time.perf_counter()-started,'audit':audit});raise
    finally:write(a.root/f'{a.phase}_no_label_audit.json',{**audit,'passed':not audit['forbidden_reads']})
if __name__=='__main__':main()
