#!/usr/bin/env python3
"""Native-chart high-frequency supervision with optional evidence-band residuals.

P0 outputs are GT-supervised per-object fits. Shared checkpoints use only the
listed train objects; evaluation labels are loaded AFTER input-only inference.
This remains a diagnostic protocol, not official full54 evaluation.
"""
from __future__ import annotations
# Explicit independent copy of scripts/train_surface_detail_study.py
# Source SHA256 at copy time: 1c7f653f5f7eece735b91d0a3fe3e1048af323cb4bc4759f6001e137a1d7dc3c
# New evidence/spectrum implementation; the source file remains unchanged.
import argparse, copy, gc, hashlib, json, math, random, resource, shutil, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from train_surface_detail import ObjectData, read_tensor_file, json_write, masked_l1, gradient, perceptual_crop, rgb_image, valid_bbox
from models.surface_detail.evidence_restorer import SurfaceEvidenceRestorer as SurfaceDetailRestorer, masked_gaussian_lowpass
from pointdreamer.surface_detail_joint import prepare_sparse_patch_fusion, fuse_sparse_patch_residuals
from pointdreamer.surface_detail_export import export_standard_viewer_mesh


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


HF_SIGMAS = (1.0, 2.0)
SPECTRUM_CONFIG_KEYS = ('spectrum_mode', 'low_gain', 'high_gain', 'chroma_gain', 'evidence_floor', 'blur_sigma', 'evidence_tau')


def source_fingerprints(entry=None):
    """Hash this implementation and every retained direct implementation dependency."""
    relative = (
        'scripts/train_surface_evidence_detail.py',
        'models/surface_detail/evidence_restorer.py',
        'scripts/train_surface_detail_study.py',
        'scripts/train_surface_detail.py',
        'pointdreamer/surface_detail_joint.py',
        'pointdreamer/surface_detail_sampling.py',
        'pointdreamer/surface_detail_patch_selection.py',
        'models/surface_detail/restorer.py',
        'models/surface_detail/nafnet.py',
        'pointdreamer/surface_detail_export.py',
    )
    paths = [ROOT / name for name in relative]
    if entry is not None:
        paths.append(Path(entry).resolve())
    return {str(path.relative_to(ROOT)): sha(path) for path in dict.fromkeys(paths)}


def validate_evidence_checkpoint_config(checkpoint):
    """Prevent the new entry points from silently applying new defaults to old runs."""
    config = checkpoint['config']
    model_config = checkpoint['model_config']
    missing = [key for key in SPECTRUM_CONFIG_KEYS if key not in config or key not in model_config]
    if missing:
        raise ValueError('Evidence checkpoint misses explicit model/training settings: ' + str(missing))
    changed = [key for key in SPECTRUM_CONFIG_KEYS if config[key] != model_config[key]]
    if changed:
        raise ValueError('Checkpoint model/config spectrum settings disagree: ' + str(changed))
    if config.get('hf_sigmas') != list(HF_SIGMAS) or 'hf_weight' not in config:
        raise ValueError('Evidence checkpoint misses the declared native-chart HF objective')


def chart_high_frequency_loss(prediction, target, mask, sigmas=HF_SIGMAS):
    """RGB high-pass L1 on fully valid native-chart Gaussian neighborhoods.

    Both signals use the same GT-valid AND reconstructed-surface-valid mask.
    A center is supervised only if its full radius=ceil(3*sigma) neighborhood
    is valid; the patch exterior is invalid. Patch/scale terms are averaged
    equally. Empty terms are differentiable zero and never change sampling.
    This is chart mask safety, not UV-island or geodesic filtering.
    """
    if prediction.ndim != 4 or prediction.shape != target.shape:
        raise ValueError('HF prediction and target must have equal BCHW shapes')
    if mask.shape != (prediction.shape[0], 1, *prediction.shape[-2:]):
        raise ValueError('HF mask must be B1HW matching prediction')
    prediction = prediction.float()
    target = target.float()
    mask = (mask > 0.5).to(dtype=prediction.dtype).detach()
    safe_prediction = torch.where(mask.bool(), prediction, torch.zeros_like(prediction))
    safe_target = torch.where(mask.bool(), target, torch.zeros_like(target))
    terms = []
    stats = {}
    for sigma in sigmas:
        radius = int(math.ceil(3 * sigma))
        invalid = F.pad(1 - mask, (radius, radius, radius, radius), value=1)
        interior = (F.max_pool2d(invalid, 2 * radius + 1, stride=1) == 0).to(mask.dtype)
        prediction_high = safe_prediction - masked_gaussian_lowpass(safe_prediction, mask, sigma)
        target_high = safe_target - masked_gaussian_lowpass(safe_target, mask, sigma)
        count = interior.sum(dim=(1, 2, 3))
        per_patch = ((prediction_high - target_high).abs() * interior).sum(dim=(1, 2, 3))
        per_patch = per_patch / (count * prediction.shape[1]).clamp_min(1)
        term = per_patch.mean()
        terms.append(term)
        key = format(sigma, 'g').replace('.', 'p')
        stats['hf_sigma_' + key + '_l1'] = float(term.detach())
        stats['hf_sigma_' + key + '_valid_pixels'] = int(count.sum().detach())
        stats['hf_sigma_' + key + '_valid_pixels_per_patch'] = [int(v) for v in count.detach().cpu().tolist()]
        stats['hf_sigma_' + key + '_empty_patches'] = int((count == 0).sum().detach())
    return torch.stack(terms).mean(), stats


def move_tree(value,device):
    if torch.is_tensor(value):return value.to(device)
    if isinstance(value,dict):return {k:move_tree(v,device) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(move_tree(v,device) for v in value)
    if isinstance(value,list):return [move_tree(v,device) for v in value]
    return value


class StudyData(ObjectData):
    def __init__(self,path,args,device,with_labels):
        a=copy.copy(args);self.rejected_training_views=[]
        if with_labels:
            accepted=[]
            for vi in a.train_views:
                label=read_tensor_file(path/f'labels_train/view_{vi:03d}.pt')
                if bool(label.get('accepted',True)):accepted.append(vi)
                else:self.rejected_training_views.append(vi)
            if len(accepted)<2:raise RuntimeError(f'Fewer than two accepted training views for {path.name}; exclude by geometry QA before training')
            a.train_views=accepted;a.eval_views=list(accepted)
        super().__init__(path,a,device,with_labels=with_labels)
        if args.patch_selection=='geometry':
            from pointdreamer.surface_detail_patch_selection import select_geometry_patches
            self.patches=[item for vi in a.train_views for item in self.make_patches(vi,a.crop,1000000)]
            all_maps=[self.sparse_map(item) for item in self.patches]
            selected=select_geometry_patches(self.patches,all_maps,self.atlas['face_id'],self.input['vertices'],self.input['faces'],per_view_budget=a.patches_per_view,atlas_valid=self.atlas['valid'])
            self.patches=[self.patches[i] for i in selected];self.patch_maps=[all_maps[i] for i in selected]
        else:self.patch_maps=[self.sparse_map(item) for item in self.patches]
        exact=[np.sort(m[0].cpu().numpy()) for m in self.patch_maps]
        coarse=[set((idx//128).tolist()) for idx in exact]
        self.pair_options=[]
        for i,c in enumerate(coarse):
            scores=[]
            for j,d in enumerate(coarse):
                if i==j:continue
                score=len(c & d)/max(1,min(len(c),len(d)))
                if score>.05:
                    shared=np.intersect1d(exact[i],exact[j],assume_unique=True).size
                    if shared>=32:scores.append((shared/max(1,min(len(exact[i]),len(exact[j]))),j))
            scores.sort(reverse=True)
            self.pair_options.append([j for _,j in scores[:8]])
        self.eligible=[i for i,neighbors in enumerate(self.pair_options) if neighbors]
        if with_labels and not self.eligible:raise RuntimeError(f'No truly overlapping training patch pairs: {path.name}')
        self.plan_cache=OrderedDict();self.camera_cache={}

    def move(self,device):
        self.plan_cache.clear()
        for name in ('base','sources','valid','maps','point_ids','point_colors','render_data','patch_maps'):
            setattr(self,name,move_tree(getattr(self,name),device))
        self.device=torch.device(device)
        return self

    def pair(self,rng):
        i=rng.choice(self.eligible);return [i,rng.choice(self.pair_options[i])]

    def conditions(self,ids,condition):
        parts=[self.patch(self.patches[i]) for i in ids]
        ref=torch.cat([a for a,b in parts]);src=torch.cat([b for a,b in parts])
        if condition=='single':src=src[:,:1]
        elif condition=='atlas_only':
            ref=ref.clone();ref[:,3:11]=0;ref[:,15:16]=0
            src=torch.zeros_like(src)
            src[:,:,:3]=ref[:,None,:3];src[:,:,3:4]=ref[:,None,14:15]
        return ref,src

    def plan(self,ids,overlap):
        key=tuple(ids)+(bool(overlap),)
        if key in self.plan_cache:
            self.plan_cache.move_to_end(key);return self.plan_cache[key]
        plan=prepare_sparse_patch_fusion([self.patch_maps[i] for i in ids],self.base.shape[-2:],device=self.device,with_overlap=overlap)
        self.plan_cache[key]=plan
        if len(self.plan_cache)>4:self.plan_cache.popitem(last=False)
        return plan


class ObjectPool:
    """Keep input caches in CPU memory; only one object resides on the GPU."""
    def __init__(self,names,args):self.names=names;self.args=args;self.items={};self.active=None;self.load_seconds=0.
    def get(self,name):
        if self.active==name:return self.items[name]
        if self.active is not None:self.items[self.active].move('cpu')
        ts=time.perf_counter()
        if name not in self.items:
            a=copy.copy(self.args);a.eval_views=list(a.train_views)
            self.items[name]=StudyData(self.args.dataset/name,a,torch.device('cuda'),with_labels=True)
        else:self.items[name].move('cuda')
        self.active=name;self.load_seconds+=time.perf_counter()-ts
        return self.items[name]
    def offload(self):
        if self.active is not None:self.items[self.active].move('cpu');self.active=None


def label_patch(data,item):
    vi,(x0,y0,x1,y1)=item;l=data.labels[vi]
    return l['target'][:,y0:y1,x0:x1].float().to(data.device),l['valid'][:,y0:y1,x0:x1].float().to(data.device)


def choose_render_view(data,ids,requested):
    key=tuple(ids)+(requested,)
    if key in data.camera_cache:return data.camera_cache[key]
    supports=[]
    for i in ids:
        plan=data.plan([i],False);support=torch.zeros_like(data.base[:1]).reshape(-1)
        support[plan.atlas_indices[plan.weight_sum>1e-8]]=1;supports.append(support.reshape_as(data.base[:1]))
    candidates=list(dict.fromkeys([requested]+list(data.args.train_views)))
    checked=[]
    for vi in candidates:
        counts=[int((data.render_data[vi]['valid']*(data.render_support(s,vi)>.1)).sum()) for s in supports]
        checked.append((min(counts),vi,counts))
        if min(counts)>=32:break
    _,vi,counts=max(checked,key=lambda row:row[0])
    data.camera_cache[key]=(vi,counts)
    return vi,counts


def atlas_losses(data,atlas,support,rvi,lpips_fn):
    r=data.render_data[rvi];render=data.render(atlas,rvi)
    mask=r['valid']*(data.render_support(support,rvi)>.1)
    color=masked_l1(render,r['target'],mask)
    edge=masked_l1(gradient(render[None]),gradient(r['target'][None]),mask[None])
    perception=perceptual_crop(lpips_fn,render,r['target'],mask) if mask.sum()>32 else atlas.sum()*0
    point=data.point_loss(atlas,support)
    return color,edge,perception,point


def train_step(data,model,lpips_fn,ids,rvi,args):
    ref,src=data.conditions(ids,args.condition)
    collect_evidence=args.spectrum_mode=='evidence'
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.amp):output=model(ref,src,return_diagnostics=collect_evidence)
    delta,diagnostics=output if collect_evidence else (output,{})
    delta=delta.float();chart=[];targets=[];hf_masks=[]
    for k,i in enumerate(ids):
        gt,m=label_patch(data,data.patches[i]);chart.append(masked_l1(ref[k,:3]+delta[k],gt,m))
        targets.append(gt)
        hf_masks.append(((m > .5) & (ref[k,14:15] > .5)).float())
    chart_loss=torch.stack(chart).mean()
    hf_loss,hf_stats=chart_high_frequency_loss(ref[:,:3].float()+delta,torch.stack(targets),torch.stack(hf_masks),args.hf_sigmas)
    flat=(gradient(ref[:,:3]).abs().mean(1,keepdim=True)<.015).float()*ref[:,14:15]
    reg=(delta.abs()*flat).sum()/(flat.sum()*3).clamp_min(1)
    overlap=delta.sum()*0
    if args.fusion=='independent':
        losses=[]
        for k,i in enumerate(ids):
            atlas,support=fuse_sparse_patch_residuals(data.base,delta[k:k+1],data.plan([i],False))
            losses.append(atlas_losses(data,atlas,support,rvi,lpips_fn))
        color,edge,perception,point=[torch.stack([row[j] for row in losses]).mean() for j in range(4)]
    else:
        if args.overlap_weight:
            atlas,support,overlap=fuse_sparse_patch_residuals(data.base,delta,data.plan(ids,True),return_overlap_loss=True)
        else:atlas,support=fuse_sparse_patch_residuals(data.base,delta,data.plan(ids,False))
        color,edge,perception,point=atlas_losses(data,atlas,support,rvi,lpips_fn)
    loss=args.chart_weight*chart_loss+args.render_weight*(color+.1*edge+.1*perception)+args.point_weight*point+.01*reg+args.overlap_weight*overlap+args.hf_weight*hf_loss
    stats={'loss':float(loss.detach()),'chart_l1':float(chart_loss.detach()),'render_l1':float(color.detach()),'lpips':float(perception.detach()),'point_mae':float(point.detach()),'overlap_l1':float(overlap.detach()),'residual_abs_mean':float(delta.detach().abs().mean()),'self_pair':ids[0]==ids[1]}
    stats.update(hf_l1=float(hf_loss.detach()),hf_weight=args.hf_weight,**hf_stats)
    if collect_evidence:
        valid=ref[:,14:15]>.5
        confidence=diagnostics['evidence_confidence'][valid].float()
        stats['evidence_valid_pixels']=confidence.numel()
        if confidence.numel():
            quantiles=torch.quantile(confidence,confidence.new_tensor([.1,.5,.9]))
            stats.update(evidence_confidence_mean=float(confidence.mean()),
                evidence_confidence_p10=float(quantiles[0]),evidence_confidence_p50=float(quantiles[1]),evidence_confidence_p90=float(quantiles[2]))
            for key in ('evidence_gate','evidence_raw_support','evidence_agreement','evidence_source_count'):
                stats[key+'_mean']=float(diagnostics[key][valid].float().mean())
        else:
            stats.update({key:None for key in ('evidence_confidence_mean','evidence_confidence_p10','evidence_confidence_p50','evidence_confidence_p90','evidence_gate_mean','evidence_raw_support_mean','evidence_agreement_mean','evidence_source_count_mean')})
    return loss,stats


def checkpoint(path,model,opt,step,rng,args,names):
    torch.save({'model':model.state_dict(),'model_config':model.configuration(),'optimizer':opt.state_dict(),'step':step,'training_objects':names,'seed':args.seed,'python_sampling_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'config':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'diagnostic_only':True},path)


def infer(data,model,args):
    total=torch.zeros_like(data.base.reshape(3,-1));weights=torch.zeros_like(total[:1]);model.eval()
    with torch.no_grad():
        for i in range(len(data.patches)):
            ref,src=data.conditions([i],args.condition)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.amp):delta=model(ref,src).float()
            idx,grid,w=data.patch_maps[i]
            vals=F.grid_sample(delta,grid,align_corners=False,padding_mode='border')[0,:,0]
            total.index_add_(1,idx,vals*w[None]);weights.index_add_(1,idx,w[None])
    return data.base+(total/weights.clamp_min(1e-8)).reshape_as(data.base),(weights>1e-8).reshape(1,*data.base.shape[-2:])


def add_eval_labels(data,args):
    """Called only after a static atlas has been predicted and saved."""
    for vi in args.eval_views:
        path=data.path/f'labels_eval/view_{vi:03d}.pt'
        if not path.exists():path=data.path/f'labels_train/view_{vi:03d}.pt'
        l=read_tensor_file(path);r=data.render_data[vi]
        r['label_accepted']=bool(l.get('accepted',True))
        r['target']=F.interpolate(l['target'].float()[None],size=(args.render_size,args.render_size),mode='area')[0].to(data.device)
        r['valid']=F.interpolate(l['valid'].float()[None],size=(args.render_size,args.render_size),mode='nearest')[0].to(data.device)*r['mask']


def evaluate_one(name,model,lpips_fn,args,training_names,out,atlas_transform=None,with_evaluation_labels=True):
    started=time.perf_counter();out.mkdir(parents=True,exist_ok=True)
    data=StudyData(args.dataset/name,args,torch.device('cuda'),with_labels=False)
    atlas,coverage=infer(data,model,args) if atlas_transform is None else atlas_transform(data)
    rgb_image(atlas).save(out/'restored_atlas.png');rgb_image(data.base).save(out/'baseline_atlas.png');rgb_image(coverage.float().repeat(3,1,1)).save(out/'coverage.png')
    metadata_path=out/'resolved_run.json'
    metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    metadata.update({**{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'object':name,'training_objects':training_names,'evaluation_object_held_out':name not in training_names,'evaluation_labels_requested':with_evaluation_labels})
    json_write(metadata_path,metadata)
    srcdir=ROOT/'output/10_大狠劲视觉补图/195_PAGather/conflict_anchor/recon'/(name+'_195_pa_gather_conflict_anchor')/'models'
    meshdir=out/'models';meshdir.mkdir(exist_ok=True)
    for ext in ('obj','mtl'):shutil.copy2(srcdir/f'model_normalized.{ext}',meshdir/f'model_normalized.{ext}')
    rgb_image(atlas).save(meshdir/'model_normalized.png')
    viewer_export=export_standard_viewer_mesh(meshdir,out/'viewer_models')
    # Pure inference exits before opening ANY evaluation label.
    if not with_evaluation_labels:
        result={'mode':'input_only_inference','object':name,'training_objects':training_names,'evaluation_labels_loaded':False,'elapsed_seconds':time.perf_counter()-started,'mesh':str(meshdir/'model_normalized.obj'),'viewer_mesh':viewer_export['viewer_mesh'],'viewer_export_qa':viewer_export['manifest_path'],'atlas_valid_coverage':float((coverage*data.valid).sum()/data.valid.sum().clamp_min(1))}
        json_write(out/'result.json',result)
        del data;gc.collect();torch.cuda.empty_cache();return result
    # No evaluation labels may affect the predicted atlas above.
    add_eval_labels(data,args);ev=out/'evaluation';ev.mkdir(exist_ok=True);rows=[]
    role='unseen_object_validation' if name not in training_names else 'training_object_diagnostic'
    with torch.no_grad():
        for vi in args.eval_views:
            r=data.render_data[vi];target=r['target'];m=r['valid']
            baseline=data.render(data.base,vi);pred=data.render(atlas.clamp(0,1),vi)
            eligible=not getattr(args,'accepted_eval_views_only',False) or r['label_accepted']
            row={'view':vi,'role':role,'camera_role':'training_camera' if vi in args.train_views else 'heldout_camera',
                 'geometry_qa_accepted':r['label_accepted'],'metric_eligible':eligible,
                 'metric_exclusion_reason':None if eligible else 'pretraining geometry QA rejected this camera; retained for visualization'}
            for key,img in [('baseline',baseline),('restored',pred)]:
                row[key+'_mae']=float(masked_l1(img,target,m));row[key+'_lpips_crop']=float(perceptual_crop(lpips_fn,img,target,m))
                mse=((img-target).square()*m).sum()/(m.sum()*3).clamp_min(1)
                row[key+'_psnr']=float(-10*torch.log10(mse.clamp_min(1e-10)))
                rgb_image(img).save(ev/f'view_{vi:03d}_{key}.png')
            rgb_image(target*r['mask']+1-r['mask']).save(ev/f'view_{vi:03d}_GT.png');rows.append(row)
        metrics={'diagnostic':role,'training_objects':training_names,'static_atlas_saved_before_labels_loaded':True,'views':rows,'point_mae_baseline':float(data.point_loss(data.base)),'point_mae_restored':float(data.point_loss(atlas)),'atlas_valid_coverage':float((coverage*data.valid).sum()/data.valid.sum().clamp_min(1))}
    json_write(ev/'metrics.json',metrics)
    json_write(out/'result.json',{'mode':role,'object':name,'elapsed_seconds':time.perf_counter()-started,'peak_gpu_memory_gib':torch.cuda.max_memory_allocated()/2**30,'metrics':rows,'mesh':str(meshdir/'model_normalized.obj'),'viewer_mesh':viewer_export['viewer_mesh'],'viewer_export_qa':viewer_export['manifest_path']})
    del data;gc.collect();torch.cuda.empty_cache();return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--train-objects',nargs='+',required=True);p.add_argument('--eval-objects',nargs='+')
    p.add_argument('--steps',type=int,default=2000);p.add_argument('--block-updates',type=int,default=4)
    p.add_argument('--fusion',choices=['independent','joint'],default='joint');p.add_argument('--condition',choices=['multiview','single','atlas_only'],default='multiview')
    p.add_argument('--overlap-weight',type=float,default=0.)
    p.add_argument('--point-weight',type=float,default=.2);p.add_argument('--chart-weight',type=float,default=.25);p.add_argument('--render-weight',type=float,default=1.)
    p.add_argument('--train-views',nargs='+',type=int,default=[0,4,9,14]);p.add_argument('--eval-views',nargs='+',type=int,default=[0,4,9,14,2,5])
    p.add_argument('--crop',type=int,default=256);p.add_argument('--render-size',type=int,default=512);p.add_argument('--sources',type=int,default=4)
    p.add_argument('--patch-selection',choices=['legacy','geometry'],default='legacy')
    p.add_argument('--patches-per-view',type=int,default=12);p.add_argument('--widths',nargs=4,type=int,default=[64,128,256,384]);p.add_argument('--residual-max',type=float,default=.5)
    p.add_argument('--accepted-eval-views-only',action='store_true',help='Flag geometry-QA rejected cameras as excluded from main aggregate; keep raw scores and all images')
    p.add_argument('--source-fusion',choices=['moments','quality'],default='moments')
    p.add_argument('--backbone',choices=['unet','nafnet'],default='nafnet')
    p.add_argument('--spectrum-mode',choices=['off','fixed','evidence'],default='off',help='L: off; F: fixed; E: input-only evidence, all with native-chart HF supervision')
    p.add_argument('--low-gain',type=float,default=.1);p.add_argument('--high-gain',type=float,default=.45)
    p.add_argument('--chroma-gain',type=float,default=.25);p.add_argument('--evidence-floor',type=float,default=.1)
    p.add_argument('--blur-sigma',type=float,default=2.);p.add_argument('--evidence-tau',type=float,default=.02)
    p.add_argument('--hf-weight',type=float,default=1.)
    p.set_defaults(hf_sigmas=list(HF_SIGMAS))
    p.add_argument('--naf-width',type=int,default=32)
    p.add_argument('--naf-encoder-blocks',nargs=3,type=int,default=[1,1,1])
    p.add_argument('--naf-middle-blocks',type=int,default=12)
    p.add_argument('--naf-decoder-blocks',nargs=3,type=int,default=[1,1,1])
    p.add_argument('--initial-state',type=Path,help='Frozen architecture-specific initial weights with matched public layers')
    p.add_argument('--preload-train-cache',action='store_true',help='Populate all CPU object caches before update timing')
    p.add_argument('--lr',type=float,default=2e-4);p.add_argument('--point-distance',type=float,default=.02);p.add_argument('--depth-tolerance',type=float,default=.0005)
    p.add_argument('--seed',type=int,default=20260906);p.add_argument('--log-every',type=int,default=100)
    p.add_argument('--checkpoint-every',type=int,default=500);p.add_argument('--resume',type=Path);p.add_argument('--inference-only',action='store_true')
    p.add_argument('--snapshot-steps',nargs='*',type=int,default=[],help='Predeclared diagnostic checkpoints retained during one continuous run')
    p.add_argument('--skip-final-evaluation',action='store_true',help='Train only; evaluate frozen checkpoints in a separate process')
    p.add_argument('--no-amp',dest='amp',action='store_false');p.set_defaults(amp=True)
    args=p.parse_args()
    if not math.isfinite(args.hf_weight) or args.hf_weight<0:p.error('hf-weight must be finite and nonnegative')
    if args.inference_only and not args.resume:p.error('--inference-only requires --resume')
    if args.steps<1 or args.checkpoint_every<1 or args.block_updates<1:p.error('steps, checkpoint-every and block-updates must be positive')
    if len(args.snapshot_steps)!=len(set(args.snapshot_steps)) or any(x<1 or x>args.steps for x in args.snapshot_steps):p.error('snapshot-steps must be distinct and within [1,steps]')
    if args.inference_only and args.skip_final_evaluation:p.error('inference-only cannot skip inference')
    if args.out.exists() and not args.resume:p.error('output already exists; choose a fresh directory')
    if args.fusion=='independent' and args.overlap_weight:p.error('overlap loss requires joint fusion')
    if args.condition=='atlas_only' and args.point_weight:p.error('atlas-only control must use --point-weight 0')
    args.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    random.seed(args.seed);rng=random.Random(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    names=args.train_objects;eval_names=args.eval_objects or names
    split=json.loads((ROOT/'docs/experiments/surface_detail_split_v1.json').read_text())
    if len(names)!=len(set(names)):p.error('duplicate training objects')
    if set(names)-set(split['train']):p.error('training objects must belong to the preregistered train split')
    if set(eval_names)&set(split['test']):p.error('test objects are reserved; this pilot entry point does not evaluate them')
    for name in (eval_names if args.inference_only else names+eval_names):
        if not (args.dataset/name/'manifest.json').is_file():p.error(f'missing object manifest: {name}')
    started=time.perf_counter()
    model=SurfaceDetailRestorer(decoder_channels=tuple(args.widths),residual_max=args.residual_max,
        fusion_mode=args.source_fusion,backbone=args.backbone,naf_width=args.naf_width,
        naf_encoder_blocks=tuple(args.naf_encoder_blocks),naf_middle_blocks=args.naf_middle_blocks,
        naf_decoder_blocks=tuple(args.naf_decoder_blocks),spectrum_mode=args.spectrum_mode,
        low_gain=args.low_gain,high_gain=args.high_gain,chroma_gain=args.chroma_gain,evidence_floor=args.evidence_floor,
        blur_sigma=args.blur_sigma,evidence_tau=args.evidence_tau).cuda()
    if args.initial_state and not args.resume:
        initial=read_tensor_file(args.initial_state)
        if initial['model_config']!=model.configuration():raise ValueError('Initial-state model config mismatch')
        model.load_state_dict(initial['model'],strict=True)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.99),weight_decay=1e-4);start=0
    if args.resume:
        ck=read_tensor_file(args.resume)
        validate_evidence_checkpoint_config(ck)
        if ck['model_config']!=model.configuration():raise ValueError('checkpoint model config mismatch')
        if ck['training_objects']!=names:raise ValueError('checkpoint train objects mismatch')
        invariant=('condition','fusion','overlap_weight','point_weight','chart_weight','render_weight','train_views','crop','render_size','sources','patches_per_view','patch_selection','block_updates','lr','seed','depth_tolerance','point_distance','amp','hf_weight','hf_sigmas',*SPECTRUM_CONFIG_KEYS)
        changed=[k for k in invariant if ck['config'].get(k)!=getattr(args,k)]
        architecture_defaults={'source_fusion':'moments','backbone':'nafnet','naf_width':32,
            'naf_encoder_blocks':[1,1,1],'naf_middle_blocks':12,'naf_decoder_blocks':[1,1,1]}
        changed += [k for k,v in architecture_defaults.items() if ck['config'].get(k,v)!=getattr(args,k)]
        if args.initial_state and ck['config'].get('initial_state') not in (None,str(args.initial_state)):
            changed.append('initial_state')
        if changed:raise ValueError(f'Checkpoint experiment config mismatch: {changed}')
        if not args.inference_only and args.steps<ck['step']:raise ValueError('steps precede resume checkpoint')
        model.load_state_dict(ck['model'])
        if not args.inference_only:
            opt.load_state_dict(ck['optimizer']);start=ck['step'];rng.setstate(ck['python_sampling_rng'])
    loss_fn=None
    if not args.inference_only:
        import lpips
        loss_fn=lpips.LPIPS(net='vgg').cuda().eval()
        for q in loss_fn.parameters():q.requires_grad_(False)
    if args.resume and not args.inference_only:
        torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
    resolved={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    resolved.update(parameters=sum(q.numel() for q in model.parameters()),patch_forwards_per_update=2,split_sha256=sha(ROOT/'docs/experiments/surface_detail_split_v1.json'),source_hashes=source_fingerprints(Path(__file__)))
    naf_source=ROOT/'models/surface_detail/nafnet.py'
    if naf_source.exists():resolved['source_hashes'][str(naf_source.relative_to(ROOT))]=sha(naf_source)
    resolved['initial_state_sha256']=sha(args.initial_state) if args.initial_state else None
    json_write(args.out/'resolved_run.json',resolved)
    order_rng=random.Random(args.seed+71);block_schedule=[]
    while len(block_schedule)*args.block_updates<args.steps:
        cycle=list(names);order_rng.shuffle(cycle);block_schedule.extend(cycle)
    json_write(args.out/'sampling_schedule.json',{'block_updates':args.block_updates,'object_blocks':block_schedule,'pair_rng_seed':args.seed})
    pool=ObjectPool(names,args);times=[];counts={n:0 for n in names}
    if not args.inference_only:
        if args.preload_train_cache:
            preload_started=time.perf_counter()
            for name in names:pool.get(name)
            pool.offload()
            print(json.dumps({'preloaded_training_objects':len(pool.items),'seconds':time.perf_counter()-preload_started}),flush=True)
        with (args.out/'train_log.jsonl').open('a' if args.resume else 'w') as log:
            for step in range(start+1,args.steps+1):
                name=block_schedule[(step-1)//args.block_updates];data=pool.get(name);ids=data.pair(rng)
                candidates=[v for v in data.args.train_views if v!=data.patches[ids[0]][0]]
                rvi=rng.choice(candidates or data.args.train_views)
                requested_rvi=rvi;rvi,valid_counts=choose_render_view(data,ids,requested_rvi)
                model.train();torch.cuda.synchronize();ts=time.perf_counter()
                opt.zero_grad(set_to_none=True);loss,stats=train_step(data,model,loss_fn,ids,rvi,args)
                if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss at step {step}')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(norm):raise RuntimeError(f'nonfinite gradient at step {step}')
                opt.step();torch.cuda.synchronize();seconds=time.perf_counter()-ts;times.append(seconds);counts[name]+=1
                row={'step':step,'object':name,'patch_ids':ids,'render_view':rvi,'requested_render_view':requested_rvi,'independent_valid_render_pixels':valid_counts,'seconds':seconds,'gradient_norm_before_clip':float(norm.detach()),**stats};log.write(json.dumps(row)+'\n')
                if step==1 or step%args.log_every==0:print(json.dumps(row),flush=True);log.flush()
                if step==args.steps or step%args.checkpoint_every==0:checkpoint(args.out/'checkpoint_latest.pt',model,opt,step,rng,args,names)
                if step in args.snapshot_steps:
                    snapshot=args.out/f'checkpoint_step_{step:06d}.pt'
                    if snapshot.exists():raise FileExistsError(f'Refusing to replace frozen snapshot: {snapshot}')
                    checkpoint(snapshot,model,opt,step,rng,args,names)
                    log.flush()
                    print(json.dumps({'snapshot_saved':str(snapshot),'step':step,'object_update_counts_this_invocation':counts}),flush=True)
        pool.offload()
        json_write(args.out/'training_data_qa.json',{name:{'accepted_views':data.args.train_views,'rejected_views':data.rejected_training_views,'patch_count':len(data.patches),'eligible_pair_anchor_count':len(data.eligible),'manifest_sha256':sha(data.path/'manifest.json')} for name,data in pool.items.items()})
    training_seconds=time.perf_counter()-started
    # Release training labels and objects before any validation inference.
    del pool;gc.collect();torch.cuda.empty_cache()
    metrics={}
    for name in ([] if args.skip_final_evaluation else eval_names):
        dest=args.out if names==eval_names and len(names)==1 else args.out/name
        metrics[name]=evaluate_one(name,model,loss_fn,args,names,dest,with_evaluation_labels=not args.inference_only)
    runtime={'elapsed_seconds':time.perf_counter()-started,'training_and_loading_seconds':training_seconds,'mean_update_seconds_after_20':float(np.mean(times[20:])) if len(times)>20 else None,'first_100_updates_after_20_mean_seconds':float(np.mean(times[20:120])) if len(times)>=120 else None,'peak_gpu_memory_gib':torch.cuda.max_memory_allocated()/2**30,'object_update_counts_this_invocation':counts,'updates_this_invocation':len(times),'peak_cpu_memory_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20}
    json_write(args.out/'runtime.json',runtime);json_write(args.out/'metrics.json',metrics)
    print(json.dumps({'completed':str(args.out),'runtime':runtime}),flush=True)

if __name__=='__main__':main()
