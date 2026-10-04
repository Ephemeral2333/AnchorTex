#!/usr/bin/env python3
"""P0 surface-chart restoration with differentiable atlas writeback.

This executable runs a per-object overfit diagnostic, NOT an object-held-out
benchmark. It consumes the separated input/geometry/label exporter schema.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from models.surface_detail.restorer import SurfaceDetailRestorer
from pointdreamer.surface_detail_sampling import make_atlas_patch_map, sample_atlas
from pointdreamer.surface_detail_export import export_standard_viewer_mesh


def read_tensor_file(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def rgb_image(t):
    return Image.fromarray((t.detach().float().cpu().clamp(0,1).permute(1,2,0).numpy()*255+.5).astype(np.uint8))


def json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def masked_l1(a,b,m):
    return ((a-b).abs()*m).sum()/(m.sum()*a.shape[-3]).clamp_min(1)


def gradient(x):
    g=x.mean(1,keepdim=True)
    k=g.new_tensor([[1,0,-1],[2,0,-2],[1,0,-1]])[None,None]/4
    return torch.cat([F.conv2d(g,k,padding=1),F.conv2d(g,k.transpose(-1,-2),padding=1)],1)


def valid_bbox(mask,pad=8):
    ys,xs=torch.where(mask.squeeze()>0)
    if len(xs)==0:
        return (0,0,mask.shape[-1],mask.shape[-2])
    return (max(0,int(xs.min())-pad),max(0,int(ys.min())-pad),min(mask.shape[-1],int(xs.max())+pad+1),min(mask.shape[-2],int(ys.max())+pad+1))


def project_atlas(atlas,view):
    if 'atlas_projected_ndc' in view:
        return view['atlas_projected_ndc'].float()
    pos=atlas['position'].float()
    matrix=view.get('camera_ndc_matrix',view.get('camera_matrix',view.get('world_to_clip')))
    if matrix is None:
        raise KeyError('Exporter must provide atlas_projected_ndc or camera_ndc_matrix')
    clip=F.pad(pos,(0,1),value=1) @ matrix.float().T
    return clip[...,:3]/clip[...,3:].clamp_min(1e-8)


class ObjectData:
    def __init__(self,path,args,device,with_labels=True):
        self.path=path; self.device=device; self.args=args
        self.input=read_tensor_file(path/'input/object.pt')
        self.base=self.input['base_atlas'].float().to(device)
        self.sources=self.input['source'].float().to(device)
        self.atlas=read_tensor_file(path/'geometry_cache/atlas.pt')
        self.valid=self.atlas['valid'].bool().reshape(1,*self.base.shape[-2:]).to(device)
        self.views={};self.labels={};self.maps={};self.patches=[]
        view_ids=sorted(set(args.train_views+args.eval_views))
        for vi in view_ids:
            v=read_tensor_file(path/f'geometry_cache/view_{vi:03d}.pt')
            self.views[vi]=v
            if with_labels:
                self.labels[vi]=read_tensor_file(path/f'labels_train/view_{vi:03d}.pt')
            if vi in args.train_views:
                ndc=project_atlas(self.atlas,v).to(device)
                h,w=v['mask'].shape[-2:]
                mapping=make_atlas_patch_map(ndc[None],v['depth'].float().to(device)[None],[[0,0,w,h]],self.valid,reference_mask=v['mask'].float().to(device)[None],depth_tolerance=args.depth_tolerance,edge_window='none',atlas_face_ids=self.atlas['face_id'].to(device),reference_face_ids=v['face_id'].to(device)[None,None])
                keep=mapping.weight[0,0].reshape(-1)>0
                idx=torch.where(keep)[0]
                self.maps[vi]=(idx,mapping.grid[0].reshape(-1,2)[idx].detach(),mapping.weight[0,0].reshape(-1)[idx].detach())
                self.patches.extend(self.make_patches(vi,args.crop,args.patches_per_view))
                del ndc,mapping
        if not self.patches:
            raise RuntimeError('No usable reference patches')
        self.point_ids=None;self.point_colors=None
        if 'points_xyz' in self.input and 'points_rgb' in self.input:
            from scipy.spatial import cKDTree
            positions=self.atlas['position'].float().reshape(-1,3).numpy()
            ids=np.flatnonzero(self.atlas['valid'].numpy().reshape(-1)>0)
            tree=cKDTree(positions[ids])
            dist,nearest=tree.query(self.input['points_xyz'].numpy(),workers=2)
            good=dist<args.point_distance
            self.point_ids=torch.from_numpy(ids[nearest[good]]).long().to(device)
            self.point_colors=self.input['points_rgb'][good].float().to(device).T
        self.render_data={}
        for vi in view_ids:
            v=self.views[vi]
            uv=v['uv'].float().permute(2,0,1)[None]
            mask=v['mask'].float()[None]
            uv=uv[0].permute(1,2,0).to(device)
            native_mask=mask[0].to(device)
            mask=F.interpolate(mask,size=(args.render_size,args.render_size),mode='nearest')[0].to(device)
            self.render_data[vi]={'uv':uv,'mask':mask,'native_mask':native_mask}
            if with_labels:
                l=self.labels[vi]
                target=F.interpolate(l['target'].float()[None],size=(args.render_size,args.render_size),mode='area')[0].to(device)
                valid=F.interpolate(l['valid'].float()[None],size=(args.render_size,args.render_size),mode='nearest')[0].to(device)*mask
                self.render_data[vi].update(target=target,valid=valid)

    def make_patches(self,vi,crop,limit):
        v=self.views[vi];mask=v['mask'][0].float();h,w=mask.shape
        x0,y0,x1,y1=valid_bbox(mask)
        stride=max(1,crop//2)
        startsx=list(range(max(0,x0-crop//4),max(x0+1,x1-crop//2),stride))
        startsy=list(range(max(0,y0-crop//4),max(y0+1,y1-crop//2),stride))
        scored=[];seen=set()
        base=v['reference'][:3].float()
        g=gradient(base[None])[0].abs().mean(0)
        for y in startsy:
            for x in startsx:
                x=min(max(0,x),w-crop);y=min(max(0,y),h-crop)
                box=(x,y,x+crop,y+crop)
                if box in seen:continue
                seen.add(box);m=mask[y:y+crop,x:x+crop]
                if m.mean()<.15:continue
                score=float((g[y:y+crop,x:x+crop]*m).sum()/m.sum().clamp_min(1))
                scored.append((score,vi,box))
        # Spread the inference budget between details and representative coverage.
        scored.sort(reverse=True,key=lambda a:a[0])
        high=scored[:limit//2]
        rest=scored[limit//2:]
        if len(rest)>limit-len(high):
            indexes=np.linspace(0,len(rest)-1,limit-len(high),dtype=int)
            rest=[rest[i] for i in indexes]
        return [(vi,box) for _,vi,box in high+rest]

    def patch(self,item):
        vi,(x0,y0,x1,y1)=item;v=self.views[vi]
        ref=v['reference'][:,y0:y1,x0:x1].float().to(self.device)[None]
        grid=v['source_grid'][:,y0:y1,x0:x1].float().to(self.device)
        valid=v['source_valid'][:,:,y0:y1,x0:x1].float().to(self.device)
        # Select by input-derived visibility only, no label access.
        top=valid.mean((1,2,3)).argsort(descending=True)[:self.args.sources]
        src=F.grid_sample(self.sources[top],grid[top],align_corners=False,padding_mode='zeros')
        src[:,3:4]=valid[top]
        src=src*valid[top]
        return ref,src[None]

    def sparse_map(self,item):
        vi,(x0,y0,x1,y1)=item
        idx,g,w=self.maps[vi];h,wi=self.views[vi]['mask'].shape[-2:]
        pixel=(g+1)*g.new_tensor([wi,h])/2
        uv=(pixel-g.new_tensor([x0,y0]))/g.new_tensor([x1-x0,y1-y0])
        inside=((uv>0)&(uv<1)).all(1)
        uv=uv[inside]
        window=torch.sin(math.pi*uv).square().prod(1)
        return idx[inside],(uv*2-1)[None,None],w[inside]*window

    def atlas_from_patch(self,item,residual):
        idx,grid,weight=self.sparse_map(item)
        values=F.grid_sample(residual.float(),grid,align_corners=False,padding_mode='border')[0,:,0]
        # Single-patch normalized weights cancel away from exact edges.
        # P0 leaves the union boundary untreated; report coverage explicitly.
        delta=torch.zeros_like(self.base.reshape(3,-1)).index_add(1,idx,values)
        support=torch.zeros(self.base.shape[-2]*self.base.shape[-1],device=self.device)
        support[idx]=1
        return self.base+delta.reshape_as(self.base),support.reshape(1,*self.base.shape[-2:])

    def infer_atlas(self,model):
        total=torch.zeros_like(self.base.reshape(3,-1));weights=torch.zeros_like(total[:1])
        model.eval()
        with torch.no_grad():
            for item in self.patches:
                ref,src=self.patch(item)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.args.amp):
                    residual=model(ref,src)
                idx,grid,w=self.sparse_map(item)
                vals=F.grid_sample(residual.float(),grid,align_corners=False,padding_mode='border')[0,:,0]
                total.index_add_(1,idx,vals*w[None]);weights.index_add_(1,idx,w[None])
        return (self.base+(total/weights.clamp_min(1e-8)).reshape_as(self.base)),(weights>1e-8).reshape(1,*self.base.shape[-2:])

    def point_loss(self,atlas,support=None):
        if self.point_ids is None or len(self.point_ids)==0:return atlas.sum()*0
        errors=(atlas.reshape(3,-1)[:,self.point_ids]-self.point_colors).abs()
        if support is None:return errors.mean()
        weights=support.reshape(-1)[self.point_ids]
        return (errors*weights[None]).sum()/(3*weights.sum()).clamp_min(1)

    def render(self,atlas,vi):
        r=self.render_data[vi]
        native=sample_atlas(atlas,r['uv'][None],r['native_mask'][None],background=(1,1,1),wrap_uv=True)
        return F.interpolate(native,size=(self.args.render_size,self.args.render_size),mode='area')[0]

    def render_support(self,support,vi):
        r=self.render_data[vi]
        native=sample_atlas(support,r['uv'][None],r['native_mask'][None],background=(0,),wrap_uv=True)
        return F.interpolate(native,size=(self.args.render_size,self.args.render_size),mode='area')[0].detach()


def perceptual_crop(loss_fn,pred,target,mask,max_size=256):
    x0,y0,x1,y1=valid_bbox(mask,pad=4)
    p=pred[:,y0:y1,x0:x1][None];t=target[:,y0:y1,x0:x1][None];m=mask[:,y0:y1,x0:x1][None]
    p=p*m+(1-m);t=t*m+(1-m)
    if min(p.shape[-2:])<32 or max(p.shape[-2:])>max_size:
        h,w=p.shape[-2:];scale=min(max_size/max(h,w),max(1,32/min(h,w)))
        size=(max(32,round(h*scale)),max(32,round(w*scale)))
        p=F.interpolate(p,size=size,mode='bilinear',align_corners=False);t=F.interpolate(t,size=size,mode='bilinear',align_corners=False)
    return loss_fn(p.clamp(0,1)*2-1,t.clamp(0,1)*2-1).mean()


def evaluate(data,atlas,coverage,out,loss_fn,args):
    out.mkdir(parents=True,exist_ok=True);rows=[];panels=[]
    baseline_point=float(data.point_loss(data.base));new_point=float(data.point_loss(atlas))
    with torch.no_grad():
        for vi in args.eval_views:
            r=data.render_data[vi];m=r['valid'];target=r['target']*r['mask']+1-r['mask']
            b=data.render(data.base,vi);p=data.render(atlas.clamp(0,1),vi)
            row={'view':vi,'role':'unseen_camera_same_training_object' if vi not in args.train_views else 'training_camera',
                 'baseline_mae':float(masked_l1(b,target,m)),'restored_mae':float(masked_l1(p,target,m)),
                 'baseline_lpips_crop':float(perceptual_crop(loss_fn,b,target,m)),
                 'restored_lpips_crop':float(perceptual_crop(loss_fn,p,target,m))}
            for name,img in [('baseline',b),('restored',p),('GT',target)]:
                mse=((img-target).square()*m).sum()/(m.sum()*3).clamp_min(1)
                if name!='GT':row[name+'_psnr']=float(-10*torch.log10(mse.clamp_min(1e-10)))
                rgb_image(img).save(out/f'view_{vi:03d}_{name}.png')
            rows.append(row)
            x0,y0,x1,y1=valid_bbox(r['mask'],pad=8)
            imgs=[rgb_image(z) for z in [target,b,p]]
            panels.append((vi,imgs,(x0,y0,x1,y1)))
    json_write(out/'metrics.json',{'diagnostic':'per_object_supervised_overfit_not_generalization','views':rows,'point_mae_baseline':baseline_point,'point_mae_restored':new_point,'atlas_valid_coverage':float((coverage*data.valid).sum()/data.valid.sum().clamp_min(1))})
    width=3*420;head=70;rowh=450
    canvas=Image.new('RGB',(width,head+len(panels)*rowh),(245,246,248));d=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    d.text((12,8),'P0: supervised overfit diagnostic (NOT unseen-object performance)',fill=(25,25,25),font=font)
    for j,label in enumerate(['GT reference','195 baseline (same sampling)','Restored UV texture']):d.text((j*420+12,40),label,fill=(25,25,25),font=font)
    for i,(vi,imgs,box) in enumerate(panels):
        y=head+i*rowh
        role='unseen camera / trained object' if vi not in args.train_views else 'training camera'
        for j,img in enumerate(imgs):
            cell=img.crop(box);cell.thumbnail((410,410),Image.Resampling.LANCZOS)
            canvas.paste(cell,(j*420+(420-cell.width)//2,y+28+(410-cell.height)//2))
            d.text((j*420+10,y+5),f'View {vi}: {role}',fill=(45,45,45),font=small)
    canvas.save(out/'comparison.png')
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,default=ROOT/'datasets/surface_detail_v1')
    ap.add_argument('--object',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--steps',type=int,default=600)
    ap.add_argument('--crop',type=int,default=256)
    ap.add_argument('--render-size',type=int,default=512)
    ap.add_argument('--train-views',nargs='+',type=int,default=[0,4,9,14])
    ap.add_argument('--eval-views',nargs='+',type=int,default=[0,4,9,14,2])
    ap.add_argument('--sources',type=int,default=4)
    ap.add_argument('--patches-per-view',type=int,default=12)
    ap.add_argument('--widths',nargs=4,type=int,default=[24,48,96,144])
    ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--residual-max',type=float,default=.25)
    ap.add_argument('--chart-weight',type=float,default=.25)
    ap.add_argument('--render-weight',type=float,default=1.)
    ap.add_argument('--point-weight',type=float,default=.2)
    ap.add_argument('--point-distance',type=float,default=.02)
    ap.add_argument('--depth-tolerance',type=float,default=.0005)
    ap.add_argument('--seed',type=int,default=20260906)
    ap.add_argument('--log-every',type=int,default=25)
    ap.add_argument('--evaluate-every',type=int,default=300)
    ap.add_argument('--checkpoint',type=Path)
    ap.add_argument('--inference-only',action='store_true')
    ap.add_argument('--no-amp',dest='amp',action='store_false')
    ap.set_defaults(amp=True)
    args=ap.parse_args()
    if args.inference_only and not args.checkpoint:ap.error('--inference-only requires --checkpoint')
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    device=torch.device('cuda')
    started=time.time();data=ObjectData(args.dataset/args.object,args,device,with_labels=not args.inference_only)
    model=SurfaceDetailRestorer(decoder_channels=tuple(args.widths),residual_max=args.residual_max).to(device)
    if args.checkpoint:
        ckpt=read_tensor_file(args.checkpoint)
        model=SurfaceDetailRestorer(**ckpt['model_config']).to(device);model.load_state_dict(ckpt['model'])
    import lpips
    loss_fn=lpips.LPIPS(net='vgg').to(device).eval()
    for p in loss_fn.parameters():p.requires_grad_(False)
    resolved=vars(args).copy();resolved={k:str(v) if isinstance(v,Path) else v for k,v in resolved.items()}
    resolved.update(mode='P0_per_object_overfit',model_config=model.configuration(),parameters=sum(p.numel() for p in model.parameters()),patch_count=len(data.patches),deviations=['encode_after_alignment','P0 per-object weights','one patch per update; no overlap loss in P0','same-frame corrected GT, official metric protocol separate','4 fixed self_defined training views, one unseen camera; not object generalization'])
    json_write(args.out/'resolved_run.json',resolved)
    print(json.dumps({'event':'ready','object':args.object,'patches':len(data.patches),'parameters':resolved['parameters'],'load_seconds':time.time()-started}),flush=True)
    # Zero residual must leave the base atlas unchanged, and renderer baseline
    # must agree with exported reference on the same image convention.
    identity=[]
    for vi in args.train_views:
        ref=data.views[vi]['reference'][:3].float()
        uv=data.views[vi]['uv'].float();mask=data.views[vi]['mask'].float()
        pred=sample_atlas(data.base,uv.to(device)[None],mask.to(device)[None],background=(0,0,0),wrap_uv=True)[0]
        err=float(masked_l1(pred,ref.to(device),mask.to(device)))
        identity.append({'view':vi,'mae':err})
    json_write(args.out/'identity_qa.json',identity)
    if max(x['mae'] for x in identity)>2/255:
        raise RuntimeError(f'Baseline/render convention mismatch: {identity}')
    if not args.inference_only:
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.99),weight_decay=1e-4)
        log=(args.out/'train_log.jsonl').open('w');times=[]
        for step in range(1,args.steps+1):
            torch.cuda.synchronize();ts=time.time();model.train();item=random.choice(data.patches)
            ref,src=data.patch(item);vi,box=item;x0,y0,x1,y1=box
            label=data.labels[vi];gt=label['target'][:,y0:y1,x0:x1].float().to(device)[None];mask=label['valid'][:,y0:y1,x0:x1].float().to(device)[None]
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.amp):delta=model(ref,src)
            delta=delta.float();atlas,support=data.atlas_from_patch(item,delta)
            chart=ref[:,:3]+delta
            chart_loss=masked_l1(chart,gt,mask)
            rvi=random.choice([v for v in args.train_views if v!=vi])
            r=data.render_data[rvi];render=data.render(atlas,rvi)
            covered=data.render_support(support,rvi)
            rm=r['valid']*(covered>.1)
            if rm.sum()<32:
                rvi=vi;r=data.render_data[rvi];render=data.render(atlas,rvi)
                covered=data.render_support(support,rvi);rm=r['valid']*(covered>.1)
            render_loss=masked_l1(render,r['target'],rm)
            grad_loss=masked_l1(gradient(render[None]),gradient(r['target'][None]),rm[None])
            ploss=perceptual_crop(loss_fn,render,r['target'],rm) if rm.sum()>32 else delta.sum()*0
            point_loss=data.point_loss(atlas,support)
            flat=(gradient(ref[:,:3]).abs().mean(1,keepdim=True)<.015).float()*ref[:,14:15]
            reg=(delta.abs()*flat).sum()/(flat.sum()*3).clamp_min(1)
            loss=args.chart_weight*chart_loss+args.render_weight*(render_loss+.1*grad_loss+.1*ploss)+args.point_weight*point_loss+.01*reg
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            torch.cuda.synchronize();times.append(time.time()-ts)
            row={'step':step,'loss':float(loss.detach()),'chart_l1':float(chart_loss.detach()),'render_l1':float(render_loss.detach()),'lpips':float(ploss.detach()),'point_mae':float(point_loss.detach()),'seconds':times[-1],'residual_abs_mean':float(delta.detach().abs().mean()),'residual_saturated_fraction':float((delta.detach().abs()>.95*args.residual_max).float().mean())}
            log.write(json.dumps(row)+'\n')
            if step%args.log_every==0 or step==1:
                print(json.dumps(row),flush=True);log.flush()
            if step==args.steps or step%args.evaluate_every==0:
                torch.save({'model':model.state_dict(),'model_config':model.configuration(),'step':step,'training_objects':[args.object],'seed':args.seed,'diagnostic_only':True},args.out/'checkpoint_latest.pt')
        log.close()
    atlas,coverage=data.infer_atlas(model)
    rgb_image(atlas).save(args.out/'restored_atlas.png');rgb_image(data.base).save(args.out/'baseline_atlas.png')
    rgb_image(coverage.float().repeat(3,1,1)).save(args.out/'coverage.png')
    rows=evaluate(data,atlas,coverage,args.out/'evaluation',loss_fn,args) if not args.inference_only else []
    srcdir=ROOT/'output/10_大狠劲视觉补图/195_PAGather/conflict_anchor/recon'/(args.object+'_195_pa_gather_conflict_anchor')/'models'
    meshdir=args.out/'models';meshdir.mkdir(exist_ok=True)
    for ext in ['obj','mtl']:
        shutil.copy2(srcdir/f'model_normalized.{ext}',meshdir/f'model_normalized.{ext}')
    rgb_image(atlas).save(meshdir/'model_normalized.png')
    viewer_export=export_standard_viewer_mesh(meshdir,args.out/'viewer_models')
    result={'mode':'P0 per-object supervised overfit; not held-out object performance','object':args.object,'elapsed_seconds':time.time()-started,'peak_gpu_memory_gib':torch.cuda.max_memory_allocated()/2**30,'metrics':rows,'mesh':str(meshdir/'model_normalized.obj'),'viewer_mesh':viewer_export['viewer_mesh'],'viewer_export_manifest':viewer_export['manifest_path'],'comparison':str(args.out/'evaluation/comparison.png')}
    json_write(args.out/'result.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
