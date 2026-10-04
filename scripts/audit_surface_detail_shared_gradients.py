#!/usr/bin/env python3
"""Read-only local gradient probe; does not train or choose model checkpoints."""
import argparse,hashlib,json,sys,time,gc
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import torch
from models.surface_detail.restorer import SurfaceDetailRestorer
from train_surface_detail_study import ObjectPool,train_step

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--run-root',type=Path,required=True);p.add_argument('--step',type=int,default=8000)
 p.add_argument('--pairs-per-object',type=int,default=16);p.add_argument('--out',type=Path,required=True)
 a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 torch.set_num_threads(4);start=time.perf_counter();ckpath=a.run_root/'training'/f'checkpoint_step_{a.step:06d}.pt';fingerprint=sha(ckpath)
 ck=torch.load(ckpath,map_location='cpu',weights_only=False)
 config=dict(ck['config']);config['dataset']=Path(config['dataset']);config['out']=a.out.parent
 args=SimpleNamespace(**config);names=ck['training_objects'];log=[json.loads(x) for x in (a.run_root/'training/train_log.jsonl').read_text().splitlines()]
 model=SurfaceDetailRestorer(**ck['model_config']).cuda().eval();model.load_state_dict(ck['model']);params=[p for p in model.parameters() if p.requires_grad];versions=[p._version for p in params]
 import lpips
 metric=lpips.LPIPS(net='vgg').cuda().eval()
 for q in metric.parameters():q.requires_grad_(False)
 pool=ObjectPool(names,args);raw_means={};clipped_means={};records=[]
 for name in names:
  data=pool.get(name);candidates=[x for x in log if x['object']==name]
  positions=np.linspace(0,len(candidates)-1,a.pairs_per_object).round().astype(int).tolist()
  if len(set(positions))!=a.pairs_per_object:raise ValueError('Too many requested pairs for source log')
  selected=[candidates[i] for i in positions];raw_sum=None;clipped_sum=None;rows=[]
  for row in selected:
   loss,stats=train_step(data,model,metric,row['patch_ids'],row['render_view'],args)
   grads=torch.autograd.grad(loss,params,allow_unused=False)
   vector=torch.cat([g.detach().float().reshape(-1) for g in grads]);norm=vector.norm();factor=(1/(norm+1e-6)).clamp(max=1.)
   if not torch.isfinite(vector).all():raise RuntimeError('Nonfinite probe gradient')
   raw_sum=vector.clone() if raw_sum is None else raw_sum+vector
   clipped_sum=(vector*factor).clone() if clipped_sum is None else clipped_sum+vector*factor
   rows.append({'source_training_step':row['step'],'patch_ids':row['patch_ids'],'render_view':row['render_view'],'raw_gradient_norm':float(norm),'clipped_gradient_norm':float(norm*factor),**stats})
   del loss,grads,vector
  raw_means[name]=raw_sum/len(rows);clipped_means[name]=clipped_sum/len(rows)
  records.append({'object':name,'pairs':len(rows),'sampling':'equally spaced object-local entries across the frozen 8000-update training log; fixed independently of gradient values','mean_probe_loss':float(np.mean([x['loss'] for x in rows])),'mean_raw_gradient_norm':float(np.mean([x['raw_gradient_norm'] for x in rows])),'median_raw_gradient_norm':float(np.median([x['raw_gradient_norm'] for x in rows])),'fraction_above_training_clip_1':float(np.mean([x['raw_gradient_norm']>1 for x in rows])),'norm_of_mean_raw_gradient':float(raw_means[name].norm()),'norm_of_mean_clipped_gradient':float(clipped_means[name].norm()),'rows':rows})
  print(json.dumps({k:v for k,v in records[-1].items() if k!='rows'}),flush=True)
 assert [p._version for p in params]==versions
 assert sha(ckpath)==fingerprint
 matrices={}
 for label,means in [('raw_mean',raw_means),('per_pair_clipped_mean',clipped_means)]:
  matrices[label]=[[float(torch.dot(means[x],means[y])/(means[x].norm()*means[y].norm()).clamp_min(1e-20)) for y in names] for x in names]
 result={'passed':True,'checkpoint':str(ckpath),'checkpoint_sha256':fingerprint,'checkpoint_step':ck['step'],'probe_pairs_per_object':a.pairs_per_object,'object_order':names,'gradient_cosine_matrices':matrices,'records':records,'optimizer_created':False,'optimizer_updates':0,'weights_unchanged':True,'uses_training_labels_only':True,'uses_heldout_camera_labels':False,'scope':'local gradient direction/scale sample at one fixed checkpoint; no AdamW virtual-update test; does not establish a cause over training or predict a balancing-method benefit','clip_rule':'min(1,1/(total_norm+1e-6)) matches training max_norm=1','code_sha256':sha(__file__),'source_training_log_sha256':sha(a.run_root/'training/train_log.jsonl'),'elapsed_seconds':time.perf_counter()-start}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'completed':str(a.out),'gradient_cosine_matrices':matrices,'elapsed_seconds':result['elapsed_seconds']}),flush=True)
 pool.offload();del pool;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
