#!/usr/bin/env python3
"""Execute the fixed L/F/E surface-evidence method iteration, new outputs only."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'output/12_surface_detail_v1/broad_architecture_v1'
DEFAULT=ROOT/'output/13_surface_evidence_detail_v1'
DATA=ROOT/'datasets/surface_detail_v1_broad_v1'
VISUAL=ROOT/'docs/experiments/surface_detail_broad_visual_protocol_v1.json'
PLAN=ROOT/'docs/experiments/surface_evidence_detail_plan_v1.md'
VARIANTS={'L':'off','F':'fixed','E':'evidence'}
NEW_SOURCES=['scripts/run_surface_evidence_detail.py', 'scripts/train_surface_evidence_detail.py',
 'scripts/evaluate_surface_evidence_detail.py', 'scripts/infer_surface_evidence_detail.py',
 'scripts/postprocess_surface_evidence_detail.py', 'models/surface_detail/evidence_restorer.py',
 'scripts/check_surface_evidence_restorer.py', 'docs/experiments/surface_evidence_detail_plan_v1.md']


def read(p):return json.loads(Path(p).read_text())


def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()


def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
 tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)


def verify(out):
 frozen=read(out/'provenance/source_hashes.json')
 changed=[n for n,h in frozen.items() if sha(ROOT/n)!=h]
 if changed:raise RuntimeError('Experiment code changed: '+str(changed))
 p=read(out/'protocol.json')
 for name,h in p['dataset_controls'].items():
  if sha(DATA/name)!=h:raise RuntimeError('Dataset changed: '+name)
 for name,h in p['initialization_sha256'].items():
  if sha(out/'initial_states'/f'{name}.pt')!=h:raise RuntimeError('Initialization changed: '+name)


def prepare(out):
 if out.exists() and {p.name for p in out.iterdir()}!={'qa'}:raise FileExistsError(out)
 previous=read(OLD/'protocol.json')
 if not read(OLD/'completion_pipeline/status.json')['all_required_stages_completed']:
  raise RuntimeError('Previous baseline run is incomplete')
 old_sources=read(OLD/'provenance/source_hashes.json')
 for n,h in old_sources.items():
  if sha(ROOT/n)!=h:raise RuntimeError('Old frozen source differs: '+n)
 sources=sorted(set(old_sources)|set(NEW_SOURCES)|{
  'scripts/summarize_surface_detail_broad.py','scripts/evaluate_surface_detail_native_rois.py',
  'scripts/validate_surface_detail_broad_blender.py','scripts/validate_surface_detail_viewer_exports_blender.py',
  'scripts/package_surface_detail_broad_models.py','scripts/postprocess_surface_detail_broad_stage.py'})
 for rel in sources:
  if not (ROOT/rel).is_file():raise FileNotFoundError(rel)
 out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir();(out/'qa').mkdir(exist_ok=True);(out/'initial_states').mkdir()
 for rel in sources:
  dest=out/'provenance'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
 write(out/'provenance/source_hashes.json',{n:sha(ROOT/n) for n in sources})
 for name in ['M0','MQ','MB']:(out/name).symlink_to(OLD/name,target_is_directory=True)
 (out/'controls').symlink_to(OLD/'controls',target_is_directory=True)
 import torch
 sys.path.insert(0,str(ROOT))
 from models.surface_detail.evidence_restorer import SurfaceEvidenceRestorer
 torch.set_num_threads(2)
 original=torch.load(OLD/'initial_states/20260906/MB.pt',map_location='cpu',weights_only=False)
 hashes={};details={}
 for name,mode in VARIANTS.items():
  torch.manual_seed(20260906)
  model=SurfaceEvidenceRestorer(**original['model_config'],spectrum_mode=mode)
  model.load_state_dict(original['model'],strict=True)
  assert set(model.state_dict())==set(original['model'])
  assert all(torch.equal(v,original['model'][k]) for k,v in model.state_dict().items())
  target=out/'initial_states'/f'{name}.pt'
  torch.save({'model':model.state_dict(),'model_config':model.configuration(),'seed':20260906,
   'variant':name,'trained':False,'original_initial_state_sha256':sha(OLD/'initial_states/20260906/MB.pt')},target)
  hashes[name]=sha(target);details[name]={'parameters':sum(p.numel() for p in model.parameters()),
   'model_config':model.configuration(),'all_tensors_exact_old_MB':True}
 protocol={'experiment':'surface_evidence_detail_v1','train':previous['train'],'validation':previous['validation'],
  'dataset':str(DATA),'seed':20260906,'steps':33000,'snapshots':[16500,33000],'variants':VARIANTS,
  'hf_weight':1.0,'hf_sigmas':[1.0,2.0],'initialization_sha256':hashes,
  'initialization':details,'baseline_root':str(OLD),'baseline_reuse':'same seed/init/data/sampling and step; old M0/MQ/MB readonly links',
  'dataset_controls':{n:sha(DATA/n) for n in ['frozen_manifest.json','cache_qa.json','eligible_training_objects.json']},
  'visual_protocol_sha256':sha(VISUAL),'no_external_test_claim':True,'automatic_extensions':False,
  'created_unix':time.time()}
 assert len(protocol['train'])==33 and len(protocol['validation'])==9
 write(out/'protocol.json',protocol);write(out/'qa/initialization.json',details)
 write(out/'execution.json',{'complete':False,'runs':[],'started_unix':time.time()})
 (out/'README.md').write_text('# 表面证据与频段恢复\n\n状态：已准备，尚未产生正式新组结果。\n\n'
  '[训练前计划](../../docs/experiments/surface_evidence_detail_plan_v1.md) · [执行状态](execution.json) · [配置](protocol.json)\n\n'
  'L=原生高频监督；F=L+保色频段约束；E=F+表面证据调制。33train/9val，各33k。旧M0/MQ/MB只读复用。\n')
 print(json.dumps({'prepared':str(out),'initialization':details}),flush=True)


def run_command(out,label,cmd):
 verify(out);state=read(out/'execution.json')
 if any(r['label']==label for r in state['runs']):raise RuntimeError('Repeated attempted stage requires explicit review: '+label)
 row={'label':label,'command':list(map(str,cmd)),'status':'running','started_unix':time.time(),
      'log':str(out/'logs'/f'{label}.log')}
 state['runs'].append(row);write(out/'execution.json',state)
 print(json.dumps({'started':label,'log':row['log']}),flush=True)
 with Path(row['log']).open('x') as log:
  result=subprocess.run(row['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
 row.update(status='completed' if result.returncode==0 else 'failed',returncode=result.returncode,elapsed_seconds=time.time()-row['started_unix'])
 write(out/'execution.json',state);print(json.dumps({k:v for k,v in row.items() if k!='command'}),flush=True)
 if result.returncode:raise RuntimeError('Failed '+label+'; see '+row['log'])
 verify(out)


def py(out,label,script,*args):run_command(out,label,[sys.executable,ROOT/'scripts'/script,*args])


def train_cmd(out,p,name,dest,steps,snapshots):
 return [sys.executable,ROOT/'scripts/train_surface_evidence_detail.py','--dataset',DATA,'--out',dest,
  '--train-objects',*p['train'],'--eval-objects',*p['validation'],'--steps',str(steps),'--snapshot-steps',*map(str,snapshots),
  '--skip-final-evaluation','--fusion','joint','--condition','multiview','--source-fusion','moments','--backbone','nafnet',
  '--spectrum-mode',VARIANTS[name],'--hf-weight','1.0',
  '--initial-state',out/'initial_states'/f'{name}.pt','--accepted-eval-views-only','--point-weight','.2','--overlap-weight','0',
  '--seed','20260906','--lr','.0002','--block-updates','4','--log-every','500','--checkpoint-every','1000','--preload-train-cache']


def pure(out,p,name,step,base,tag):
 checkpoint=base/'training'/f'checkpoint_step_{step:06d}.pt'
 dest=out/'pure_input_audit'/tag
 py(out,'pure_'+tag,'infer_surface_evidence_detail.py','--checkpoint',checkpoint,'--dataset',DATA,
  '--objects',*p['validation'],'--audit-no-labels','--out',dest)
 if not read(dest/'no_label_audit.json')['passed']:raise RuntimeError('Pure-input audit did not pass')
 pairs=[]
 for obj in p['validation']:
  for rel in ['restored_atlas.png','coverage.png']+[f'{folder}/model_normalized.{ext}' for folder in ['models','viewer_models'] for ext in ['obj','mtl','png']]:
   a=dest/obj/rel;b=base/f'step_{step:06d}'/obj/rel
   if sha(a)!=sha(b):raise RuntimeError('Pure/evaluation mismatch: '+str(a))
   pairs.append({'object':obj,'file':rel,'sha256':sha(a)})
 write(out/'qa'/f'pure_payload_{tag}.json',{'passed':True,'files':len(pairs),'records':pairs,'checkpoint_sha256':sha(checkpoint)})


def validate_metrics(out,p,name,step,base,*,smoke=False):
 folder=base/f'step_{step:06d}';s=read(folder/'summary.json');g=s['groups']['unseen_object_validation']
 if set(g['objects'])!=set(p['validation']):raise RuntimeError('Incomplete validation')
 rows=[]
 for obj in p['validation']:
  metrics=read(folder/obj/'evaluation/metrics.json');old=read(OLD/'MB/step_033000'/obj/'evaluation/metrics.json')
  allowed={v['view'] for v in old['views'] if v['metric_eligible']}
  scores=[v for v in metrics['views'] if v['metric_eligible']]
  if {v['view'] for v in scores}!=allowed:raise RuntimeError('Camera eligibility changed')
  for v in metrics['views']:
   original=next(x for x in old['views'] if x['view']==v['view'])
   if any(abs(v['baseline_'+k]-original['baseline_'+k])>1e-7 for k in ['mae','lpips_crop','psnr']):
    raise RuntimeError('Baseline metric changed: '+obj)
  rows.append({k:sum(v['restored_'+k] for v in scores)/len(scores) for k in ['mae','lpips_crop','psnr']})
 for k in rows[0]:
  if abs(sum(x[k] for x in rows)/len(rows)-g['restored_'+k])>1e-10:raise RuntimeError('Macro metric differs')
 ck=base/'training'/f'checkpoint_step_{step:06d}.pt'
 if sha(ck)!=s['checkpoint_sha256']:raise RuntimeError('Evaluation checkpoint changed')
 log=base/'training/train_log.jsonl';oldlog=OLD/'MB/training/train_log.jsonl';counts=Counter();used=0
 with log.open() as a,oldlog.open() as b:
  for line,oldline in zip(a,b):
   now,then=json.loads(line),json.loads(oldline)
   if now['step']>step:break
   for key in ['step','object','patch_ids','requested_render_view','render_view']:
    if now[key]!=then[key]:raise RuntimeError('Sampling changed '+str(now['step'])+' '+key)
   counts[now['object']]+=1;used+=1
 if used!=step:raise RuntimeError('Training log prefix incomplete')
 if not smoke and (set(counts)!=set(p['train']) or set(counts.values())!={step//33}):raise RuntimeError('Unequal object exposure')
 write(out/'qa'/(f'validation_{name}_{step:06d}'+('.json' if not smoke else '_smoke.json')),
  {'passed':True,'objects':9,'eligible_cameras':52,'matching_old_MB_sampling_steps':used,'object_exposure':dict(counts),
   'frozen_checkpoint_sha256':sha(ck),'main_validation':g})


def evaluate(out,p,name,step,base,label,train_diagnostics):
 objects=p['validation']+(p['train'] if train_diagnostics else [])
 py(out,label+'_evaluate','evaluate_surface_evidence_detail.py','--checkpoint',base/'training'/f'checkpoint_step_{step:06d}.pt',
  '--expected-step',str(step),'--dataset',DATA,'--objects',*objects,'--out',base/f'step_{step:06d}')
 py(out,label+'_native_render','render_surface_detail_results.py','--dataset-root',DATA,'--run-root',base/f'step_{step:06d}',
  '--objects',*p['validation'],'--visual-protocol',VISUAL)


def smoke(out,p):
 base=out/'qa/smoke/E';run_command(out,'smoke_train_E',train_cmd(out,p,'E',base/'training',120,[120]))
 evaluate(out,p,'E',120,base,'smoke_E',False);pure(out,p,'E',120,base,'smoke_E_000120')
 validate_metrics(out,p,'E',120,base,smoke=True)
 run_command(out,'smoke_standard_OBJ',['/usr/local/bin/blender','-b','--python',ROOT/'scripts/validate_surface_detail_broad_blender.py','--',
  '--root',out/'qa/smoke','--variants','E','--steps','120','--objects','Squirrel','Spritz_Easter_Basket_Plastic_Teal',
  '--threads','2','--out',out/'qa/smoke/viewer_qa'])
 write(out/'qa/smoke/qa.json',{'passed':True,'training_steps':120,'inference_objects':9,'pure_payload_files':72,
  'standard_import_objects':2,'quality_result':False})


def run(out,p):
 if not read(out/'qa/smoke/qa.json')['passed']:raise RuntimeError('New mechanism smoke is not ready')
 completed=[]
 for name in VARIANTS:
  base=out/name;run_command(out,'train_'+name,train_cmd(out,p,name,base/'training',33000,[16500,33000]))
  for step in [16500,33000]:
   label=f'{name}_{step:06d}';evaluate(out,p,name,step,base,label,step==33000)
   validate_metrics(out,p,name,step,base)
   if step==33000:pure(out,p,name,step,base,label)
   py(out,label+'_visual','postprocess_surface_evidence_detail.py','--root',out,'--step',str(step),
    '--methods',*completed,name,'--out',out/'visual_processing'/label)
  completed.append(name)
 verify(out);state=read(out/'execution.json');state.update(complete=True,completed_unix=time.time(),
  quality_improvement_claimed=False,assistant_visual_review_pending=True)
 write(out/'execution.json',state)
 (out/'README.md').write_text('# 表面证据与频段恢复：本轮已完成\n\n'
  'L/F/E各33k训练、全9val两快照及33train单列评价、纯输入复算、标准模型导出和全部对照图已完成。\n\n'
  '[33k全组对比](summary/step_033000/README.md) · [固定细节](summary/step_033000/details.png) · '
  '[CloudCompare模型](cloudcompare_models/README.md) · [执行记录](execution.json)\n\n'
  '自动完成不代表方法有效；需结合全物体视觉、数值和失败项判断。当前只有一个seed的开发比较。\n')
 print(json.dumps({'complete':True,'root':str(out)}),flush=True)


def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=DEFAULT)
 parser.add_argument('--phase',choices=['prepare','smoke','run'],required=True);a=parser.parse_args();a.out=a.out.absolute()
 if a.phase=='prepare':prepare(a.out);return
 verify(a.out);p=read(a.out/'protocol.json')
 try:
  (smoke if a.phase=='smoke' else run)(a.out,p)
 except BaseException as e:
  write(a.out/f'{a.phase}_failure.json',{'error':str(e),'traceback':traceback.format_exc(),'time':time.time()})
  raise


if __name__=='__main__':main()
