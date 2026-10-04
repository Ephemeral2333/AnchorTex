#!/usr/bin/env python3
"""Run the already-frozen nine-object study to reviewable OBJ delivery.

External orchestration adds input/target integrity checks on each resume,
without editing the frozen optimization implementation or previous results.
"""
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PY=Path('/home/liyh/anaconda3/envs/pointdreamer/bin/python')

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,data):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def check_inputs(root):
 for shared in (root/'shared').iterdir():
  summary=shared/'observations_summary.json'
  if not summary.exists():continue
  report=read(summary)['report']
  for name,digest in report['source_sha256'].items():
   if sha(name)!=digest:raise RuntimeError('Observation source changed: '+name)
  if sha(ROOT/'scripts/pretrained_surface_observations.py')!=report['module_sha256']:raise RuntimeError('Observation builder changed')
  for meta in (shared/'targets').glob('view_*.json'):
   r=read(meta);target=meta.with_suffix('.png');input=shared/'geometry'/(meta.stem+'_input.png')
   if sha(target)!=r['sha256'] or sha(input)!=r['input_sha256']:raise RuntimeError('Prior payload/input mismatch: '+str(meta))
   if r['prior_provenance_sha256']!=sha(root/'prior_provenance.json'):raise RuntimeError('Prior provenance changed')

def check_weights(root):
 base=ROOT/'pretrained_models/pisa_sr/sd21_base'
 expected={'unet/diffusion_pytorch_model.safetensors':'6dfae3e5f7d459b50f4b0850ead945972c75bb0e1897628933e169eb43974214','text_encoder/model.safetensors':'cce6febb0b6d876ee5eb24af35e27e764eb4f9b1d0b7c026c8c3333d4cfc916c','vae/diffusion_pytorch_model.safetensors':'a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815'}
 for name,digest in expected.items():
  if sha(base/name)!=digest:raise RuntimeError('Base model SHA mismatch '+name)
 write(root/'pretrained_download_qa.json',{'passed':True,'base':'Manojb SD2.1 archive','revision':'0094d483a120f3f33dafbd187ea4aa60d10de75c','expected_LFS_sha256':expected,'pisa_official_checkpoint_sha256':sha(ROOT/'pretrained_models/pisa_sr/pisa_sr.pkl')})

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT/'output/14_pretrained_surface_refine_v1');ap.add_argument('--resume',action='store_true');a=ap.parse_args();root=a.root.resolve();os.chdir(ROOT)
 config=read(root/'protocol.json');names=config['objects'];engineering=ROOT/'output/14_pretrained_surface_refine_v1_engineering'
 statefile=root/'execution.json'
 if statefile.exists() and not a.resume:raise RuntimeError('Use explicit --resume; preserve prior execution state')
 old=read(statefile) if statefile.exists() else {};stages=old.get('stages',[]);completed={s['name'] for s in stages if s.get('status')=='complete'}
 if old:write(root/'execution_history'/('before_resume_'+str(time.time_ns())+'.json'),old)
 state={'complete':False,'started':old.get('started',now()),'pid':os.getpid(),'stages':stages,'quality_improvement_claimed':False,'manual_visual_review_pending':True,'objects':names,'planned_new_models':27,'error':None}
 write(statefile,state);check_weights(root);check_inputs(root)
 def run(name,command,marker):
  if name in completed and Path(marker).exists():
   m=read(marker)
   if m.get('complete',m.get('passed',False)):return
  check_inputs(root);r={'name':name,'command':list(map(str,command)),'status':'running','started':now()};stages.append(r);state['current_stage']=name;write(statefile,state)
  log=root/'logs'/f'{name}_{len(stages):02d}.log';log.parent.mkdir(exist_ok=True);r['log']=str(log);write(statefile,state);t=time.perf_counter()
  with log.open('x') as f:
   code=subprocess.run(list(map(str,command)),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4'}).returncode
  r.update(returncode=code,seconds=time.perf_counter()-t,finished=now());m=read(marker) if Path(marker).exists() else {}
  if code or not m.get('complete',m.get('passed',False)):
   r['status']='failed';state['error']=f'{name} failed; inspect {log}';write(statefile,state);raise RuntimeError(state['error'])
  r['status']='complete';write(statefile,state);print(json.dumps({'stage':name,'status':'complete','seconds':r['seconds']}),flush=True)
 try:
  base=[PY,ROOT/'scripts/run_pretrained_surface_refine.py']
  run('engineering_prior',base+['--root',engineering,'--objects','Sushi_Mat','--phase','prior','--steps','10','--engineering'],engineering/'prior_execution.json')
  run('engineering_optimizer',base+['--root',engineering,'--objects','Sushi_Mat','--phase','optimize','--steps','10','--engineering'],engineering/'optimize_execution.json')
  run('prior',base+['--root',root,'--objects',*names,'--phase','prior'],root/'prior_execution.json')
  run('optimize',base+['--root',root,'--objects',*names,'--phase','optimize'],root/'optimize_execution.json')
  post=[PY,ROOT/'scripts/postprocess_pretrained_surface_refine.py','--root',root,'--step','300','--methods','R01','R10','R11']
  for phase in ['evaluate','cpu']:
   out=root/'visual_processing'/f'{phase}_attempt_{sum(s["name"]==phase for s in stages)+1:02d}'
   run(phase,post+['--phase',phase,'--device','cuda','--out',out],out/'completed.json')
  check_inputs(root);state.update(complete=True,current_stage='complete',finished=now(),error=None);write(statefile,state)
 except Exception as e:
  state['error']=repr(e);write(statefile,state);raise
if __name__=='__main__':main()
