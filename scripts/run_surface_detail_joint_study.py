#!/usr/bin/env python3
"""Run preregistered S/J/O overfit diagnostics; outputs are never overwritten."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OBJECTS=['Crosley_Alarm_Clock_Vintage_Metal','Tag_Dishtowel_Basket_Weave_Red_18_x_26','Threshold_Porcelain_Teapot_White','Sushi_Mat']
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('output/12_surface_detail_v1/p0_joint_v1'));p.add_argument('--parallel',type=int,default=3);p.add_argument('--objects',nargs='+',default=OBJECTS);a=p.parse_args()
if a.parallel<1:p.error('--parallel must be positive')
if a.out.exists():raise SystemExit(f'Choose a fresh output root; preserve existing results/provenance: {a.out}')
a.out.mkdir(parents=True);logs=a.out/'logs';logs.mkdir()
source_files=['scripts/train_surface_detail_study.py','scripts/train_surface_detail.py','scripts/run_surface_detail_joint_study.py','pointdreamer/surface_detail_joint.py','pointdreamer/surface_detail_patch_selection.py','models/surface_detail/restorer.py','docs/experiments/surface_detail_next_execution_v1.md','docs/experiments/surface_detail_split_v1.json']
provenance=a.out/'provenance';provenance.mkdir();hashes={}
for name in source_files:
    src=ROOT/name;dest=provenance/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);hashes[name]=hashlib.sha256(src.read_bytes()).hexdigest()
(provenance/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
variants=[('S',['--fusion','independent']),('J',['--fusion','joint']),('O',['--fusion','joint','--overlap-weight','0.05'])]
jobs=[(v,n,flags) for n in a.objects for v,flags in variants]
active=[];completed=[]
while jobs or active:
    while jobs and len(active)<a.parallel:
        variant,name,flags=jobs.pop(0);out=a.out/variant/name
        if out.exists():raise SystemExit(f'Refusing to overwrite existing run {out}')
        cmd=[sys.executable,str(ROOT/'scripts/train_surface_detail_study.py'),'--dataset',str(ROOT/'datasets/surface_detail_v1_p0'),'--train-objects',name,'--out',str(out),'--steps','2000','--log-every','500',*flags]
        f=(logs/f'{variant}_{name}.log').open('w');proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        active.append((proc,f,variant,name,time.time(),cmd));print(json.dumps({'started':variant,'object':name,'pid':proc.pid}),flush=True)
    time.sleep(.5)
    for job in active[:]:
        proc,f,variant,name,ts,cmd=job
        if proc.poll() is None:continue
        f.close();active.remove(job);row={'variant':variant,'object':name,'returncode':proc.returncode,'elapsed_seconds':time.time()-ts,'command':cmd};completed.append(row)
        print(json.dumps(row),flush=True)
        (a.out/'execution.json').write_text(json.dumps({'concurrent_gpu_process_limit':a.parallel,'timing_caveat':'GPU shared by independent processes; use a separate isolated profile for latency comparisons','runs':completed},indent=2)+'\n')
        if proc.returncode:
            for q,*_ in active:q.terminate()
            raise SystemExit(f'Failed {variant}/{name}; see log')
