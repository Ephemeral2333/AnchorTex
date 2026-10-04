#!/usr/bin/env python3
"""Run four fixed-budget shared pilots on QA-eligible train objects only."""
import argparse,hashlib,json,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'output/12_surface_detail_v1/shared_pilot_v1');p.add_argument('--variants',nargs='+',default=['atlas_only','single','multi','point']);a=p.parse_args()
manifest=ROOT/'datasets/surface_detail_v1_p1/eligible_training_objects.json';split=json.loads(manifest.read_text())
if a.out.exists():raise SystemExit(f'Choose a fresh output root; preserve existing provenance: {a.out}')
a.out.mkdir(parents=True);(a.out/'logs').mkdir()
source_files=['scripts/train_surface_detail_study.py','scripts/train_surface_detail.py','pointdreamer/surface_detail_joint.py','pointdreamer/surface_detail_patch_selection.py','models/surface_detail/restorer.py','scripts/run_surface_detail_shared_pilot.py','docs/experiments/surface_detail_next_execution_v1.md','docs/experiments/surface_detail_split_v1.json']
provenance=a.out/'provenance';provenance.mkdir(exist_ok=True);hashes={}
for name in source_files:
    src=ROOT/name;dest=provenance/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);hashes[name]=hashlib.sha256(src.read_bytes()).hexdigest()
shutil.copy2(manifest,provenance/manifest.name)
(provenance/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
configs={'atlas_only':['--condition','atlas_only','--point-weight','0'],'single':['--condition','single','--point-weight','0'],'multi':['--condition','multiview','--point-weight','0'],'point':['--condition','multiview','--point-weight','0.2']}
completed=[]
for name in a.variants:
    if name not in configs:raise SystemExit(f'Unknown pilot variant {name}')
    out=a.out/name
    if out.exists():raise SystemExit(f'Refusing to overwrite {out}')
    cmd=[sys.executable,str(ROOT/'scripts/train_surface_detail_study.py'),'--dataset',str(ROOT/'datasets/surface_detail_v1_p1'),'--out',str(out),'--train-objects',*split['train'],'--eval-objects',*split['validation'],'--steps','2000','--fusion','joint','--overlap-weight','0','--log-every','200',*configs[name]]
    print(json.dumps({'started':name,'training_objects':len(split['train']),'validation_objects':len(split['validation'])}),flush=True);ts=time.time()
    with (a.out/'logs'/f'{name}.log').open('w') as f:result=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    row={'variant':name,'returncode':result.returncode,'seconds':time.time()-ts,'command':cmd};completed.append(row)
    (a.out/'execution.json').write_text(json.dumps({'exploratory_not_formal_p1_acceptance':True,'eligible_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'runs':completed},indent=2)+'\n');print(json.dumps(row),flush=True)
    if result.returncode:raise SystemExit(f'Failed {name}; inspect log')
