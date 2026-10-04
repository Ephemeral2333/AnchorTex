#!/usr/bin/env python3
"""One continuous 8k-update shared fit, evaluated at three predeclared steps."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OBJECTS=['Crosley_Alarm_Clock_Vintage_Metal','Tag_Dishtowel_Basket_Weave_Red_18_x_26','Threshold_Porcelain_Teapot_White','Sushi_Mat']
STEPS=[2000,4000,8000]
SOURCES=['scripts/run_surface_detail_four_object_fit.py','scripts/train_surface_detail_study.py','scripts/train_surface_detail.py','scripts/evaluate_surface_detail_study_checkpoint.py','scripts/render_surface_detail_results.py','pointdreamer/surface_detail_export.py','pointdreamer/surface_detail_joint.py','pointdreamer/surface_detail_patch_selection.py','pointdreamer/surface_detail_sampling.py','models/surface_detail/restorer.py','utils/camera_utils.py','docs/experiments/surface_detail_four_object_fit_protocol_v1.md','docs/experiments/surface_detail_split_v1.json']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'output/12_surface_detail_v1/shared_four_object_fit_v1')
    a=p.parse_args()
    if a.out.exists():raise FileExistsError('Choose a fresh output root: '+str(a.out))
    for path in SOURCES:
        if not (ROOT/path).is_file():raise FileNotFoundError(path)
    a.out.mkdir(parents=True);(a.out/'logs').mkdir();provenance=a.out/'provenance';provenance.mkdir()
    hashes={}
    for rel in SOURCES:
        src=ROOT/rel;dst=provenance/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);hashes[rel]=sha(src)
    (provenance/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    dataset=ROOT/'datasets/surface_detail_v1_p0'
    data_qa={}
    for name in OBJECTS:
        obj=dataset/name
        entries={str(path.relative_to(obj)):sha(path) for path in sorted(obj.rglob('*.pt'))}
        data_qa[name]={'manifest_sha256':sha(obj/'manifest.json'),'tensor_sha256':entries}
        dst=provenance/'dataset_manifests'/name;dst.mkdir(parents=True);shutil.copy2(obj/'manifest.json',dst/'manifest.json')
    (provenance/'data_fingerprints.json').write_text(json.dumps(data_qa,indent=2)+'\n')
    execution={'protocol':'four-object training-fit diagnosis; no independent-object validation','training_objects':OBJECTS,'snapshot_steps':STEPS,'continuous_training':True,'runs':[]}
    def run(label,command):
        print(json.dumps({'started':label,'command':command}),flush=True);started=time.perf_counter()
        with (a.out/'logs'/f'{label}.log').open('w') as log:
            proc=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        row={'label':label,'command':command,'returncode':proc.returncode,'elapsed_seconds':time.perf_counter()-started};execution['runs'].append(row)
        (a.out/'execution.json').write_text(json.dumps(execution,ensure_ascii=False,indent=2)+'\n');print(json.dumps(row),flush=True)
        if proc.returncode:raise RuntimeError(f'{label} failed; inspect its log')
    run('training',[sys.executable,str(ROOT/'scripts/train_surface_detail_study.py'),'--dataset',str(dataset),'--out',str(a.out/'training'),'--train-objects',*OBJECTS,'--eval-objects',*OBJECTS,'--steps','8000','--snapshot-steps','2000','4000','8000','--skip-final-evaluation','--fusion','joint','--condition','multiview','--point-weight','0.2','--overlap-weight','0','--seed','20260906','--lr','0.0002','--block-updates','4','--log-every','100','--checkpoint-every','500'])
    changed=[rel for rel,digest in hashes.items() if sha(ROOT/rel)!=digest]
    if changed:raise RuntimeError(f'Frozen execution sources changed during training: {changed}')
    for step in STEPS:
        label=f'step_{step:06d}';ck=a.out/'training'/f'checkpoint_step_{step:06d}.pt'
        run(label+'_evaluate',[sys.executable,str(ROOT/'scripts/evaluate_surface_detail_study_checkpoint.py'),'--checkpoint',str(ck),'--expected-step',str(step),'--dataset',str(dataset),'--objects',*OBJECTS,'--out',str(a.out/label)])
        run(label+'_render',[sys.executable,str(ROOT/'scripts/render_surface_detail_results.py'),'--dataset-root',str(dataset),'--run-root',str(a.out/label)])
    execution['training_and_three_evaluations_completed']=True
    (a.out/'execution.json').write_text(json.dumps(execution,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'completed':str(a.out),'next':'summarize, independent Blender verification, viewer package'}),flush=True)


if __name__=='__main__':main()
