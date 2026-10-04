#!/usr/bin/env python3
"""Frozen final or preregistered-step evaluation WITH GT labels; not pure input inference.

Restores saved architecture and inference rules, forbids reserved test objects,
and never trains or chooses a checkpoint. Training-object diagnostic scores
must be reported separately from unseen-object validation scores.
"""
from __future__ import annotations
# Explicit independent copy of scripts/evaluate_surface_detail_study_checkpoint.py
# Source SHA256 at copy time: ed791f25f1f58eec693344b8eef30e1e862de31c5203a9a9e6b2ef5f6ab85e7d
# New evidence/spectrum implementation; the source file remains unchanged.
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def to_json(value):
    if isinstance(value,Path):return str(value)
    if isinstance(value,dict):return {k:to_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [to_json(v) for v in value]
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--objects',nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected-step',type=int,help='Require this exact step, predeclared in the training snapshot-steps config')
    args=p.parse_args()
    split=json.loads((ROOT/'docs/experiments/surface_detail_split_v1.json').read_text())
    if len(args.objects)!=len(set(args.objects)):p.error('Duplicate evaluation objects')
    if set(args.objects)&set(split['test']):p.error('Reserved test objects are prohibited in this diagnostic entry point')
    if set(args.objects)-set(split['train']+split['validation']):p.error('Objects must belong to frozen train or validation split')
    if args.out.exists():p.error('Choose a new output directory; previous diagnostic results are preserved')
    for name in args.objects:
        if not (args.dataset/name/'manifest.json').is_file():p.error('Missing dataset object: '+name)
    import numpy as np
    import torch
    from models.surface_detail.evidence_restorer import SurfaceEvidenceRestorer as SurfaceDetailRestorer
    from scripts.train_surface_evidence_detail import evaluate_one, source_fingerprints, validate_evidence_checkpoint_config
    torch.set_num_threads(4);start=time.perf_counter();checkpoint_sha=sha(args.checkpoint)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if not {'model','model_config','training_objects','config','step'}<=set(ck):raise ValueError('Expected a study checkpoint containing full model and inference config')
    validate_evidence_checkpoint_config(ck)
    requested_final=ck['config'].get('steps')
    if args.expected_step is None:
        if requested_final is None or ck['step']!=requested_final:
            raise ValueError(f'Only final checkpoints are accepted without --expected-step: saved step {ck["step"]}, planned final {requested_final}')
        selection='none; exactly the declared final step'
    else:
        if ck['step']!=args.expected_step or args.expected_step not in ck['config'].get('snapshot_steps',[]):
            raise ValueError('Expected step must match checkpoint and its preregistered snapshot_steps')
        selection=f'predeclared diagnostic snapshot at {args.expected_step}; no metric-based selection'
    if set(ck['training_objects'])-set(split['train']):raise ValueError('Checkpoint training objects violate frozen train split')
    config=dict(ck['config']);config['dataset']=args.dataset;config['out']=args.out;config['evaluated_checkpoint_step']=ck['step'];study_args=SimpleNamespace(**config)
    model=SurfaceDetailRestorer(**ck['model_config']).cuda().eval();model.load_state_dict(ck['model'])
    for parameter in model.parameters():parameter.requires_grad_(False)
    import lpips
    loss_fn=lpips.LPIPS(net='vgg').cuda().eval()
    for parameter in loss_fn.parameters():parameter.requires_grad_(False)
    args.out.mkdir(parents=True,exist_ok=False)
    resolved={'mode':'frozen_declared_checkpoint_GT_evaluation_not_pure_inference','checkpoint':str(args.checkpoint.resolve()),
              'checkpoint_sha256':checkpoint_sha,'checkpoint_step':ck['step'],'checkpoint_selection':selection,
              'training_objects':ck['training_objects'],'evaluation_objects':args.objects,'model_config':ck['model_config'],
              'effective_config':to_json(config),'optimizer_created':False,'gradient_updates':0,'GT_labels_used_for_metrics':True,
              'scope':'Additional training-object diagnostics are separate from unseen-object validation main table',
              'source_hashes':source_fingerprints(Path(__file__)),
              'dataset_manifest_sha256':{name:sha(args.dataset/name/'manifest.json') for name in args.objects}}
    (args.out/'resolved_run.json').write_text(json.dumps(resolved,indent=2,ensure_ascii=False)+'\n')
    metrics={};objects=[]
    for name in args.objects:
        with torch.no_grad():m=evaluate_one(name,model,loss_fn,study_args,ck['training_objects'],args.out/name)
        metrics[name]=m
        row={'object':name,'role':'training_object_diagnostic' if name in ck['training_objects'] else 'unseen_object_validation'}
        eligible=[v for v in m['views'] if v.get('metric_eligible',True)]
        if not eligible:raise RuntimeError('No QA-eligible evaluation cameras: '+name)
        row['metric_views']=[v['view'] for v in eligible]
        row['excluded_metric_views']=[v['view'] for v in m['views'] if not v.get('metric_eligible',True)]
        for key in ['mae','lpips_crop','psnr']:
            baseline=float(np.mean([v['baseline_'+key] for v in eligible]))
            restored=float(np.mean([v['restored_'+key] for v in eligible]))
            row['baseline_'+key]=baseline;row['restored_'+key]=restored
            if key!='psnr':row[key+'_relative_improvement']=1-restored/max(baseline,1e-12)
        objects.append(row);print('[evaluated] '+json.dumps(row),flush=True)
    if sha(args.checkpoint)!=checkpoint_sha:raise RuntimeError('Checkpoint file changed during supposedly frozen evaluation')
    groups={}
    for role in sorted({r['role'] for r in objects}):
        rows=[r for r in objects if r['role']==role]
        group={'objects':[r['object'] for r in rows]}
        for key in ['mae','lpips_crop','psnr']:
            for prefix in ['baseline','restored']:group[prefix+'_'+key]=float(np.mean([r[prefix+'_'+key] for r in rows]))
            if key!='psnr':group[key+'_relative_improvement']=1-group['restored_'+key]/max(group['baseline_'+key],1e-12)
        groups[role]=group
    result={'checkpoint_sha256':checkpoint_sha,'checkpoint_step':ck['step'],'objects':objects,'groups':groups,
            'elapsed_seconds':time.perf_counter()-start,'gradient_updates':0,'GT_evaluation':True,
            'peak_gpu_memory_gib':torch.cuda.max_memory_allocated()/2**30,'scope':resolved['scope']}
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+'\n')
    (args.out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print('[done] '+json.dumps({'groups':groups,'elapsed_seconds':result['elapsed_seconds'],'checkpoint_sha256':checkpoint_sha}),flush=True)

if __name__=='__main__':main()
