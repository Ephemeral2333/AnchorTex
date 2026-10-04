#!/usr/bin/env python3
"""Predict static surface-detail atlases from inputs only, without evaluation.

Restores model architecture, conditioning, and patch rules from the checkpoint.
The optional Python file-open guard rejects all label and original GT reads.
"""
from __future__ import annotations
# Explicit independent copy of scripts/infer_surface_detail_study.py
# Source SHA256 at copy time: f94ed9e0e21e6e2a0107b2fbd7cf7904cac42c2162fd1091ff1d351a1ecf849e
# New evidence/spectrum implementation; the source file remains unchanged.
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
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


def plain(value):
    if isinstance(value,Path):return str(value)
    if isinstance(value,dict):return {key:plain(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [plain(item) for item in value]
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--objects',nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--audit-no-labels',action='store_true')
    args=parser.parse_args()
    if args.out.exists():parser.error('Use a fresh output directory; existing inference artifacts are preserved')
    if len(set(args.objects))!=len(args.objects):parser.error('Duplicate object names')
    if any(Path(name).name!=name or name in ['.','..'] for name in args.objects):parser.error('Object names must be single directory components')
    args.out.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(4)
    original_load=torch.load;tensor_reads=[];forbidden_reads=[];open_count=0
    gt_root=(ROOT/'datasets/google_scanned_objects/meshes/google_scanned_objects').resolve()
    def forbidden(path):
        try:path=Path(os.fsdecode(path)).resolve()
        except (TypeError,ValueError):return False
        return any(part in {'labels_train','labels_eval'} for part in path.parts) or path==gt_root or gt_root in path.parents
    def guarded_load(path,*load_args,**load_kwargs):
        filename=path if isinstance(path,(str,bytes,os.PathLike)) else getattr(path,'name',path)
        tensor_reads.append(str(filename))
        if args.audit_no_labels and forbidden(filename):
            forbidden_reads.append(str(filename));raise PermissionError(f'Input-only inference forbids label/GT tensor: {filename}')
        return original_load(path,*load_args,**load_kwargs)
    def audit_hook(event,event_args):
        nonlocal open_count
        if event=='open':
            open_count+=1
            if forbidden(event_args[0]):
                forbidden_reads.append(str(event_args[0]));raise PermissionError(f'Input-only inference forbids GT/label open: {event_args[0]}')
    if args.audit_no_labels:sys.addaudithook(audit_hook)
    torch.load=guarded_load;started=time.perf_counter();results=[];error=None
    try:
        from scripts.train_surface_evidence_detail import StudyData,infer,source_fingerprints,validate_evidence_checkpoint_config
        from scripts.train_surface_detail import rgb_image
        from models.surface_detail.evidence_restorer import SurfaceEvidenceRestorer as SurfaceDetailRestorer
        from pointdreamer.surface_detail_export import export_standard_viewer_mesh
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if not {'model','model_config','config','training_objects'}<=set(checkpoint):raise ValueError('Requires a study checkpoint with model_config and saved config')
        validate_evidence_checkpoint_config(checkpoint)
        config=dict(checkpoint['config']);config['dataset']=args.dataset;config['out']=args.out
        required={'train_views','eval_views','crop','render_size','sources','patches_per_view','point_distance','depth_tolerance','patch_selection','condition','amp'}
        if not required<=set(config):raise ValueError('Checkpoint misses inference rules: '+str(sorted(required-set(config))))
        study_args=SimpleNamespace(**config)
        model=SurfaceDetailRestorer(**checkpoint['model_config']).cuda().eval();model.load_state_dict(checkpoint['model'])
        torch.cuda.reset_peak_memory_stats()
        resolved={'mode':'pure_input_static_atlas_inference_no_evaluation','checkpoint':str(args.checkpoint.resolve()),
                  'checkpoint_sha256':sha(args.checkpoint),'checkpoint_step':checkpoint['step'],
                  'training_objects':checkpoint['training_objects'],'inference_objects':args.objects,
                  'model_config':checkpoint['model_config'],'effective_inference_config':plain(config),
                  'audit_no_labels':args.audit_no_labels,'inference_rule_source':'checkpoint config; only dataset/output roots overridden',
                  'source_hashes':source_fingerprints(Path(__file__))}
        (args.out/'resolved_run.json').write_text(json.dumps(resolved,indent=2,ensure_ascii=False)+'\n')
        for name in args.objects:
            output=args.out/name;output.mkdir(exist_ok=False);object_started=time.perf_counter()
            path=args.dataset/name;manifest_path=path/'manifest.json';manifest=json.loads(manifest_path.read_text())
            object_resolved={**plain(config), 'object':name, 'training_objects':checkpoint['training_objects'],
                             'checkpoint_sha256':resolved['checkpoint_sha256'], 'model_config':checkpoint['model_config'],
                             'mode':'pure_input_static_atlas_inference_no_evaluation',
                             'evaluation_object_held_out':name not in checkpoint['training_objects'],
                             'audit_no_labels':args.audit_no_labels}
            (output/'resolved_run.json').write_text(json.dumps(object_resolved,indent=2,ensure_ascii=False)+'\n')
            with torch.no_grad():
                data=StudyData(path,study_args,torch.device('cuda'),with_labels=False)
                atlas,coverage=infer(data,model,study_args)
                if not torch.isfinite(atlas).all():raise RuntimeError('Nonfinite inferred atlas: '+name)
                rgb_image(atlas).save(output/'restored_atlas.png')
                rgb_image(coverage.float().repeat(3,1,1)).save(output/'coverage.png')
                source=Path(manifest['input_fingerprints']['geometry']['path'])
                if not source.is_absolute():source=ROOT/source
                models=output/'models';models.mkdir()
                shutil.copy2(source,models/'model_normalized.obj')
                shutil.copy2(source.with_suffix('.mtl'),models/'model_normalized.mtl')
                rgb_image(atlas).save(models/'model_normalized.png')
                viewer_export=export_standard_viewer_mesh(models,output/'viewer_models')
                result={'object':name,'mode':'pure_input_static_atlas_inference_no_evaluation',
                        'training_object':name in checkpoint['training_objects'],'checkpoint_step':checkpoint['step'],
                        'source_manifest_sha256':sha(manifest_path),'mesh':str(models/'model_normalized.obj'),
                        'viewer_mesh':viewer_export['viewer_mesh'],'viewer_export_manifest':viewer_export['manifest_path'],
                        'atlas_sha256':sha(models/'model_normalized.png'),
                        'atlas_valid_coverage':float((coverage*data.valid).sum()/data.valid.sum().clamp_min(1)),
                        'patch_count':len(data.patches),'labels_loaded':False,'metrics_computed':False,
                        'elapsed_seconds':time.perf_counter()-object_started}
            (output/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');results.append(result)
            print('[inferred] '+json.dumps(result,ensure_ascii=False),flush=True)
            del data,atlas,coverage;gc.collect();torch.cuda.empty_cache()
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
    finally:
        torch.load=original_load
    audit={'enabled':args.audit_no_labels,'guard':'Python sys.addaudithook open + torch.load guard' if args.audit_no_labels else None,
           'forbidden_roots':['any labels_train directory','any labels_eval directory',str(gt_root)],
           'forbidden_read_attempts':forbidden_reads if args.audit_no_labels else None,
           'forbidden_read_count':len(forbidden_reads) if args.audit_no_labels else None,
           'python_open_events':open_count if args.audit_no_labels else None,'tensor_read_paths':tensor_reads,
           'passed':args.audit_no_labels and error is None and not forbidden_reads and len(results)==len(args.objects)}
    (args.out/'no_label_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n')
    summary={'completed':error is None and len(results)==len(args.objects),'error':error,
             'elapsed_seconds':time.perf_counter()-started,'objects':results,'audit_no_labels':audit,
             'checkpoint':str(args.checkpoint),'dataset':str(args.dataset),'evaluation_performed':False}
    (args.out/'result.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print('[done] '+json.dumps({key:value for key,value in summary.items() if key not in {'objects','audit_no_labels'}},ensure_ascii=False),flush=True)
    if error is not None:raise SystemExit(error)

if __name__=='__main__':main()
