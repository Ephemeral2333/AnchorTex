#!/usr/bin/env python3
"""Run real surface-detail inference while denying all GT/label file reads.

The guard intercepts Python file opens (including torch.load and PIL) and
records tensor reads. It is an executable regression audit, not a model test.
Use a disposable output directory; inputs and checkpoint are read-only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'datasets/surface_detail_v1_p0')
    p.add_argument('--object',default='Crosley_Alarm_Clock_Vintage_Metal')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'output/12_surface_detail_v1/p0_smoke_v2_clock/checkpoint_latest.pt')
    p.add_argument('--out',type=Path,default=ROOT/'output/12_surface_detail_v1/p0_no_label_inference_audit')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    tensor_reads=[]; denied=[]; open_count=0
    gt_root=(ROOT/'datasets/google_scanned_objects/meshes/google_scanned_objects').resolve()

    def forbidden(path):
        try:
            path=Path(os.fsdecode(path)).resolve()
        except (TypeError,ValueError):
            return False
        return 'labels_train' in path.parts or path==gt_root or gt_root in path.parents

    def hook(event,event_args):
        nonlocal open_count
        if event=='open':
            open_count+=1
            path=event_args[0]
            if forbidden(path):
                denied.append(str(path))
                raise PermissionError(f'Inference audit forbids GT/label access: {path}')

    original_load=torch.load
    def guarded_load(path,*load_args,**load_kwargs):
        name=path if isinstance(path,(str,bytes,os.PathLike)) else getattr(path,'name',path)
        if forbidden(name):
            denied.append(str(name))
            raise PermissionError(f'Inference audit forbids tensor label access: {name}')
        tensor_reads.append(str(name))
        return original_load(path,*load_args,**load_kwargs)

    sys.addaudithook(hook)
    torch.load=guarded_load
    from scripts.train_surface_detail import main as infer_main
    argv=sys.argv
    sys.argv=['train_surface_detail.py','--dataset',str(args.dataset),'--object',args.object,
              '--checkpoint',str(args.checkpoint),'--out',str(args.out/'inference'),
              '--inference-only','--patches-per-view','12']
    started=time.time();error=None
    try:
        infer_main()
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
    finally:
        sys.argv=argv;torch.load=original_load
    products=['restored_atlas.png','models/model_normalized.obj','models/model_normalized.png']
    existing={x:(args.out/'inference'/x).is_file() for x in products}
    result={'passed':error is None and not denied and all(existing.values()),
            'elapsed_seconds':time.time()-started,'object':args.object,'checkpoint':str(args.checkpoint),
            'guard':'sys.addaudithook open deny labels_train and original GT root; torch.load logging',
            'denied_access_attempts':denied,'torch_load_paths':tensor_reads,'python_open_events':open_count,
            'products':existing,'error':error,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'inference_script_sha256':hashlib.sha256((ROOT/'scripts/train_surface_detail.py').read_bytes()).hexdigest()}
    (args.out/'audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    if not result['passed']:
        raise SystemExit(1)

if __name__=='__main__':
    main()
