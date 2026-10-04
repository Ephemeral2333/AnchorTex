#!/usr/bin/env python3
"""Prepare the audited 36-train + four-validation P1 cache without test labels."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_surface_detail_dataset import export_one, sha
import torch
import nvdiffrast.torch as dr


def reuse_p0(entry,args):
    name=entry['object'];src=args.reuse_root/name;dst=args.out_root/name
    if not (src/'manifest.json').exists():return None
    old=json.loads((src/'manifest.json').read_text())
    if not old.get('complete') or set(old['view_ids'])!=set(args.view_ids) or old['resolution']!=args.res or old['atlas_resolution']!=args.atlas_res:return None
    if old['split_sha256']!=sha(args.split):raise RuntimeError('P0 split fingerprint mismatch')
    for key,info in old['input_fingerprints'].items():
        if sha(info['path'])!=info['sha256']:raise RuntimeError(f'P0 source changed: {name}/{key}')
    files={}
    for path in sorted(src.rglob('*')):
        if not path.is_file() or path.name=='manifest.json':continue
        rel=path.relative_to(src)
        if rel.parts[0] not in ['input','geometry_cache','previews','labels_train']:continue
        if rel.parts[0]=='labels_train':
            vi=int(re.search(r'_(\d{3})\.',rel.name).group(1))
            folder='labels_train' if entry['split']=='train' and vi in args.train_view_ids else 'labels_eval'
            rel=Path(folder)/rel.name
        target=dst/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if sha(target)!=sha(path):raise RuntimeError(f'Refusing to replace different P1 cache: {target}')
        else:os.link(path,target)
        files[str(rel)]={'source':str(path),'sha256':sha(path),'hardlink':target.stat().st_ino==path.stat().st_ino}
    manifest=dict(old)
    manifest.update(stage='P1_multiobject_train_and_pilot_validation',label_role_stage='p1',
                    view_ids=args.view_ids,train_view_ids=args.train_view_ids if entry['split']=='train' else [],
                    label_layout={str(i):'labels_train' if entry['split']=='train' and i in args.train_view_ids else 'labels_eval' for i in args.view_ids},
                    cache_reuse={'kind':'immutable_file_hardlinks','source':str(src),'source_manifest_sha256':sha(src/'manifest.json'),'files':files},
                    preparation_script_sha256=sha(__file__),split_audit_sha256=sha(args.audit))
    (dst/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(f'[reuse] {name}: {len(files)} immutable hardlinks',flush=True)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',type=Path,default=ROOT/'docs/experiments/surface_detail_split_v1.json')
    p.add_argument('--audit',type=Path,default=ROOT/'docs/experiments/surface_detail_split_audit_v1/audit.json')
    p.add_argument('--out-root',type=Path,default=ROOT/'datasets/surface_detail_v1_p1')
    p.add_argument('--reuse-root',type=Path,default=ROOT/'datasets/surface_detail_v1_p0')
    p.add_argument('--objects',nargs='+')
    args=p.parse_args();args.res=1024;args.atlas_res=2048;args.view_ids=[0,4,9,14,2,5];args.train_view_ids=[0,4,9,14]
    args.stage='p1';args.inputs_only=False;args.append_views=False;args.overwrite=False
    audit=json.loads(args.audit.read_text());split=json.loads(args.split.read_text())
    if not audit.get('decision',{}).get('can_proceed_p1') or audit['split_sha256']!=sha(args.split):
        raise RuntimeError('Split requires a matching completed audit before P1 preparation')
    names=args.objects or split['train']+split['pilot_validation']
    approved=set(split['train']+split['pilot_validation'])
    if not set(names)<=approved:raise RuntimeError('This P1 preparation only allows frozen train and pilot-validation objects')
    entries={x['object']:x for x in split['objects']}
    args.out_root.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(args.out_root).free
    estimated_new=sum(1 for n in names if not (args.reuse_root/n/'manifest.json').exists())*1.35*2**30
    if free<estimated_new+20*2**30:raise RuntimeError('Insufficient disk headroom for P1 export')
    torch.set_num_threads(4);ctx=None;started=time.time();results=[]
    for index,name in enumerate(names):
        result=reuse_p0(entries[name],args)
        if result is None:
            if ctx is None:ctx=dr.RasterizeCudaContext(device=torch.device('cuda'))
            with torch.no_grad():result=export_one(entries[name],args,ctx)
        results.append(result)
        done={'complete':index+1,'planned':len(names),'object':name,'elapsed_seconds':time.time()-started}
        (args.out_root/'preparation_progress.json').write_text(json.dumps(done,indent=2)+'\n')
        print('[progress] '+json.dumps(done),flush=True)
    manifests=[json.loads(f.read_text()) for f in sorted(args.out_root.glob('*/manifest.json'))]
    summary={'complete':True,'objects':[r['object'] for r in manifests],'counts':{s:sum(r['split']==s for r in manifests) for s in ['train','validation','test']},
             'split_sha256':sha(args.split),'split_audit_sha256':sha(args.audit),'preparation_script_sha256':sha(__file__),
             'elapsed_seconds':time.time()-started,'label_layout':'train objects views 0/4/9/14 in labels_train; all other requested labels in labels_eval',
             'reused_count':sum('cache_reuse' in r for r in manifests),
             'rejected_views':[{'object':r['object'],**v} for r in manifests for v in r['views'] if not v.get('accepted',False)]}
    (args.out_root/'export_summary.json').write_text(json.dumps(manifests,indent=2,ensure_ascii=False)+'\n')
    (args.out_root/'preparation_manifest.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print('[done] '+json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
