#!/usr/bin/env python3
"""Validate P1 cache roles, input integrity, accepted supervision and file hashes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
from collections import defaultdict

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_surface_detail_dataset import sha
from pointdreamer.surface_detail_sampling import sample_atlas


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'datasets/surface_detail_v1_p1')
    p.add_argument('--split',type=Path,default=ROOT/'docs/experiments/surface_detail_split_v1.json')
    args=p.parse_args();started=time.time();torch.set_num_threads(4)
    split=json.loads(args.split.read_text());expected=split['train']+split['pilot_validation'];reports=[];errors=[]
    required_views={0,4,9,14,2,5};train_views={0,4,9,14}
    if {x.name for x in args.dataset.iterdir() if x.is_dir()}!=set(expected):errors.append('dataset object directories do not exactly match approved40')
    for index,name in enumerate(expected):
        directory=args.dataset/name;m=json.loads((directory/'manifest.json').read_text())
        if not m.get('complete'):errors.append(name+': incomplete manifest');continue
        if m.get('split_sha256')!=sha(args.split):errors.append(name+': split hash mismatch')
        data=torch.load(directory/'input/object.pt',map_location='cpu',weights_only=False)
        if data['base_atlas'].shape!=(3,2048,2048) or data['source'].shape!=(8,8,256,256):errors.append(name+': bad input dimensions')
        for key in ['base_atlas','source','points_xyz','points_rgb']:
            if not torch.isfinite(data[key]).all():errors.append(name+': nonfinite '+key)
        hashes={};views=[]
        for key,info in m['input_fingerprints'].items():
            if sha(info['path'])!=info['sha256']:errors.append(name+': changed raw source '+key)
        for pt in sorted(directory.rglob('*.pt')):hashes[str(pt.relative_to(directory))]=sha(pt)
        training_names={f.name for f in (directory/'labels_train').glob('view_*.pt')}
        eval_names={f.name for f in (directory/'labels_eval').glob('view_*.pt')}
        expected_train={f'view_{v:03d}.pt' for v in train_views} if m['split']=='train' else set()
        expected_eval={f'view_{v:03d}.pt' for v in required_views} - expected_train
        if training_names!=expected_train or eval_names!=expected_eval:errors.append(name+': label directory role violation')
        for vi in sorted(required_views):
            g=torch.load(directory/f'geometry_cache/view_{vi:03d}.pt',map_location='cpu',weights_only=False)
            folder='labels_train' if m['split']=='train' and vi in train_views else 'labels_eval'
            l=torch.load(directory/folder/f'view_{vi:03d}.pt',map_location='cpu',weights_only=False)
            for key in ['uv','reference','source_grid','position','depth']:
                if not torch.isfinite(g[key]).all():errors.append(f'{name}/{vi}: nonfinite {key}')
            if not torch.isfinite(l['target']).all():errors.append(f'{name}/{vi}: nonfinite GT')
            fraction=float(l['valid'].sum()/g['mask'].sum().clamp_min(1))
            if bool(l['accepted'])!=(fraction>=.5):errors.append(f'{name}/{vi}: inconsistent accepted threshold')
            predicted=sample_atlas(data['base_atlas'][None],g['uv'][None],g['mask'][None],background=(0,0,0),wrap_uv=True)[0]
            max_error=float((predicted-g['base_rgb']).abs().max())
            if max_error>1e-6:errors.append(f'{name}/{vi}: roundtrip max {max_error}')
            views.append({'view_id':vi,'label_directory':folder,'accepted':bool(l['accepted']),
                          'reliable_foreground_fraction':fraction,'roundtrip_max_abs_error':max_error})
        accepted_train=[v['view_id'] for v in views if v['view_id'] in train_views and v['accepted']] if m['split']=='train' else []
        report={'object':name,'split':m['split'],'manifest_sha256':sha(directory/'manifest.json'),'tensor_sha256':hashes,
                'views':views,'accepted_train_view_ids':accepted_train,'eligible_for_distinct_camera_training':m['split']=='train' and len(accepted_train)>=2}
        reports.append(report)
        print(f'[qa] {index+1}/{len(expected)} {name}: accepted_train={accepted_train}',flush=True)
    shape_groups=defaultdict(list)
    for entry in split['objects']:shape_groups[entry['files']['geometry']['sha256']].append(entry['object'])
    duplicate_recon=[{'geometry_sha256':h,'objects':names} for h,names in shape_groups.items() if len(names)>1]
    excluded=[{'object':r['object'],'accepted_train_view_ids':r['accepted_train_view_ids'],'reason':'fewer_than_two_geometrically_reliable_training_cameras'}
              for r in reports if r['split']=='train' and not r['eligible_for_distinct_camera_training']]
    result={'passed':not errors,'errors':errors,'dataset':str(args.dataset),'split_sha256':sha(args.split),
            'audit_script_sha256':sha(__file__),'elapsed_seconds':time.time()-started,'object_count':len(reports),
            'tensor_file_count':sum(len(r['tensor_sha256']) for r in reports),'objects':reports,
            'eligible_train_objects':[r['object'] for r in reports if r['eligible_for_distinct_camera_training']],
            'excluded_train_objects':excluded,'pilot_validation_objects':split['pilot_validation'],
            'rejected_views':[{'object':r['object'],'split':r['split'],**v} for r in reports for v in r['views'] if not v['accepted']],
            'within_train_duplicate_reconstructed_geometry':duplicate_recon,
            'note':'Split remains unchanged. Eligibility uses only geometric correspondence threshold fixed before P1 training, not model performance.'}
    (args.dataset/'cache_qa.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    (args.dataset/'eligible_training_objects.json').write_text(json.dumps({'split_sha256':result['split_sha256'],'cache_qa_sha256':sha(args.dataset/'cache_qa.json'),'train':result['eligible_train_objects'],'excluded':excluded,'validation':split['pilot_validation']},indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k in ['passed','errors','elapsed_seconds','object_count','tensor_file_count','excluded_train_objects','within_train_duplicate_reconstructed_geometry']},indent=2,ensure_ascii=False),flush=True)
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
