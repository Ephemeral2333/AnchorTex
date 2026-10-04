#!/usr/bin/env python3
"""Apply the already selected amount=1/sigma=1 control to all broad validation objects."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.evaluate_surface_detail_unsharp import atlas_island_ids,island_unsharp
from scripts.train_surface_detail_study import evaluate_one,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'datasets/surface_detail_v1_broad_v1')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    split=json.loads((ROOT/'docs/experiments/surface_detail_split_v1.json').read_text());names=split['validation']
    a.out.mkdir(parents=True);torch.set_num_threads(4)
    config=SimpleNamespace(dataset=a.dataset,train_views=[0,4,9,14],eval_views=[0,4,9,14,2,5],
        crop=256,render_size=512,sources=4,patches_per_view=12,point_distance=.02,depth_tolerance=.0005,
        patch_selection='legacy',condition='multiview',amp=False,accepted_eval_views_only=True)
    import lpips
    metric=lpips.LPIPS(net='vgg').cuda().eval()
    for q in metric.parameters():q.requires_grad_(False)
    objects={}
    def transform(data):
        ids,_=atlas_island_ids(data.atlas['face_id'].cpu().numpy(),data.input['face_uvs_idx'].cpu().numpy())
        base=data.base.detach().cpu().permute(1,2,0).numpy()
        restored=island_unsharp(base,ids,1.,1.)
        return torch.from_numpy(restored).permute(2,0,1).to(data.device),data.valid
    for name in names:
        m=evaluate_one(name,None,metric,config,[],a.out/name,atlas_transform=transform)
        valid=[v for v in m['views'] if v['metric_eligible']]
        objects[name]={**{k:float(np.mean([v[k] for v in valid])) for k in ['baseline_mae','restored_mae','baseline_lpips_crop','restored_lpips_crop']},
            'metric_views':[v['view'] for v in valid],'point_mae_restored':m['point_mae_restored']}
        print(json.dumps({'object':name,**objects[name]}),flush=True)
    result={'method':'UV-island unsharp','amount':1.,'sigma_atlas_texels':1.,'selected_on_old_four_validation':True,
        'new_parameter_search':False,'objects':objects,'test_evaluated':False,
        'object_macro':{k:float(np.mean([v[k] for v in objects.values()])) for k in ['baseline_mae','restored_mae','baseline_lpips_crop','restored_lpips_crop']},
        'source_hashes':{rel:sha(ROOT/rel) for rel in ['scripts/evaluate_surface_detail_broad_unsharp.py','scripts/evaluate_surface_detail_unsharp.py','scripts/train_surface_detail_study.py']}}
    (a.out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
