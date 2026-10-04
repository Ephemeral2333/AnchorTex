#!/usr/bin/env python3
"""Package standard OBJ controls and all three shared training stages for viewing."""
from pathlib import Path
import argparse, hashlib, json, shutil, sys, zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pointdreamer.surface_detail_export import export_standard_viewer_mesh

OBJECTS=[('clock','Crosley_Alarm_Clock_Vintage_Metal'),('red_towel','Tag_Dishtowel_Basket_Weave_Red_18_x_26'),('teapot','Threshold_Porcelain_Teapot_White'),('sushi_mat','Sushi_Mat')]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'output/12_surface_detail_v1/shared_four_object_fit_v1')
    args=parser.parse_args();r=args.root;out=r/'cloudcompare_models'
    if out.exists():raise FileExistsError(out)
    qa=json.loads((r/'viewer_qa/blender_qa.json').read_text())
    if not qa.get('passed'):raise ValueError('Independent Blender validation has not passed')
    out.mkdir();records=[]
    groups=[('00_baseline_195','baseline195'),('01_per_object_J','per_object_J')]+[(f'02_shared_{s:06d}',f'shared_{s}') for s in [2000,4000,8000]]
    for group,tag in groups:
        for short,name in OBJECTS:
            if tag.startswith('shared_'):
                step=int(tag.split('_')[1]);source=r/f'step_{step:06d}'/name/'viewer_models'
            else:
                base=ROOT/'output/12_surface_detail_v1/p0_joint_v1/J'/name
                legacy=base/('external_render_qa/baseline_models' if tag=='baseline195' else 'models')
                source=r/'reference_viewer_models'/tag/name
                export_standard_viewer_mesh(legacy,source)
            sq=json.loads((source/'viewer_export_qa.json').read_text())
            assert sq['passed'] and sq['uv_convention']=='standard_obj_v_up'
            dest=out/group/name;dest.mkdir(parents=True)
            files=[]
            for ext in ['obj','mtl','png']:
                src=source/f'model_normalized.{ext}'
                assert sha(src)==sq['export_sha256'][src.name]
                dst=dest/(f'{short}_{tag}.obj' if ext=='obj' else src.name)
                shutil.copy2(src,dst);assert sha(src)==sha(dst)
                files.append({'file':str(dst.relative_to(out)),'source':str(src),'sha256':sha(dst)})
            obj=dest/f'{short}_{tag}.obj'
            assert 'mtllib model_normalized.mtl' in obj.read_text()
            assert 'map_Kd model_normalized.png' in (dest/'model_normalized.mtl').read_text()
            records.append({'object':name,'method':tag,'obj':str(obj.relative_to(out)),'files':files})
    manifest={'passed':True,'uv_convention':'standard_obj_v_up','models':len(records),'all_packaged_payloads_match_standard_sources':True,'all_material_texture_references_resolve':True,'new_shared_models_blender_qa':'evidence/blender_qa.json','scope':'four training objects; no independent-object generalization test','records':records}
    (out/'manifest_and_qa.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    evidence=out/'evidence';evidence.mkdir()
    shutil.copy2(r/'viewer_qa/blender_qa.json',evidence/'blender_qa.json')
    for name in ['overview.png','details.png','heldout_view_002_details.png','heldout_view_005_details.png','training_loss.png','object_metrics.csv','aggregate_metrics.csv','shared_vs_per_object.csv','comparison_qa.json','aggregates.json']:
        p=r/'summary'/name
        if p.exists():shutil.copy2(p,evidence/name)
    readme='''# 四物体共享训练：CloudCompare 标准模型包

20 个模型包含同一批四物体的 195 基线、单物体 J 和共享 2,000 / 4,000 / 8,000 步输出。三个共享阶段来自同一次连续训练，各物体分别获得 500 / 1,000 / 2,000 次更新。全部是训练物体诊断，不代表新物体泛化。

已转换为标准 OBJ 的 UV 方向。完整解压后打开 OBJ，保留同目录 MTL 与 PNG。同物体的坐标完全相同；每次显示一个版本，在同一视角交替查看。文件名包含方法和步数。

单物体 J 是每个对象独立训练2,000步；它是拟合程度的参照。共享参数和优化器轨迹不同，不能当作完全相同优化过程。新训练输出的12个模型已由 Blender 标准导入复核；参考模型的标准导出另有源指纹与转换QA。本机没有运行 CloudCompare GUI。

## 模型入口

'''
    for group,tag in groups:
        readme+=f'### {tag}\n\n'
        for rec in records:
            if rec['method']==tag:readme+=f'- [{rec["object"]}]({rec["obj"]})\n'
        readme+='\n'
    readme+='## 对照与检查\n\n[完整模型对照](evidence/overview.png) · [固定细节对照](evidence/details.png) · [数值结果](evidence/aggregate_metrics.csv) · [模型清单与文件指纹](manifest_and_qa.json)\n'
    (out/'README.md').write_text(readme)
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out.parent))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps({'package':str(out),'archive':str(archive),'models':len(records),'zip_mib':archive.stat().st_size/2**20}))

if __name__=='__main__':main()
