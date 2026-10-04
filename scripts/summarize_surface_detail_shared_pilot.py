#!/usr/bin/env python3
"""Summarize fixed shared checkpoints on object-held-out validation assets."""
import argparse,csv,hashlib,json
import torch
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
NAMES=['Threshold_Textured_Damask_Bath_Towel_Pink','Squirrel','Ecoforms_Cup_B4_SAN','Embark_Lunch_Cooler_Blue']
LABELS=['Pink towel','Squirrel','Cup','Cooler bag']
METHODS=['atlas_only','single','multi','point']

def avg(rows,key):return sum(r[key] for r in rows)/len(rows)

def image_grid(root,out,methods,detail=False,view=5):
    cell=340;labelw=112;header=91;rh=360
    canvas=Image.new('RGB',(labelw+len(methods)*cell,header+4*rh),(246,247,249));d=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
    d.text((12,12),'Shared model: object-held-out VALIDATION; no per-object fine-tuning.',font=font,fill=(20,20,20))
    d.text((12,38),'Exploratory pilot, 33 training objects / 4 validation objects; fixed view '+str(view)+'. Not the final test.',font=small,fill=(65,65,65))
    for j,(key,label,path) in enumerate(methods):d.text((labelw+j*cell+8,65),label,font=font,fill=(20,20,20))
    for i,(name,label) in enumerate(zip(NAMES,LABELS)):
        ref=root/'point'/name/'external_render_qa';qa=json.loads((ref/'qa.json').read_text());row=next(r for r in qa['views'] if r['view']==view)
        box=row['detail_box'] if detail else row['foreground_box'];y=header+i*rh
        d.text((7,y+18),label,font=small,fill=(20,20,20))
        for j,(key,title,path) in enumerate(methods):
            folder=ref if key in ('GT','baseline') else path/name/'external_render_qa'
            file=folder/f"view_{view:03d}_{key if key in ('GT','baseline') else 'restored'}_1024.png"
            img=Image.open(file).convert('RGB').crop(box)
            scale=min((cell-10)/img.width,(rh-18)/img.height)
            img=img.resize((round(img.width*scale),round(img.height*scale)),Image.Resampling.LANCZOS)
            canvas.paste(img,(labelw+j*cell+(cell-img.width)//2,y+(rh-img.height)//2))
    canvas.save(out)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('output/12_surface_detail_v1/shared_pilot_v1'));p.add_argument('--unsharp',type=Path,default=Path('output/12_surface_detail_v1/p1_unsharp_validation'));a=p.parse_args();root=a.root
    selected=json.loads((a.unsharp/'selection.json').read_text());sharp_root=a.unsharp/selected['selected_global_parameters']['tag']
    eligible=json.loads(Path('datasets/surface_detail_v1_p1/eligible_training_objects.json').read_text())
    assert len(eligible['train'])==33 and set(eligible['validation'])==set(NAMES)
    expected_conditions={'atlas_only':'atlas_only','single':'single','multi':'multiview','point':'multiview'}
    configs={};baseline_hashes={}
    for method in METHODS:
        config=json.loads((root/method/'resolved_run.json').read_text());configs[method]=config
        ck=torch.load(root/method/'checkpoint_latest.pt',map_location='cpu',weights_only=False)
        assert ck['step']==2000 and ck['training_objects']==eligible['train']
        assert config['steps']==2000 and config['train_objects']==eligible['train']
        assert set(config['eval_objects'])==set(NAMES) and set(config['eval_views'])=={0,4,9,14,2,5}
        assert config['condition']==expected_conditions[method] and config['point_weight']==(.2 if method=='point' else 0)
        assert config['fusion']=='joint' and config['overlap_weight']==0
        runtime=json.loads((root/method/'runtime.json').read_text())
        assert set(runtime['object_update_counts_this_invocation'])==set(eligible['train'])
        assert sum(runtime['object_update_counts_this_invocation'].values())==2000
        assert min(runtime['object_update_counts_this_invocation'].values())>0
        del ck
    fixed=('seed','crop','render_size','sources','patches_per_view','patch_selection','widths','residual_max','lr','train_views','chart_weight','render_weight','block_updates','depth_tolerance','point_distance','parameters','source_hashes')
    for key in fixed:assert all(configs[m][key]==configs['point'][key] for m in METHODS),key
    training_manifests=[]
    for method in METHODS:
        qa=json.loads((root/method/'training_data_qa.json').read_text())
        training_manifests.append({name:(row['manifest_sha256'],row['accepted_views'],row['rejected_views']) for name,row in qa.items()})
    assert all(m==training_manifests[0] for m in training_manifests)
    out=root/'summary';out.mkdir(exist_ok=True);rows=[]
    for method in METHODS+['unsharp']:
        folder=sharp_root if method=='unsharp' else root/method
        for name in NAMES:
            m=json.loads((folder/name/'evaluation/metrics.json').read_text());qa=json.loads((folder/name/'external_render_qa/qa.json').read_text())
            if not qa['passed']:raise RuntimeError(f'{method}/{name} external mesh QA failed')
            if name in m['training_objects']:raise RuntimeError('Validation object present in training list')
            if not m['static_atlas_saved_before_labels_loaded']:raise RuntimeError('Missing input-first inference record')
            rs=m['views']
            assert len(rs)==6 and {r['view'] for r in rs}=={0,4,9,14,2,5}
            current_hash=hashlib.sha256((folder/name/'baseline_atlas.png').read_bytes()).hexdigest()
            if name in baseline_hashes:assert baseline_hashes[name]==current_hash
            else:baseline_hashes[name]=current_hash
            row={'method':method,'object':name,'baseline_lpips':avg(rs,'baseline_lpips_crop'),'lpips':avg(rs,'restored_lpips_crop'),'baseline_mae':avg(rs,'baseline_mae'),'mae':avg(rs,'restored_mae'),'baseline_psnr':avg(rs,'baseline_psnr'),'psnr':avg(rs,'restored_psnr'),'baseline_point_mae':m['point_mae_baseline'],'point_mae':m['point_mae_restored'],'atlas_coverage':m['atlas_valid_coverage']}
            row['lpips_relative_improvement']=1-row['lpips']/row['baseline_lpips'];rows.append(row)
    with (out/'object_metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    aggregates={}
    for method in METHODS+['unsharp']:
        subset=[r for r in rows if r['method']==method]
        aggregates[method]={'baseline_lpips':avg(subset,'baseline_lpips'),'lpips':avg(subset,'lpips'),'relative_lpips_improvement':1-avg(subset,'lpips')/avg(subset,'baseline_lpips'),'improved_objects':sum(r['lpips']<r['baseline_lpips'] for r in subset),'mae':avg(subset,'mae'),'baseline_mae':avg(subset,'baseline_mae'),'point_mae':avg(subset,'point_mae'),'baseline_point_mae':avg(subset,'baseline_point_mae')}
    (out/'aggregates.json').write_text(json.dumps(aggregates,indent=2)+'\n')
    (out/'comparison_qa.json').write_text(json.dumps({'passed':True,'same_training_objects':33,'same_validation_objects':4,'same_final_steps':2000,'same_baseline_atlas_hashes':baseline_hashes,'matched_configuration_keys':fixed},indent=2)+'\n')
    core=[('GT','GT reference',None),('baseline','195 baseline',None),('point','Multi + point',root/'point')]
    allmethods=[('GT','GT',None),('baseline','195',None),('unsharp','Unsharp (val tuned)',sharp_root),('atlas_only','Atlas only',root/'atlas_only'),('single','Single source',root/'single'),('multi','Multi source',root/'multi'),('point','Multi + point',root/'point')]
    for detail,name in [(False,'overview.png'),(True,'details.png')]:image_grid(root,out/name,core,detail)
    image_grid(root,out/'all_methods_details.png',allmethods,True)
    for view in [0,4,9,14,2,5]:image_grid(root,out/f'all_methods_view_{view:03d}_details.png',allmethods,True,view)
    lines=['# 共享模型探索性 pilot：独立物体验证','',
           '使用几何QA合格的33个训练物体训练一份共享模型，在预登记的4个validation对象上直接推理；每变体均2,000 updates、每次2patch、固定最终checkpoint。没有逐物体微调。原9个test对象未用于训练或本轮评价。此实验不代表正式P1已通过准入或最终论文测试。','',
           '[全物体对比](overview.png) · [局部细节](details.png) · [全部方法局部对比](all_methods_details.png)','',
           '图片来自实际导出OBJ的独立1024重渲染。view5在出结果前固定；ROI由195/重建前景决定。所有六相机的完整对比也保留在本目录。','',
           '## 诊断指标','',
           '下表按物体等权汇总六视图共同可靠前景的crop LPIPS（VGG），与官方full54全图指标不同；越低越好。三个旧训练对象按输入几何验收排除，而非按网络效果挑选。原划分、排除理由和历史两例几何错配已保留。','',
           '| 方法 | 平均 LPIPS | 相对195改善 | 改善物体数 |','|---|---:|---:|---:|']
    lines.append(f"| 195 | {aggregates['point']['baseline_lpips']:.5f} | — | — |")
    for method in ['unsharp']+METHODS:
        r=aggregates[method];lines.append(f"| {method} | {r['lpips']:.5f} | {r['relative_lpips_improvement']:+.1%} | {r['improved_objects']}/4 |")
    lines+=['','## 各物体结果','','| 物体 | 195 | 锐化 | atlas-only | single | multi | multi+point |','|---|---:|---:|---:|---:|---:|---:|']
    for name,label in zip(NAMES,LABELS):
        selected_rows={r['method']:r for r in rows if r['object']==name}
        values=[selected_rows['point']['baseline_lpips']]+[selected_rows[k]['lpips'] for k in ['unsharp']+METHODS]
        lines.append('| '+label+' | '+' | '.join(f'{v:.5f}' for v in values)+' |')
    diagnostic=root/'point_training_diagnostic/train_vs_validation.json'
    if diagnostic.exists():
        diagnosis=json.loads(diagnostic.read_text());train=diagnosis['cohorts']['training_four_objects']
        lines+=['','## 当前判断与拟合诊断','',
                f"point组相对195的平均诊断LPIPS改善{aggregates['point']['relative_lpips_improvement']:.2%}，低于普通锐化的{aggregates['unsharp']['relative_lpips_improvement']:.2%}；所有学习组均未达到5%的pilot感知改善目标。四验证物体的纹样、斑点和织纹仍明显模糊，视觉目标尚未达到。",'',
                f"同一point最终checkpoint在原P0四个训练对象上也只有{train['lpips_crop_relative_improvement']:.3%}的六视角LPIPS改善。每对象仅60–64次更新、120–128个patch，约为单物体P0暴露量的1/32。训练对象本身尚未明显拟合，不能简单把小收益归为泛化失败，更不能据此宣布结构达到能力上限。",'',
                '[冻结模型的训练对象诊断](../point_training_diagnostic/train_vs_validation.json) · [实际视觉复核](../visual_review.md) · [纯输入标签隔离审计](../../pure_input_audit_v1/shared_point_validation/no_label_audit.json)','',
                'CPU条件审计未发现非有限值或量纲异常；density通道大部分位置饱和，只提示区分度有限，尚不是已证明的效果原因。后续应先建立共享训练的拟合/预算证据，再讨论充分训练后的泛化与方法贡献。']
    lines+=['','## 结论边界','',
            '- 锐化从六组参数中在同四个validation物体上选一个全局参数，含验证选择偏差，不能把选中成绩当最终test估计。全部候选保存在锐化结果目录。',
            '- atlas-only为相同架构的条件删减对照，保留基础atlas/几何，移除点云和生成源证据；不是原165门控机制复现。单源计算成本较低，不能只按参数总数宣称算力完全匹配。',
            '- 四组端到端每组约4.4–4.6分钟，GPU峰值约2–2.5GiB；计时包含缓存加载/搬运与评估，且部分外部核验并行运行，不用于方法延迟排名。当前CPU缓存进程已观测到约52GiB RSS，复现时还需考虑主机内存。',
            '- 当前只有单seed、小样本validation、四个训练相机，尚无正式官方指标、seam指标或人评。H1/H2/H3是否成立必须结合对照和视觉结构错误，不能凭一个平均分决定。',
            '- point组与multi组仅相差点损失系数0.2，其余输入包含相同点云条件。该消融检验点损失的增量，不是是否使用任何点云信息。','',
            '## 产物与复现','',
            '从仓库根目录运行 `python scripts/run_surface_detail_shared_pilot.py --out <fresh-dir>`，使用pointdreamer环境；几何QA合格名单位于 `datasets/surface_detail_v1_p1/eligible_training_objects.json`。独立渲染使用 `scripts/render_surface_detail_results.py`。结果中的source hash、原配置、优化器与RNG状态均保留。','']
    for method in METHODS:lines.append(f'- {method}：[checkpoint](../{method}/checkpoint_latest.pt) · [运行配置](../{method}/resolved_run.json) · [训练数据验收](../{method}/training_data_qa.json) · [耗时](../{method}/runtime.json)')
    for name,label in zip(NAMES,LABELS):lines.append(f'- {label} 的 multi+point：[网格](../point/{name}/models/model_normalized.obj) · [逐视角指标](../point/{name}/evaluation/metrics.json) · [独立渲染核验](../point/{name}/external_render_qa/qa.json)')
    (out/'README.md').write_text('\n'.join(lines)+'\n');print(json.dumps(aggregates,indent=2))
if __name__=='__main__':main()
