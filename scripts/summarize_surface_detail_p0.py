#!/usr/bin/env python3
"""Pack completed P0 diagnostics into honest, inspectable result materials."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

OBJECTS=[('Crosley_Alarm_Clock_Vintage_Metal','Clock',9),('Tag_Dishtowel_Basket_Weave_Red_18_x_26','Woven towel',0),('Threshold_Porcelain_Teapot_White','Porcelain teapot',0),('Sushi_Mat','Sushi mat',0)]

def mean(rows,key):return sum(r[key] for r in rows)/len(rows)
def grid(root,out,heldout=False,detail=False):
    cell=370;labelw=135;header=92;rowh=405
    im=Image.new('RGB',(labelw+3*cell,header+4*rowh),(246,247,249));d=ImageDraw.Draw(im)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
    d.text((15,12),'P0: GT-supervised per-object overfit diagnostic',font=font,fill=(20,20,20))
    d.text((15,38),'Unseen camera of trained objects; NOT unseen-object generalization.' if heldout else 'Training-camera visualization. Original geometry; only the texture changes.',font=small,fill=(65,65,65))
    for j,h in enumerate(['GT reference','195 baseline','Restored texture']):d.text((labelw+j*cell+10,67),h,font=font,fill=(20,20,20))
    for i,(name,label,view) in enumerate(OBJECTS):
        if heldout:view=5
        p=root/name/'external_render_qa';qa=json.loads((p/'qa.json').read_text())
        row=next(x for x in qa['views'] if x['view']==view)
        box=row['detail_box'] if detail else row['foreground_box']
        y=header+i*rowh;d.text((8,y+20),label,font=small,fill=(20,20,20));d.text((8,y+44),f'view {view}',font=small,fill=(70,70,70))
        for j,m in enumerate(['GT','baseline','restored']):
            src=Image.open(p/f'view_{view:03d}_{m}_1024.png').convert('RGB').crop(box)
            src.thumbnail((cell-12,rowh-24),Image.Resampling.LANCZOS)
            im.paste(src,(labelw+j*cell+(cell-src.width)//2,y+(rowh-src.height)//2))
    im.save(out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('output/12_surface_detail_v1/p0_overfit_v2'));args=p.parse_args();root=args.root
    out=root/'summary';out.mkdir(exist_ok=True);rows=[];viewrows=[]
    for name,label,_ in OBJECTS:
        result=json.loads((root/name/'result.json').read_text());metrics=json.loads((root/name/'evaluation/metrics.json').read_text());qa=json.loads((root/name/'external_render_qa/qa.json').read_text())
        if not qa['passed']:raise RuntimeError(name+' external mesh QA failed')
        train=[r for r in metrics['views'] if r['role']=='training_camera'];new=[r for r in metrics['views'] if r['role']!='training_camera']
        record={'object':name,'label':label,'training_mae_baseline':mean(train,'baseline_mae'),'training_mae_restored':mean(train,'restored_mae'),'training_lpips_baseline':mean(train,'baseline_lpips_crop'),'training_lpips_restored':mean(train,'restored_lpips_crop'),'unseen_camera_lpips_baseline':mean(new,'baseline_lpips_crop'),'unseen_camera_lpips_restored':mean(new,'restored_lpips_crop'),'point_mae_baseline':metrics['point_mae_baseline'],'point_mae_restored':metrics['point_mae_restored'],'atlas_coverage':metrics['atlas_valid_coverage'],'seconds':result['elapsed_seconds'],'peak_gpu_gib':result['peak_gpu_memory_gib']}
        record['training_mae_improvement_fraction']=1-record['training_mae_restored']/record['training_mae_baseline']
        record['p0_30pct_color_gate']=record['training_mae_improvement_fraction']>=.30
        rows.append(record)
        for r in qa['views']:viewrows.append(dict(object=name,**r))
    with (out/'object_metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'external_render_metrics.json').write_text(json.dumps(viewrows,indent=2)+'\n')
    for heldout,detail,name in [(False,False,'overview.png'),(False,True,'details.png'),(True,False,'unseen_camera_overview.png'),(True,True,'unseen_camera_details.png')]:grid(root,out/name,heldout,detail)
    lines=['# P0 第一轮结果：细节可以写回网格，泛化尚未验证','',
           '本轮完成了四个开发物体分别训练的过拟合诊断。每个物体都使用自己的 GT 监督训练，**不能将这些结果当作未见物体泛化或论文主表成绩**。四个训练相机为 0/4/9/14；相机 2/5 不参与训练损失，但仍属于同一个训练物体。', '',
           '## 直接看图','', '[四物体总览](overview.png) · [局部细节](details.png) · [未训练相机总览](unseen_camera_overview.png) · [未训练相机细节](unseen_camera_details.png)','',
           '三列从左到右为 GT、195 基线、恢复后的真实 UV 网格。全图和局部框均从输入基线/几何确定；没有按新方法误差挑选。图片来自导出的 OBJ/MTL/PNG，经独立渲染器重渲染。','',
           '## 数值（P0 自定义诊断协议）','',
           '以下 LPIPS 是共同可靠前景的包围框感知距离：原生 1024 渲染后 area 降到 512，再在共同 mask/crop 下送入 VGG LPIPS，crop 最大边 256。它不是官方 full54 全图 LPIPS。训练与 GT 使用输入点云的共同归一化，另有 GT 深度/法线筛选的有效区域。','',
           '| 物体 | 训练相机 LPIPS：基线→恢复 | 未训练相机 LPIPS：基线→恢复 | 训练相机颜色 MAE 降幅 | ≥30%门槛 |','|---|---|---|---:|---|']
    for r in rows:lines.append(f"| {r['label']} | {r['training_lpips_baseline']:.4f} → {r['training_lpips_restored']:.4f} | {r['unseen_camera_lpips_baseline']:.4f} → {r['unseen_camera_lpips_restored']:.4f} | {r['training_mae_improvement_fraction']:.1%} | {'通过' if r['p0_30pct_color_gate'] else '未通过'} |")
    lines += ['', '## 已验证与限制','',
              '- 模型约 624.7 万参数；各物体独立训练 4,000 updates，单卡 RTX 5090；各物体均使用第 4,000 步最终 checkpoint，没有按评估相机选择模型。',
              '- P0 使用一次一个参考 patch，没有实现完整的重叠 patch 联合损失；编码发生在源图对齐之后；残差上限本轮为 ±0.5。这些与正式设计的差异已记录，不表示正式 L3 已实现完毕。',
              '- 输出 atlas 为 2048；独立 renderer 已核对六个视角，网格几何字节保持不变，贴图采样与可微渲染一致。',
              '- 原始点约束使用最近 atlas 表面 texel 的近似对应；覆盖率和全局 point MAE 保存在 CSV。尚无正式 seam metric、用户盲测或外部方法比较。',
              '- 边界/不可见区域仍保留 195，存在不完整覆盖；Hann 重叠归一化本身不能保证覆盖边界无突变。',
              '- 时钟背面 view2 的输入选定局部 ROI 在独立 1024 检查中略有退化，应结合 external_render_metrics.json 查看；不能只挑正面。',
              '- 即便外观明显改善，也仍需通过预先设定的颜色门槛和独立物体 pilot；本轮没有运行36训练物体的正式泛化实验。', '',
              '## 额外诊断与下一步','',
              '时钟的独立 GT 直接 atlas 优化诊断在 300 步达到训练相机 MAE 降幅 83.65%，说明固定几何和当前标签下还有拟合空间。它依赖 GT 和逐 texel 自由参数，不是可部署方法，也不计入上表的网络结果。记录见相邻的 `p0_atlas_oracle_clock/`（该补充诊断不包含在下方主实验复现脚本中）。', '',
              '下一步先定位 patch 覆盖与单 patch 训练/整体融合的差异，完成 P0 门槛，再开展独立物体 P1 及匹配对照。当前数据不足以确认多视角融合和点云损失各自的贡献。', '',
              '## 可复现命令','', '解释器：`/home/liyh/anaconda3/envs/pointdreamer/bin/python`。从仓库根目录运行 `bash scripts/run_surface_detail_p0.sh`，默认写入新的 `output/12_surface_detail_v1/p0_reproduction/`。需要现有 195/180 缓存、原始 GSO 资产及上述 Python 环境；训练记录见各物体 resolved_run.json。', '',
              '## 产物','']
    for name,label,_ in OBJECTS:
        lines.append(f'- {label}：[纹理网格](../{name}/models/model_normalized.obj) · [纹理 PNG](../{name}/models/model_normalized.png) · [checkpoint](../{name}/checkpoint_latest.pt) · [逐视角结果](../{name}/evaluation/metrics.json) · [独立渲染核验](../{name}/external_render_qa/qa.json)')
    lines += ['', '## 检查与溯源', '']
    if (root/'qa').is_dir():
        lines.append('本次复现的采样与模型检查见 `../qa/`。')
    if (root/'provenance').is_dir():
        lines.append('本轮代码快照与输入指纹见 `../provenance/`。')
    if root.resolve() == Path('output/12_surface_detail_v1/p0_overfit_v2').resolve():
        lines.append('本轮数据、模型、采样、标签隔离检查见仓库 `output/12_surface_detail_v1/p0_qa/`、`output/12_surface_detail_v1/p0_no_label_inference_audit/` 和 `datasets/surface_detail_v1_p0/identity_qa.json`。标签隔离审计使用同一推理实现的 P0 smoke checkpoint，未对四份最终 checkpoint 逐一重跑。')
    else:
        lines.append('标签隔离审计和额外 atlas oracle 为首轮独立诊断，未由本次主实验复现脚本重跑；不能当作此运行新生成的检查。输入数据路径与参数见各物体 resolved_run.json。')
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(rows,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
