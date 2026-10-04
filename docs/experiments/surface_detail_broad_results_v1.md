# 跨物体网络实验最终结果 v1

日期：2026-09-07。状态：四组33k初筛、三组66k及三随机种子确认、全部审计和模型打包已完成。

**当前结论：质量融合 MQ 有小幅数值收益，但尚未达到多个未训练物体上肉眼明显更清楚的目标；当前 NAFNet 适配在继续训练后出现明显的训练／验证分化。当前证据不足以把本轮结构改动作为“普遍提升视觉细节”的论文主结论。**

## 三随机种子的主结果

每个模型用33对象训练66,000次更新，每对象2,000次；三个种子为20260906/07/08。每个seed在同一9个validation对象内先平均合格相机，再对对象等权平均。下表的±为三个seed的样本标准差。LPIPS越低越好。

| 方法 | LPIPS | 相对输入195的改善 |
|---|---:|---:|
| 输入195（固定对照） | 0.107810 | — |
| 固定锐化（固定对照） | 0.107291 | 0.48% |
| M0：原融合 + U-Net | 0.107100 ± 0.000982 | +0.66% |
| MQ：质量融合 + U-Net | 0.106339 ± 0.000232 | +1.36% |
| MB：原融合 + NAFNet | 0.110314 ± 0.001272 | -2.32% |

MQ相对M0的宏均值改善约0.71%，三个seed的方向均改善；但只有2/9对象在三个seed都改善，其余7/9存在对象级方向变化。该结果支持进一步检查质量融合，尚不能证明它带来稳定且广泛的视觉收益。MB三个seed均差于M0。

来源：[三seed完整统计](../../output/12_surface_detail_v1/broad_architecture_v1/seed_confirmation_summary/README.md)、[逐对象/seed数据](../../output/12_surface_detail_v1/broad_architecture_v1/seed_confirmation_summary/object_seed_metrics.csv)。只有9个独立对象，不把27个对象×seed视作27个独立样本；本轮没有显著性或人类偏好结论。

## 收益分布及敏感性检查

独立读取81份最终对象指标和9份锐化指标重算，均值/SD与既有汇总误差小于1e-12。MQ的对象三seed均值相对195为7改善、2退化，相对固定锐化仅4改善、5退化（此处按差值正负计数，不能混同采用平局阈值的单seed表）。较大的相对195收益来自杯子8.59%、Medallion手巾3.86%、Squirrel3.69%；Spritz篮子退化7.50%、压力锅退化1.39%。

作为后验敏感性分析，若临时去掉杯子，其余八对象的MQ宏均值反而比195差0.331%。主表始终保留全部九对象，不据此筛掉任何对象；该计算说明整体小收益依赖少数对象。MQ相对M0的其他指标也不是全线改善：平均PSNR略低0.01384 dB，点颜色MAE略高0.13%。

证据：[独立最终复核](../../output/12_surface_detail_v1/broad_architecture_v1/review_metrics_final.md)、[可复算数字](../../output/12_surface_detail_v1/broad_architecture_v1/review_metrics_final.json)。

## 为什么不能按33k的单次排名决定网络

| 首seed的阶段 | M0 验证LPIPS | MQ 验证LPIPS | MB 验证LPIPS | MQB 验证LPIPS |
|---|---:|---:|---:|---:|
| 33k | 0.107649 | 0.107970 | 0.105419 | 0.108737 |
| 66k | 0.106286 | 0.106157 | 0.109837 | 未晋级，未训练66k |

MB在33k时相对195改善2.22%，当时排第一；66k却回落。与此同时，首seed的33个训练对象LPIPS从输入0.087142降到MB的0.044298，改善约49.17%；该seed的验证LPIPS反而比输入恶化约1.88%。这与过拟合现象一致，但本轮没有隔离验证具体原因，也不能据此断言NAFNet架构普遍无效。

其他两个seed的33k快照已经保存，但没有正式评价，因此目前不能把“NAFNet早停在33k是否稳定更好”说成已验证。MQB在33k按预定规则未晋级，没有三seed66k结果。

来源：[33k四组比较](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_033000/README.md)、[66k三组比较](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_066000/README.md)、[33训练对象单列诊断](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_066000/training_aggregate_metrics.csv)。

## 肉眼效果与原生细节

本次助手目视检查了首seed66k的九物体固定细节图和独立Blender标准OBJ总览。整体模型大多仍接近输入；保温包细密布纹、三种毛巾织纹、压力锅文字及线缆接触处伪影没有被可靠恢复。MQ总体更像轻微修正，不能称“明显更清楚”；MB在部分位置增加颗粒/斑驳感，纹理变化不等同于正确细节。这里只是助手的图像检查，不是人类盲评。

首seed的原生1024固定ROI辅助LPIPS：195=0.340415，M0=0.341775，MB=0.349454，MQ=0.340201。MQ只约改善0.063%，其gradient MAE仍略差于195。因此主指标的小幅改善没有转化成同等明确的高频细节收益。该辅助表仅8/9对象有合格ROI（Cable无合格ROI），不能当作三seed或完整九对象的主指标。

来源：[原生ROI辅助诊断](../../output/12_surface_detail_v1/broad_architecture_v1/visual_processing/final_step_066000/native_roi_diagnostic/README.md)。标准OBJ图/转台只制作了首seed，其他两seed完成了主评价和标准导出，不借此宣称所有seed经过目视检查。 独立助手检查覆盖首seed全9对象的6个固定细节视角，以及标准OBJ的4方位（9对象×3组×4方位，共108帧），详见[最终视觉复核](../../output/12_surface_detail_v1/broad_architecture_v1/visual_processing/final_step_066000/assistant_visual_review.md)。

## 模型与完整图像

- [66k全九物体整体对比](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_066000/overview.png)
- [66k全九物体固定细节](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_066000/details.png)
- [Blender标准OBJ总览](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_066000/standard_obj_overview.png)
- [66k模型包：36模型，约178 MiB](../../output/12_surface_detail_v1/broad_architecture_v1/cloudcompare_models_step_066000.zip)：九对象×输入/M0/MB/MQ，均为首seed已固定的结果，没有按对象或seed挑最好版本。
- [模型目录与24帧转台入口](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_066000/README.md)
- [33k四组模型包：45模型，约218 MiB](../../output/12_surface_detail_v1/broad_architecture_v1/cloudcompare_models_step_033000.zip)

CloudCompare完整解压后打开对应方法/物体的OBJ，保留同目录MTL和PNG；在同一视角逐个显示版本。标准导出修复了旧包的UV约定问题，学习模型已由Blender原生导入验证；没有声称在本机运行过CloudCompare GUI。

## 检查与研究边界

最终审计通过：3组×3seed全部完成，同seed的训练采样完全一致；九组纯输入推理各72文件与正式输出同SHA，共648份payload；所有AdamW步数66,000；42对象的588张量哈希一致，15个冻结源码和12个初始化文件通过核验。全部54个展示相机保留，52个合格相机进入主指标；Spritz的view4/5因原有几何QA不合格而排除。

这个9val集合参与过历史开发和本轮33k候选筛选，尚不是新的外部测试集。固定锐化也沿用旧4val选择过的参数。本轮证明完整实验链可运行，并给出当前改动的局限，没有完成新的外部物体测试、正式论文基线或人类视觉偏好实验。

证据：[最终审计](../../output/12_surface_detail_v1/broad_architecture_v1/qa/artifacts_final_066000_/all_seeds.json)、[完整执行状态](../../output/12_surface_detail_v1/broad_architecture_v1/completion_pipeline/status.json)。

## 后续方向（已转入正式方法研发）

用户已授权直接进入新方法实现与训练，见[本轮正式方法计划](surface_evidence_detail_plan_v1.md)。补齐NAF早停评价是可选诊断，不是研发前置。上一轮结果与冻结协议保持不变。
