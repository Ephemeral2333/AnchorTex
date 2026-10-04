# 共享 point 模型：训练对象拟合补充诊断

日期：2026-09-06。仅评估已完成的最终2000-step checkpoint；没有追加训练、选择 checkpoint 或读取保留 test。

**共享模型在原 P0 四个训练对象上的平均 diagnostic LPIPS 仅改善 0.212%，四个独立 validation 对象改善 1.040%。** 训练物体自身也没有显示明显的感知细节改善，因此当前结果不足以将失败归因为泛化问题。这个2000-step共享先导中，每个被诊断的训练对象只实际参与60或64次更新，训练量、优化目标或融合表达能力仍可能限制结果；本诊断不能区分这些原因。

## 同一个冻结 checkpoint 的两组结果

统一以固定195几何/2048 atlas导出静态纹理，以0/4/9/14/2/5六视角评价。LPIPS 是主 study 的512渲染、可靠前景mask和最多256px crop诊断值，不是官方全图分数。先对每物体视图平均，再对物体等权平均；改善比例按组平均误差计算。两组对象难度不同，不能由绝对误差差值直接判断过拟合。

| 对象组 | baseline → restored LPIPS↓ | LPIPS改善 | MAE改善 | PSNR变化 |
|---|---:|---:|---:|---:|
| 原P0四个训练对象（追加诊断） | 0.104395 → 0.104174 | 0.212% | 1.915% | +0.096 dB |
| 四个未见validation对象（原主表） | 0.122508 → 0.121233 | 1.040% | 4.345% | +0.193 dB |

## 训练对象逐物体

| 对象 | 实际训练更新数 | LPIPS改善 | MAE改善 |
|---|---:|---:|---:|
| Crosley_Alarm_Clock_Vintage_Metal | 60 | 0.575% | 2.425% |
| Tag_Dishtowel_Basket_Weave_Red_18_x_26 | 64 | 0.126% | 1.118% |
| Threshold_Porcelain_Teapot_White | 60 | 0.659% | 6.157% |
| Sushi_Mat | 60 | -0.234% | 2.117% |

其中寿司垫 LPIPS 轻微变差；四物体 MAE 均改善，但颜色误差改善不代表细节恢复。

四个训练对象再按相机角色拆分，避免六视角平均掩盖监督视角上的拟合：

| 相机子集 | LPIPS改善 | MAE改善 |
|---|---:|---:|
| 训练相机0/4/9/14 | 0.276% | 1.903% |
| 保留相机2/5 | 0.059% | 1.941% |

## 执行与完整性

- 独立带GT评价入口：`scripts/evaluate_surface_detail_study_checkpoint.py`。加载保存的架构、条件、patch规则及训练名单；模型冻结，不创建优化器；拒绝非最终step、保留test对象和覆盖已有结果。
- checkpoint：`output/12_surface_detail_v1/shared_pilot_v1/point/checkpoint_latest.pt`。
- SHA256：`448ca0217c6aa0ab9044e7378d82570c40b0a61006abcbd93578c90f33164984`。评价前后哈希一致。
- 逐对象静态OBJ/PNG、逐视图指标、resolved输入配置与源码哈希：`output/12_surface_detail_v1/shared_pilot_v1/point_training_diagnostic/`。
- 聚合证据：`summary.json`、`train_vs_validation.json`、`camera_role_diagnostic.json`。该目录单列为追加诊断，不并入validation主表，也不替换其样本。
- 评价墙钟38.61秒、GPU峰值分配0.953GiB，仅作为资源记录，不用于方法速度比较。

共享point最终checkpoint还在四个validation对象上完成独立纯输入推理审计，禁止访问labels_train、labels_eval和原始GT根目录；0次禁止读取，四个导出PNG与原study输出逐文件SHA256一致。纯输入审计独立于本节带GT指标计算，证据位于 `output/12_surface_detail_v1/pure_input_audit_v1/shared_point_validation/`。
