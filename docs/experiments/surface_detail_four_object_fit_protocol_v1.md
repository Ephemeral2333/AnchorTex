# 四物体共享拟合诊断：连续 8,000 步协议

日期：2026-09-06。本页在本轮训练结果产生前登记。本轮检查共享网络能否拟合少量训练对象，不作为新物体泛化实验或正式 P1/P2 验收。

## 研究问题与固定范围

上一轮 33 物体共享 point 模型仅训练 2,000 次更新；原四个 P0 对象分别仅获得 60、64、60、60 次更新，六相机宏平均 LPIPS 相对 195 改善 0.212%。这说明已有训练预算下，至少这些训练对象本身也尚未明显拟合，不能只根据验证集模糊诊断为泛化失败。

本轮从相同 seed 初始化一个共享网络，训练以下四对象；不从旧共享 checkpoint 继续训练，不逐对象另建网络，不修改训练集或根据结果换对象：

1. `Crosley_Alarm_Clock_Vintage_Metal`
2. `Tag_Dishtowel_Basket_Weave_Red_18_x_26`
3. `Threshold_Porcelain_Teapot_White`
4. `Sushi_Mat`

训练数据使用 `datasets/surface_detail_v1_p0/`，与现存 `p0_joint_v1/J` 同源。本轮只评估这些训练对象；相机 2/5 是同一训练对象的保留相机，不能标为独立验证物体。

## 固定模型、损失与采样

| 项目 | 固定值 |
|---|---|
| 模型 | `SurfaceDetailRestorer`，6,247,107 参数 |
| reference/source 通道 | 16 / 8；source encoder 32/64/32 |
| decoder 宽度 | 64/128/256/384 |
| 残差范围 | ±0.5 |
| seed | 20260906 |
| 优化器 | AdamW，lr 2e-4，betas 0.9/0.99，weight_decay 1e-4 |
| 精度与梯度裁剪 | BF16 autocast；global grad norm 上限 1 |
| 条件 | multiview；按输入可见性选择 4 个源视图 |
| 融合 | J：同一次更新的两个真实重叠 patch 先融合，再计算渲染与点损失 |
| 损失 | 0.25 chart L1 + render L1 + 0.1 edge L1 + 0.1 LPIPS + 0.2 point L1 + 0.01 flat residual regularizer |
| 重叠一致性损失 | 0 |
| patch | crop 256；legacy 选区；每训练相机至多 12 个 |
| atlas / 缓存视图 / 损失渲染尺寸 | 2048 / 1024 / 512 |
| 几何阈值 | point_distance 0.02；depth_tolerance 0.0005 |
| 训练相机 | 0 / 4 / 9 / 14；四对象均通过 accepted 规则 |
| 对象采样 | 每个对象连续更新 4 次；每轮用 seed+71 的独立 RNG 打乱全部四对象 |
| 物体内采样 | 从至少 32 个共有 atlas texel 的真实重叠 pair 中取样；沿用同一 pair RNG |

上述值与旧 P0 J 以及 `shared_pilot_v1/point` 一致。只改变共享对象数和更新预算，不同时加入 geometry 选区、overlap loss、新网络层或新损失。

## 连续轨迹与预登记快照

一次运行 `--steps 8000 --snapshot-steps 2000 4000 8000 --skip-final-evaluation`。训练中只保存快照，不插入基于结果的调参、学习率变化、提前停止或 checkpoint 选择。三个快照来自同一次优化器轨迹，统一在训练结束后评估。

| 快照 | 全部更新 | 每对象更新 | 每对象 patch 预测数 | 交付路径（相对本轮根目录） |
|---|---:|---:|---:|---|
| 2k | 2,000 | 500 | 1,000 | `training/checkpoint_step_002000.pt` |
| 4k | 4,000 | 1,000 | 2,000 | `training/checkpoint_step_004000.pt` |
| 8k | 8,000 | 2,000 | 4,000 | `training/checkpoint_step_008000.pt` |
| 旧 P0 J，每对象独立网络 | 全四对象合计 8,000 | 2,000 | 4,000 | 原目录，只读引用 |

2k/4k/8k 都是完整的对象采样轮数，表中的曝光数不是近似估计。最终仍应从训练日志逐对象核实实际数目。

8k 与旧 P0 J 匹配的是每对象更新与 patch 数；共享网络经历 8,000 次 AdamW 更新，每个独立网络仅经历 2,000 次，因此不能称为完全相同优化过程。共享采样 RNG 会在不同对象之间消耗，单对象 patch 顺序也不与旧 J 严格配对。该比较回答少量对象能否被一份模型同时拟合，不能单独分离网络容量、跨对象干扰与优化器历史的作用。

## 输入缓存可比性审计

实施前只读检查了四对象 P0 与 P1 的全部 `.pt`：每对象 14 个、合计 56 个文件一致。相同 inode 的硬链接直接确认同一文件；非同一 inode 时以 SHA-256 比较。P1 的 `labels_eval/view_002.pt`、`view_005.pt` 对应 P0 的 `labels_train/` 同名文件；其余输入、atlas、视图几何、训练标签按同名对应，无缺失或不同内容。

| 对象 | 相同 `.pt` 数 | P0 legacy patch 数 | 合格 pair anchor 数 |
|---|---:|---:|---:|
| 时钟 | 14 | 46 | 46 |
| 红毛巾 | 14 | 48 | 48 |
| 茶壶 | 14 | 48 | 47 |
| 寿司帘 | 14 | 44 | 44 |

两个根目录的 manifest SHA 不同，原因包括阶段声明、label 布局、复用来源等元数据；不能因此宣称数据张量不同，也不能用 manifest 不同替代内容审计。对应输入与标签一致使旧 P1 point 的四训练对象诊断可作为低曝光参考。

P0 将全部六相机标签放在 `labels_train/`，目录名不等于获准训练集合。`StudyData(with_labels=True)` 先过滤指定的训练相机，并将训练期 `eval_views` 收缩到这些相机，`ObjectPool` 也只传入训练视图。必须保持这些约束，确保 2/5 标签只在预测 atlas 已保存后的评估阶段加载。

## 评估与可视化

三个快照统一写入 `step_002000/`、`step_004000/`、`step_008000/`。冻结评估入口使用显式 `--expected-step`：加载后的真实 `ck.step` 必须吻合该参数，并且中间 step 必须属于 checkpoint 自身 `config.snapshot_steps` 中的预登记集合。`config.steps` 始终保留真实计划终点 8,000，不把中间快照伪装为 final checkpoint。

每个对象和快照均报告：

- 训练相机 0/4/9/14、保留相机 2/5，以及六相机汇总的 RGB MAE、LPIPS crop、PSNR；物体等权宏平均，不按可见像素数重加权。
- 相对同对象 195 的误差变化、点颜色误差与 atlas 覆盖；同时展示旧 P0 J，避免只有新模型之间相互比较。
- 同视角完整模型、固定 ROI 的钟面数字和织物/竹帘细节；所有方法共用相机、光照、裁剪、缩放，不单独锐化某方法。
- 每个阶段的标准 OBJ、MTL、PNG；UV 方向转换只作用于正式外部格式导出，原 atlas 与内部渲染约定保持明确。用独立 Blender 导入验证方向与纹理位置，并核查几何未改变。

训练相机与保留相机表分开，二者都属于已训练物体诊断。全部三个快照都交付，不根据保留相机挑最好模型。普通锐化的旧独立验证集数值不直接混入此四训练对象表。

## 解释边界与后续判断

本轮关注 2k→4k→8k 是否出现稳定的拟合与可见细节改善，以及 8k 与旧单对象 J 的距离。若明显接近单对象结果，再扩大共享训练预算以检查独立物体；若训练对象仍模糊，先检查监督覆盖、损失、跨对象梯度干扰与模型表达，不把失败自动归为训练步数不足或泛化失败。若 LPIPS 变好但真实模型数字/织纹无明显改善，明确报告感知指标与视觉目标不一致。

不凭四个已训练对象证明方法泛化、论文章节创新成立或达到正式 P1/P2 验收。原 P0 的 30% 颜色误差改善门槛不根据新结果降低；此预算诊断也不替代该门槛。单 seed、四对象以及稀疏相机监督的限制保留。

## 保存与 resume 审查

当前原训练器保存模型、AdamW 状态、真实 step、对象名单、pair RNG、torch CPU/GPU RNG 和配置；恢复 RNG 放在 LPIPS 构造之后，避免初始化消耗改变后续随机状态。对象顺序由独立 seed+71 RNG 重建，并以绝对 step 索引，固定名单/顺序与 block_updates 时，扩展终点不会改变已发生的采样前缀。现有数据装载、patch 构建和网络没有随机增强或 dropout。

仍有以下实施注意点：

1. 原循环只有覆盖式 `checkpoint_latest.pt`；本轮新增命名快照应复用同一步 latest 保存，避免快照 step 与状态不一致，记录快照 SHA。
2. 原冻结评估器只允许 `ck.step == config.steps`；必须显式支持上述预登记中间快照，保留默认 final-only 约束。
3. 原 resume 对配置的 invariant 检查未包含数据张量指纹或 amp，且没有把源代码 SHA 固化进 checkpoint。若发生中断，应同时核对运行溯源/数据指纹/AMP，不能仅因 model_config 一致就当作精确延续。
4. 原 resume 日志追加且计数只统计本次 invocation；在非日志 flush 点崩溃时可能出现丢行，或在 latest 之后存在多余日志行。需要按真实恢复 step 截断/去重后核算总曝光。本轮一次连续训练绕开该边界，不以分段 resume 代替快照。
5. checkpoint 未保存 global Python/NumPy RNG；当前训练采样用显式保存的局部 Python RNG，数据管线未见这两个全局 RNG 消费，所以不是本轮已证实的问题。将来加入随机增强时必须同步保存并检查。
6. CUDA grid_sample/index_add 等算子未配置完全确定性，不能因为 RNG 已保存就承诺跨进程恢复逐 bit 相同。无中断连续轨迹加预登记快照足以完成本轮比较。

来源：`scripts/train_surface_detail_study.py`、`scripts/train_surface_detail.py`、`models/surface_detail/restorer.py`、`scripts/evaluate_surface_detail_study_checkpoint.py`，以及原 P0 J 与 shared pilot 的 resolved_run、training_data_qa 和训练对象诊断记录。本页审查过程未启动 GPU、未改训练器；运行完成情况与 QA 另在本轮结果报告中记录。
