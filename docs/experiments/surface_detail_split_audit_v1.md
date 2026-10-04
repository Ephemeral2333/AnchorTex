# Surface Detail P1 划分与近重复审计

日期：2026-09-06。结论：**可以保持原 36/9/9 划分开展 P1；本次筛查没有发现跨 split 的明显同一实例或资产复制。** 这不是“保证没有任何近重复”，也不能把历史 full54 改称全新外部测试集。划分未根据重建结果修改。

## 数据粒度和用途

每一行是一个 GSO 物体。审计覆盖 train 36、validation 9、test 9，共 54 个物体。P1 本轮只导出 36 个 train 和既定 4 个 pilot validation；原始 test 网格、纹理和商品缩略图仅用于重复身份筛查，不生成 test 训练标签、不参与训练、阈值选择或 checkpoint 选择。

可复核的证据：

- [完整 JSON 及逐资产哈希](surface_detail_split_audit_v1/audit.json)
- [人工视觉检查记录](surface_detail_split_audit_v1/manual_review.json)
- [可重跑 notebook](surface_detail_split_audit_v1/audit_companion.ipynb)
- 执行脚本：`scripts/audit_surface_detail_split.py`
- [训练对象接触图](surface_detail_split_audit_v1/contact_train.jpg)、[验证对象接触图](surface_detail_split_audit_v1/contact_validation.jpg)、[测试对象接触图](surface_detail_split_audit_v1/contact_test.jpg)
- 跨 split 候选：[第 1 页](surface_detail_split_audit_v1/candidate_pairs_00.jpg)、[第 2 页](surface_detail_split_audit_v1/candidate_pairs_01.jpg)、[第 3 页](surface_detail_split_audit_v1/candidate_pairs_02.jpg)

## 已执行检查

| 检查 | 结果 | 对实验的含义 |
|---|---|---|
| 54 个对象 ID 与 36/9/9 清单一致、互斥 | 通过，无重复分配 | 无对象 ID 泄漏 |
| 7 个预设系列分组约束 | 全部在单一 split | TABLEWARE、Tag、Threshold 毛巾等系列未被拆开 |
| 保存 PC、195 几何/atlas/config、8 源图、GT 网格的存在性及既有哈希 | 54 个物体全部通过 | 本次使用的资产与冻结记录一致 |
| 原始点云存在性 | 54/54 | 可复现共同归一化，不需独立居中 GT |
| 原纹理尺寸 | 54/54 为 4096×4096 | 可直接原生渲染 1024 监督；仍不保证每一块局部纹理都含同等细节 |
| 跨 split 两两比较 | 729 对 | 包含 train–validation、train–test、validation–test |
| 相同输入 PC、相同原纹理文件、相同归一化原网格顶点指纹 | 跨 split 均为 0 对 | 未发现直接资产复制 |
| 名称、几何与图像筛查 | 1 对满足候选规则；额外检查综合前 20 对 | 低距离只是筛查信号，不直接判泄漏 |
| 54 对象总览及 20 对候选接触图目视检查 | 未见明显同一实例复制 | 可以继续当前 P1，不调整划分 |

自动检查约 33 秒完成，使用 CPU。几何距离采用保存的共同归一化点云，固定每物体 1024 查询点，对另一物体全部 30k 点做双向最近距离均值；不执行 ICP。图像指纹为 63-bit DCT pHash，比较原贴图与 5 张商品缩略图。名称使用去除数字/通用连接词后的 token Jaccard。

候选规则为：精确资产匹配，或几何距离 <0.02 且缩略图最小 pHash 距离 ≤12/63，或名称 Jaccard ≥0.45。额外目视检查综合距离前 20 对和几何最近 5 对。这些门槛用于发现可疑对象，不是实验效果阈值，也不是已校准的重复分类器。

## 主要发现与剩余风险

**折叠织物相似，是类别迁移，不是已确认的重复实例。** 最接近的一对是 train 的 `Tag_Dishtowel_Waffle_Gray_Checks_18_x_26` 与 validation 的 `Threshold_Textured_Damask_Bath_Towel_Pink`：几何距离 0.0164、缩略图 pHash 4/63，但原纹理 pHash 28/63。接触图显示灰黑格纹与粉色提花，纹理、折叠边缘不同。因此保留原划分；该验证结果应解释为跨实例的织物恢复，不能宣称完全未见过织物类别。严重度：中；视觉判断置信度：中。

**碗、杯等形状相近会触发低几何/照片距离。** 白色谷物碗与蓝色宠物碗、素色杯与条纹外壁烤碗的轮廓相近，但器型细节与外观不同。接触图可区分这些实例。严重度：低；当前未发现需要移动对象的身份冲突。

**训练分布不均衡，且 full54 有历史开发使用。** 白瓷器和折叠织物在训练中占比较高；本轮 4 个 pilot validation 只能作为快速开发验证，正式 checkpoint 选择与论文泛化结论仍需遵循完整验证协议及新增独立物体。严重度：中至高，属于结论范围限制，不是本次可用哈希排除的风险。

本审计没有时间序列，因而不进行趋势/时效异常分析。文件哈希冻结了本轮输入，但不能证明过去没有开发反馈。pHash 与固定方向几何距离也不能排除旋转、重新扫描、重做贴图后的所有近重复；若后续取得资产 ID 或更广的外部数据，可补充身份审核。

## P1 数据落实

P1 数据目录：`datasets/surface_detail_v1_p1`。几何、2048 atlas 与 8 张 256 源图沿用 P0 约定；渲染原生 1024，视角为 0/4/9/14/2/5。

- train 对象的 0/4/9/14 标签位于 `labels_train`。
- train 对象的 2/5 标签位于 `labels_eval`。
- validation 对象的全部标签位于 `labels_eval`。
- 输入、几何映射和标签分开存储；test 标签导出被脚本阻止。
- 四个 P0 训练物体可以按文件硬链接复用，P1 使用独立 manifest 记录源路径和指纹，不改 P0 文件。

预计总缓存约 51GB；复用四物体后新增约 46GB。导出器还需汇总每视角可靠区域覆盖率；低于 50% 的视图保留记录并标记拒绝，不能静默成为训练样本。

## 导出后的几何关系 QA：本轮实际使用 33 个训练对象

**P1 缓存已经完成：36 train +4 pilot validation，共 40 个对象、240 个视图、约 51GB；实际可用于至少两相机监督的训练对象为 33 个。** 四个 P0 对象按文件硬链接复用，新增磁盘占用约 46GB。GPU 导出墙钟 246.5 秒，其中包含一次主动暂停；全量 CPU QA 59.4 秒。

新增的关系检查发现：**文件与冻结哈希一致，并不意味着物体名称与重建几何匹配。** 这不改变前述“未发现跨 split 复制”的结论，但会改变本轮可接受的监督集合。

| 物体 | 可靠训练相机 | 发现 | 本轮处理 |
|---|---|---|---|
| TABLEWARE_SET | 0/4 | 195 几何与 `TABLEWARE_SET_5ww1UFLuCJG` 文件 SHA256 完全相同，但原 PC/GT 是不同餐具摆放；可靠前景近 0 | 排除训练监督 |
| TWISTED_PUZZLE | 0/4 | 195 几何与 `TWISTED_PUZZLE_twb4AyFtu8Q` 文件 SHA256 完全相同；原 GT 是拼合状态，195 却是散开状态 | 排除训练监督 |
| Smith_Hawken 编织分格篮 | 1/4，仅视角 14 | 原细编织几何被重建为平滑表面，多数视图不满足深度/法线对应 | 至少两相机训练规则下排除 |
| Target_Basket_Medium | 3/4 | 训练视角 0 可靠区 49.3%，评估视角 2 为 48.2% | 保留对象，拒绝这两个视角的可靠区监督 |

所有原数据与 195 缓存保持不变；未改 split，也未因为模型效果选择样本。33 个训练对象的有效性来自预先规定的几何对应阈值和至少两个合格监督相机要求。4 个 pilot validation 的全部 24 视图都合格。

两组错误几何复用已追溯到 `scripts/run_point_anchored_stack.py:82`：通过 `list(SYNC_ROOT.glob(f"{name}_*"))[0]` 选择源缓存，会把基础名称匹配到带后缀的变体。当前目录的首个匹配项恰好分别是上述两个变体，与哈希相同和视觉错配一致。该历史问题应单独修复、重建和重新评估，不能在本轮悄悄替换已冻结的基线资产。严重度：高；证据置信度：高。

- [几何错配图](surface_detail_split_audit_v1/geometry_alignment_failures.jpg)
- [几何 QA、排除列表、19 个拒绝视图与证据 JSON](surface_detail_split_audit_v1/p1_geometry_alignment_audit.json)
- `datasets/surface_detail_v1_p1/cache_qa.json`：40 个物体的输入哈希、560 个张量文件 SHA256、240 视图恒等误差和标签角色。
- `datasets/surface_detail_v1_p1/eligible_training_objects.json`：最终 `train` 33 个、`excluded` 3 个及 `validation` 4 个名单，带完整 QA 的 SHA256。

缓存校验结果：240 个视图恒等渲染最大误差均为 0；未发现非有限值、源哈希变化或标签目录角色错误。训练对象的 144 张标签位于 `labels_train`，其余 96 张位于 `labels_eval`；19/240 个视图被可靠区规则拒绝并保留审计记录。拒绝区域仍保留原 GT 和全图，不能据此裁掉最终展示或全图指标中的失败。
