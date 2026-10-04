# 第二轮实验结果与证据索引

> 2026-09-07最新：预训练PiSA × 原始点约束全九对象2×2已跑完，27个新模型与45模型对照包已生成。局部更锐，但整体尚无稳定视觉改善；见[本轮结果与模型](pretrained_surface_refine_results_v1.md)。

> 2026-09-07最新：表面证据L/F/E三组33k正式迭代及63模型包已全部完成；当前配置未达视觉改善目标。见[完整结果](surface_evidence_detail_results_v1.md)。


> **最新：广度实验已全部完成（2026-09-07）。** 33对象训练、9对象验证，四组33k初筛与三组66k三seed确认均完成。MQ只有小幅收益，当前NAF适配出现训练／验证分化，尚未达到明显视觉改善。见[最终结果与模型](surface_detail_broad_results_v1.md)。

> **后续进展：四物体共享8k拟合诊断已完成。** 宏平均LPIPS改善27.93%，可见收益主要在红毛巾与寿司帘，时钟和茶壶仍弱；标准OBJ导出已正式接入并单独通过Blender检查。最新结果与模型见[第三轮报告](surface_detail_four_object_fit_results_v1.md)。以下保留第二轮的历史结果与结论。

> **查看器兼容性勘误（2026-09-06）：旧 CloudCompare 模型包的 UV 方向错误，已弃用。** 用户提供的时钟纹理错位在 Blender 标准 OBJ 导入中得到复现；将导出副本的 `vt` 中 `v` 改为 `1-v` 后，映射恢复正确。此前报告的 **216 个视角 QA 仅证明 legacy Kaolin 约定下缓存采样与重读 OBJ 渲染一致**，两条路径共享隐式 UV 翻转，不能称为标准 OBJ / CloudCompare 的独立验证。下列数值保留为原诊断协议结果，不能自动当作原导出文件在标准查看器中的视觉质量证明。详见 [UV 导出勘误与证据](surface_detail_viewer_uv_fix_v1.md)，查看模型请使用 [修正包](../../output/12_surface_detail_v1/cloudcompare_models_v2_fixed_uv/README.md)。

日期：2026-09-06。状态：P0 S/J/O/G、六组普通锐化、四组共享模型、216个 legacy Kaolin 网格视角一致性复核、纯输入GT访问审计及训练对象拟合诊断均已完成。正式P1/P2与历史full54修复重评仍未执行。

## 已完成的关键结果

**联合融合训练有训练内收益，但增加一致性损失、扩大覆盖不自动带来更好的画面。**

- [S/J/O/G完整报告](../../output/12_surface_detail_v1/p0_joint_v1/summary/README.md)、[独立/联合细节图](../../output/12_surface_detail_v1/p0_joint_v1/summary/joint_vs_independent_details.png)、[未训练相机图](../../output/12_surface_detail_v1/p0_joint_v1/summary/heldout_details.png)。
- S与J使用相同2patch/step、2,000updates、初始化和实际相机采样；J相对S四物体LPIPS方向均改善，均值差-0.00455。
- O在J上加重叠一致性，只在时钟改善；不能把O包装为普遍最优组件。
- G固定J权重，只改变输入几何选区。覆盖提高，但四物体总体LPIPS没有优于J；这只否定当前固定权重推理策略的收益，不否定所有几何选区方法。
- S/J/O/G仍为每个物体用自身GT训练的诊断。O的时钟、各组的寿司帘通过30%训练颜色误差门槛，毛巾和茶壶未通过；P0未整体验收。
- [普通岛内锐化](surface_detail_unsharp_results_v1.md)在四validation上从六组中选一个全局参数，平均diagnostic LPIPS改善2.12%，视觉变化较小。其选择使用同一validation，不能视作最终test结果。

## 数据问题与代码修复

[近重复及数据划分审计](surface_detail_split_audit_v1.md)未发现跨split明显同一实例复制；原36/9/9清单保持。

[历史几何错配审计](surface_detail_legacy_geometry_mismatch.md)确认185/193/195的两例对象前缀匹配错误：基名TABLEWARE_SET、TWISTED_PUZZLE使用了其他变体的几何、UV和八张源图，而PC仍是正确对象。入口已修复并通过9项回归、真实54源精确解析检查；历史缓存和数字保留，尚未重建重评。

**旧full54数字包含这两例身份错配，不能继续作为已清理的full54结果引用。** 52个身份一致对象不等于54对象全部几何正确；旧185/195同样受影响也不保证误差抵消。

P1缓存共40对象、240视图，恒等采样检查最大误差0，560个张量文件已指纹。按至少两个可靠训练相机的规则排除上述两对象及一个几何过于平滑的篮子，实际训练33对象；4个独立validation对象保留，9个test未进入训练或本轮效果评价。

## 共享模型探索

运行根：`output/12_surface_detail_v1/shared_pilot_v1/`。预登记见[执行规范](surface_detail_next_execution_v1.md)。

四组均为33对象共享一个网络、2,000updates、最终checkpoint、不对validation微调：atlas-only、single、multi、multi+point。额外对同一最终point checkpoint评估四个训练对象，用于分辨欠拟合与新物体迁移困难，不加入独立validation主表。

这轮共享探索在新结果产生前明确登记为有限预算诊断；它不意味着正式P1准入通过，更不是正式P2或论文最终测试。旧P0的可见细节恢复不能替代本轮独立物体结果。

**共享模型尚未达到新物体明显细节改善的目标。** [完整共享结果](../../output/12_surface_detail_v1/shared_pilot_v1/summary/README.md)、[独立验证细节图](../../output/12_surface_detail_v1/shared_pilot_v1/summary/details.png)、[全部方法同框对照](../../output/12_surface_detail_v1/shared_pilot_v1/summary/all_methods_details.png)。

| 方法 | 四validation平均诊断LPIPS | 相对195改善 |
|---|---:|---:|
| 195 | 0.122508 | — |
| atlas-only | 0.121969 | 0.44% |
| single | 0.122389 | 0.10% |
| multi | 0.121834 | 0.55% |
| multi+point | 0.121233 | 1.04% |
| 普通锐化（validation选参） | 0.119916 | 2.12% |

所有学习组均未达到5%的pilot感知改善目标。点约束相对multi有小幅指标增益，但不足以确认它带来可见恢复或有效防止结构错误。

[同一最终checkpoint的训练对象诊断](surface_detail_shared_training_diagnostic_v1.md)显示：原P0四个训练对象六视角LPIPS改善也仅0.212%，监督相机单独为0.276%。每训练对象只获得60–64次更新、120–128个patch；训练内尚未明显拟合，不能简单归因为新物体泛化失败。不同cohort难度不同，不比较绝对误差高低作为泛化证据。

[输入通道审计](surface_detail_condition_ranges_v1.md)对33train+4validation抽样，未见非有限值、量纲异常或mask关系违规。density有87.43%参考有效像素饱和为1，区分度有限，但尚不能据此解释本轮结果。

共享point四validation的纯输入审计为0次GT/label读取，四份输出纹理与正式结果逐文件SHA一致。S/J/O/G共96视角、共享四组96视角、选中锐化24视角的真实OBJ重读渲染与缓存采样一致性检查全部通过，最大差不超过2.384×10⁻⁷。它们共同使用 legacy Kaolin UV 约定，未独立验证标准 OBJ 查看器，见本文前置勘误。

## 解释范围

所有上述LPIPS为共同可靠前景/crop的VGG诊断协议，不与官方full54全图表混合。主要图片为原生1024真实OBJ渲染，ROI由输入195/几何固定；训练、验证、同物体新相机的角色明确分开。尚无正式seam指标、盲测、多个随机种子或完整A1/A2消融，不据此确认H1/H2/H3的论文贡献。

## 本轮后的决策

保留联合融合训练作为后续基础配置；重叠一致性与几何选区不作为已证实普遍有效的组件。当前不把完整网络包装为已经成立的论文贡献，也不启动正式P2。下一项有意义的研究工作是共享训练的拟合/预算诊断：在训练数据与采样固定的条件下检查更充分训练是否能先恢复训练对象细节，再按匹配预算比较关键方法；只有取得对应证据后才讨论泛化改进。历史两例错配需另建修复版本重评。

工程收尾已修复study主入口的`--inference-only`标签隔离与单物体运行元数据覆盖，并为复现runner自动保存不可覆盖的源码快照。上述变更发生在本轮训练结束后，训练方程未改变；本轮实际执行代码以各结果目录的provenance快照为准。

主入口回归也已通过：[CLI纯输入审计](../../output/12_surface_detail_v1/pure_input_audit_v1/study_cli_J_clock_v2/audit.json)确认0次禁止标签读取、纹理与原J结果逐像素一致、训练元数据保留、选区源码指纹保存，`evaluation_labels_loaded=false`。
