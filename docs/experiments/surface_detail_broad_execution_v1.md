# 跨物体网络实验执行记录 v1

状态：本轮全部自动实验与审计已完成。最终结论、三seed统计与完整模型见[最终结果](surface_detail_broad_results_v1.md)。下文保留执行细节及当时的阶段记录。

运行根：[broad_architecture_v1](../../output/12_surface_detail_v1/broad_architecture_v1/)。研究设计见[方案](surface_detail_broad_architecture_plan_v1.md)，所有正式配置以运行根 provenance 快照为准。

## 已落实的范围

- 33 个训练对象、完整 9 个验证对象；test 未进入本轮评价。
- 缓存共 42 对象、588 个张量，全部哈希核查通过；原37对象复用缓存未改变。
- 9val 的身份、几何/UV及来源图链一致。52/54相机通过原有几何QA；Spritz的view4/view5分别仅42.35%/45.27%可靠覆盖。保留物体和全部六图，主指标仅对合格相机做对象内均值，再对九物体等权平均。
- 已冻结54个输入选区、纹理/几何标签、数值平局与退化提示规则。数值胜负不代表肉眼偏好。
- [全部九物体基准总览](../../output/12_surface_detail_v1/broad_architecture_v1/protocol/input_195/overview.png)、[基准细节](../../output/12_surface_detail_v1/broad_architecture_v1/protocol/input_195/details.png)不含新模型输出。

## 四组与公平性

| 组别 | 融合 | 骨干 | 参数量 | Conv2d MACs / 两个256patch、四源 |
|---|---|---|---:|---:|
| M0 | 原统计融合 | 原U-Net | 6,247,107 | 106.024G |
| MQ | 质量权重融合 | 原U-Net | 6,248,964 | 106.980G |
| MB | 原统计融合 | NAFNet适配 | 6,330,115 | 40.154G |
| MQB | 质量权重融合 | NAFNet适配 | 6,331,972 | 41.110G |

NAF参数约多1.33%，卷积计算量明显较低；这里匹配输入、曝光和近似容量，不宣称等算力。MAC未包含归一化、元素运算、损失及渲染。质量评分器只有1,857个新增参数。四组均从头训练，未引入外部预训练恢复权重；LPIPS评价/监督所用VGG与旧协议相同。

三种子20260906/20260907/20260908的初始状态已生成；同骨干公共层逐张量相同，四组来源编码相同，MQ/MQB评分器相同。旧checkpoint严格加载和M0非零输出逐bit等价已通过；Q零分数等价、无源/单源、不可见源隔离及梯度、来源置换、CPU BF16均通过。证据见运行根qa/architecture_cpu.json和qa/initialization.json。

## 执行次序

1. 四组各120步GPU预检，使用完整33对象缓存预热，统计后100步；这些权重不用于正式效果表。
2. 四组各33k从相同已冻结初始化开始，在16.5k/33k固定快照评价全部9val；33k额外评价全部33训练对象并单列诊断。验证对象使用原生1024的实际OBJ渲染、标准OBJ独立Blender导入和真实24帧转台。
3. 仅根据预定33k验证排名，M0及候选前两组匹配追加到66k；保留33k元数据和完整连续采样日志。晋级是预算分配，不是方法验收。
4. 按方案执行另外两个种子的确认比较，最终查看多种子分布、视觉和忠实度；后续新对象集和正式论文基线另列，不把当前历史54对象数据说成纯外部测试。

普通岛内锐化固定沿用旧四val已选的amount=1、sigma=1，不在新数据上重新搜参。输入-only推理须禁用GT/label访问，并与正式输出纹理哈希一致。模型查看使用viewer_models，不能直接使用legacy models。

过程记录为运行根execution.json、logs/、各组training/train_log.jsonl。训练、诊断、验证和查看器检查分别保留；完成后本页补充实测结果与全部模型入口。

## 后续执行已接入

独立完整执行器 `scripts/complete_surface_detail_broad.py` 已启动，状态见运行根 `completion_pipeline/status.json`；等待当前四组初筛及CPU视觉检查完成，再串行执行全九对象纯输入审计、33k模型包、预定晋级、66k续训、第二/第三种子确认、最终数据复查和模型包。任何检查失败会停止依赖阶段并保留错误日志，不自动重试覆盖。后处理工具源码也已存档并冻结。

真实M0的16.5k快照已通过CPU状态检查：AdamW全部53项计数为16,500；续训命令、调度前缀、RNG恢复和下游30条命令接口也经独立检查。这里只证明已有状态和接口，实际GPU续训仍须等待33k完成后运行。

可查看 `qa/artifact_continuation_cpu_checks.json`、`qa/surface_detail_resume_review_cpu.json`、`qa/completion_cli_review.json`。单次执行器不支持直接重复整个续训阶段；失败后需要根据已有日志显式恢复。

## M0阶段结果：其余三组尚未完成

原融合/U-Net在33k已完成33训练对象诊断与9验证对象评价；先报告如下，不能用于四组排名或方法验收。

| 对象范围/阶段 | 输入195 LPIPS | M0 LPIPS | 相对输入改善 |
|---|---:|---:|---:|
| 9val / 16.5k | 0.107810 | 0.109234 | -1.32% |
| 9val / 33k | 0.107810 | 0.107649 | +0.15% |
| 33train诊断 / 33k | 0.087142 | 0.085885 | +1.44% |

固定锐化9val LPIPS为0.107291（+0.48%），MAE略有恶化；M0 33k的9val MAE为0.022111，输入为0.021813（恶化1.37%）。训练内诊断和validation口径分开，不把训练收益当跨物体泛化。

已目视检查M0 16.5k全九物体view5总览及保温包实际OBJ渲染。蓝色保温包出现更明显的斑驳/条纹，独立Blender标准OBJ也可见；其点云颜色MAE由输入0.017519变为0.027072，33k暂降至0.023737，仍劣于输入。其余物体大多接近输入，尚未见广泛清晰度提升。正式四组结果仍待MQ/MB/MQB；当前不据此更改网络、训练预算或选择规则。

[中期九物体总览](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_016500/overview.png) · [中期完整表](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_016500/README.md)。

首批可查看文件：[M0与输入的九物体模型包（18模型，85.4 MiB）](../../output/12_surface_detail_v1/broad_architecture_v1/cloudcompare_M0_interim_033000.zip) · [模型目录说明](../../output/12_surface_detail_v1/broad_architecture_v1/cloudcompare_M0_interim_033000/README.md) · [33k实际渲染总览](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_033000/overview.png) · [33k细节](../../output/12_surface_detail_v1/broad_architecture_v1/summary/step_033000/details.png)。这是只含已完成M0的阶段包，不能当作完整四组对比；M0全部九模型已通过标准OBJ的Blender导入与24帧转台，独立全九对象纯输入复算安排在四组初筛结束后执行。

补充后验采样诊断（不参与排名）：[采样审计](../../output/12_surface_detail_v1/broad_architecture_v1/analysis_sampling_33000/README.md)。33对象均有1000次更新/2000个patch槽曝光，全部可配对anchor已使用；42.84%的更新改选监督相机，相机0实际占47.95%。这说明候选ID没有普遍漏抽，但不能证明整片复杂表面覆盖充分，也不能直接证明视角偏斜导致效果弱。所有四组继续使用冻结规则。
