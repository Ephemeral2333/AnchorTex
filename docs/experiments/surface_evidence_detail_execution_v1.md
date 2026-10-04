# 表面证据与频段恢复：执行记录 v1

记录时间：2026-09-07T17:20:51+08:00。

## 当前状态

本轮已于2026-09-07 19:53:07全部完成。L/F/E各33k、两快照评价、模型渲染与63模型包均已生成；最终数字与实际视觉复核已完成，未达到预期视觉改善目标。[正式结果与交付](surface_evidence_detail_results_v1.md)。下文中途进度为历史记录，最终结论以该结果文件为准。

- [训练前计划](surface_evidence_detail_plan_v1.md)
- [实验根目录](../../output/13_surface_evidence_detail_v1/README.md)
- [实际执行状态](../../output/13_surface_evidence_detail_v1/execution.json)
- [冻结配置](../../output/13_surface_evidence_detail_v1/protocol.json)
- [旧广度实验结论](surface_detail_broad_results_v1.md)

## 固定执行内容

| 组别 | 改动 | 正式更新数 |
|---|---|---:|
| L | 原生 chart 高频监督 | 33,000 |
| F | L + 频段及色度残差约束 | 33,000 |
| E | F + 输入表面证据调制 | 33,000 |

三组沿用同一旧 MB 未训练初始化、33train/9val、对象与 patch/相机采样；参数量均为 6,330,115。两份预定快照为 16,500/33,000；每份评价全部 9 验证物体，最终快照另列 33 训练物体诊断。总新增预算 99,000 更新，不自动追加 66k 或更多 seed。

旧 M0/MQ/MB 和固定锐化保留为参照。本轮输出写入独立目录，不修改旧实验产物。此前 CPU 接线夹具复用过历史权重，仅说明工具可运行，不计为新组结果；GPU 120 步运行检查也不计入方法效果比较。

## 最终交付与判读

每组完成后生成全部对象固定视角、原生 ROI、标准 OBJ 检查与对照页。全部完成后生成 63 模型 CloudCompare 包（9 对象 × 输入及 6 个新旧方法）。以跨物体实际可见改善为核心，同时报告主指标、原生细节、颜色/点误差与失败例。单 seed 开发验证不作为独立测试或最终论文泛化证明。

过程状态以 execution.json 为准；后续在本文件记录实际启动、异常恢复及结果，不改训练前冻结计划。

## 已完成的真实 GPU 运行检查

E 模式完成 120 次更新，全部日志数值有限，高频有效像素及证据门控均产生实际信号。120 次对象/patch/相机采样与旧 MB 对应前缀完全一致。9 个验证对象、52 个合格评价相机及全部 54 张展示视图保持既有口径；纯输入推理与评价导出的 72 个文件逐项 SHA256 一致。Squirrel 和 Spritz 两个标准 OBJ 在 Blender 中真实导入及渲染通过，未进行 CloudCompare GUI 实测。

- [运行检查](../../output/13_surface_evidence_detail_v1/qa/smoke/qa.json)
- [训练信号](../../output/13_surface_evidence_detail_v1/qa/smoke/training_signal_check.json)
- [标准 OBJ 导入报告](../../output/13_surface_evidence_detail_v1/qa/smoke/viewer_qa/blender_qa.json)
- [正式调度日志](../../output/13_surface_evidence_detail_v1/logs/formal_runner.log)
- [L 组训练日志](../../output/13_surface_evidence_detail_v1/logs/train_L.log)

正式调度器使用独立后台进程，会依次完成训练、两份快照评价、模型渲染与结果整理。失败时保留日志并停止，不静默重跑或覆盖快照；后续恢复需依据实际失败阶段继续。

启动复核（2026-09-07T17:29:50+08:00）：正式 L 组已实际更新至 1653 步，已写日志中的数值全部有限。该进度仅为本次复核时刻，后续实时进度见训练日志。

## 中途结果复核（全组尚未完成）

按 9val、52 个合格相机、对象等权复算，LPIPS 越低越好：

| 组/快照 | LPIPS | 相对195输入 | 相对同快照旧MB |
|---|---:|---:|---:|
| L 16.5k | 0.106692 | 改善1.04% | 改善0.12% |
| F 16.5k | 0.106239 | 改善1.46% | 改善0.54% |
| L 33k | 0.109122 | 变差1.22% | 变差3.51% |

L 在延长训练后出现验证回退；此时 F33k 与 E 的完整结果尚未齐备，不作最终机制判断。尚未完成全组视觉复核，以上为数值事实，不代表肉眼偏好。

[当前33k对照页（目前新组仅L）](../../output/13_surface_evidence_detail_v1/summary/step_033000/README.md) · [当前16.5k对照页（新组L/F）](../../output/13_surface_evidence_detail_v1/summary/step_016500/README.md)
