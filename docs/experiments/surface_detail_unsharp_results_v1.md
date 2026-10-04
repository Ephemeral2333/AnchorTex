# 普通岛内锐化对照：P1 四对象验证结果

日期：2026-09-06。状态：六组参数已实际评估，选中组的静态 OBJ 已重新读取并渲染核验。

**一个全局参数组 amount=1、Gaussian sigma=1 atlas texel，使四对象平均 diagnostic LPIPS 从 0.122508 降至 0.119916，改善约 2.12%。** 四对象方向均改善，但颜色 MAE 略升、PSNR 略降。固定局部图中变化较小，毛巾提花和包面的蜂窝纹理仍然缺失，不能写成已恢复真实细节或已达到明显视觉提升。

参数在同四个 validation 对象上选出，因此选中组数值带有选择偏差；不属于独立 test 结果。全部六组候选都保留。

## 方法和比较条件

- 输入为冻结的 195 atlas，统一 2048²；原几何、UV、八张源图均未修改。
- 按 `face_uvs_idx` 中共享 UV 边的三角形连通分量定义 UV 岛；仅共享顶点不合并。
- `atlas.face_id` 将有效 texel 归属到 UV 岛；每岛单独进行 mask 归一化 Gaussian 模糊，sigma 以 2048 atlas 的 texel 为单位，truncate=3。
- `T = clip(T0 + amount × (T0 − blur_island(T0)), 0, 1)`。其他岛和岛外背景不进入模糊权重，岛外像素原值不变。
- 四对象固定为 Threshold 粉提花毛巾、Squirrel、Ecoforms cup、Embark cooler；统一评价 0/4/9/14/2/5 六视角。
- 调用与学习方法相同的 `study.evaluate_one`。先从纯输入生成并保存静态 atlas，再读取 `labels_eval` 评价。
- 报告的 LPIPS 是相同512渲染下、可靠前景 mask 及最多256px crop 的诊断指标，不等同于官方全图 LPIPS。聚合先对每物体六视图等权，再对四物体等权。

## 六组全局候选

B1 基准平均 diagnostic LPIPS：0.122508。

| amount | sigma / atlas texels | 四对象平均 diagnostic LPIPS↓ | 相对 B1 改善 |
|---:|---:|---:|---:|
| 0.25 | 0.5 | 0.122336 | 0.140% |
| 0.25 | 1 | 0.121791 | 0.585% |
| 0.5 | 0.5 | 0.122167 | 0.278% |
| 0.5 | 1 | 0.121122 | 1.131% |
| 1 | 0.5 | 0.121831 | 0.553% |
| 1 | 1 | 0.119916 | 2.115% |

选择规则预先固定为四对象平均 LPIPS 最小；完全相同时选较小 amount、再选较小 sigma。不逐物体选择不同参数。

## 选中组逐物体结果

| validation 物体 | diagnostic LPIPS↓ | PSNR 变化 | MAE 变化 |
|---|---:|---:|---:|
| Threshold_Textured_Damask_Bath_Towel_Pink | 0.073588 → 0.071660 | -0.058 dB | +0.000036 |
| Squirrel | 0.073512 → 0.072024 | -0.068 dB | +0.000126 |
| Ecoforms_Cup_B4_SAN | 0.184261 → 0.179718 | -0.107 dB | +0.000140 |
| Embark_Lunch_Cooler_Blue | 0.158670 → 0.156263 | -0.034 dB | +0.000066 |

输入点处的近邻 texel 颜色误差均略降；这只是现有点约束诊断，不替代 seam 指标或字符忠实度检查。该对照没有达到预定 5% LPIPS 目标，也没有完成正式 P1 的全部泛化和人评门槛。

## 实际核验和产物

CPU 合成检查验证了：常量岛不变（最大误差 5.96e-8）、相邻不同岛颜色隔离、岛外逐值不变、只共享一个 UV 顶点不合并，以及局部 bbox 算法与全图 mask Gaussian 一致（误差 0）。四个真实 atlas 有 35、119、18、163 个岛，CPU 单物体过滤约 0.2 秒。

选中组的 4×6 个视图均从保存的 OBJ/PNG 重新读取，并使用项目既有网格 renderer 渲染。相对于缓存采样，最大 RGB 误差为 2.384e-7；四个 OBJ 的字节哈希均与冻结几何相同。这个检查证明静态纹理导出和渲染方向一致，不证明视觉目标已经达成。

- 参数、全部候选与数值：`output/12_surface_detail_v1/p1_unsharp_validation/selection.json`
- 24 套候选物体的 OBJ/PNG/逐视图指标：该目录下各 `amount_*_radius_*` 子目录。
- 独立渲染总表：`external_renderer_summary.json`。
- 固定 view9、基准选区的局部对照：`selected_detail_comparison.jpg`；选中组每物体还保留全部六视角的 full/detail comparison。
- 执行脚本：`scripts/evaluate_surface_detail_unsharp.py`。

本轮评价与主训练在同一张 RTX5090 上并行执行，GPU 峰值分配约 0.678GiB，评价墙钟158秒。并行背景已存入 `resource_context.json`，这些时间仅作为资源记录，不用于方法速度比较。

## 纯输入推理补充核验

独立入口 `scripts/infer_surface_detail_study.py` 已在 J/Clock 最终2000-step checkpoint 上实际运行。启用 Python 文件访问 guard，禁止 `labels_train`、`labels_eval` 和原始 GT 网格根目录；禁止路径读取次数为0，导出的纹理 PNG SHA256 与完整 study 原输出完全一致。证据位于 `output/12_surface_detail_v1/pure_input_audit_v1/J_clock/{no_label_audit,equivalence_qa}.json`。

共享 point 最终2000-step checkpoint 也已在四个 validation 物体上完成同类真实运行：禁止路径读取次数为0，33次 tensor 读取仅来自 checkpoint、input 和 geometry_cache；四个导出 PNG 的 SHA256 均与完整 study 原输出完全一致。证据位于 `output/12_surface_detail_v1/pure_input_audit_v1/shared_point_validation/{no_label_audit,equivalence_qa}.json`。该 guard 覆盖 Python 文件打开及 torch.load 调用，是运行时访问审计，不声称是操作系统级文件隔离。
