# AnchorTex

基于 PointDreamer 的彩色点云纹理重建研究。当前方法：PointDreamer 初始纹理 → UV Restormer 残差恢复 → 输入点颜色投影 → 有界 NKSR 几何细化。

实验已按要求收束，保留现有结果供查看；不自动启动训练或补跑。使用已完成的两个种子 417、418，419 的中断恢复文件保留但不计入统计。

## 项目结构

| 目录 | 用途 |
|---|---|
| `models/restormer.py` | 当前纹理模型和 Restormer 共享骨干 |
| `losses.py` | 训练损失 |
| `data/` | 数据下载、划分、模型输入和训练目标 |
| `train.py` | UV 模型训练入口 |
| `test.py` | 加载训练权重，生成恢复纹理和带纹理网格 |
| `inference/` | 基线重建和几何细化入口 |
| `evaluation/` | 指标实现、评估入口与对比图 |
| `utils/` | 文件工具、几何计算和点颜色投影 |
| `baselines/` | PointDreamer、SPR、NKSR 基线实现，各方法一个子目录 |
| `models/` | Restormer、POCO、DDNM 等网络组件 |
| `docs/` | 目录说明、研究记录与上游说明 |

脚本用途与调用入口见 [代码索引](docs/CODE.md)。PointDreamer 原安装与使用说明见 [上游文档](docs/reference/PointDreamer.md)。

## 现有结果

数据盘根目录：`/media/data2/liyh/AnchorTex/runtime`。查看其 `README.md` 了解数据、权重、结果及日志的位置。

- GSO：173 个训练对象，9 个开发对象，16 个独立验证对象已有结果。
- 16 对象联合方案：PSNR 30.017543、SSIM 0.951245、LPIPS 0.049440、FID 40.595287；PointDreamer 为 29.332690、0.945320、0.065185、58.169318。这是验证结果，不是最终测试结论。
- GSO 最终 64 对象：34 个基线完成、1 个部分完成；无候选方法最终分数。
- ShapeNet motorbike：73 个官方资产已准备，尚未推理；OmniObject3D 未跑。

[16 对象对比图](/media/data2/liyh/AnchorTex/runtime/runs/independent_validation_uv_input_frame_expanded_refined_geometry_v1/comparison_view001.png) · [钟表/杯子/包纹理对比](/media/data2/liyh/AnchorTex/runtime/runs/uv_input_frame_expanded_holdouts_v1/expansion_probe_comparison_view001.png)

整理记录见 [目录维护说明](docs/LAYOUT.md)。历史研究记录保留在 [研究状态](docs/RESEARCH_STATUS.md) 和 [历史笔记](docs/history/ANCHORTEX_RESEARCH_NOTES.md)，其中旧命令和绝对路径不作为当前操作入口。

## 用已有模型生成结果

在 `anchortex` 环境中，使用已完成的 16 对象 PointDreamer 验证结果：

```bash
RUNS=/media/data2/liyh/AnchorTex/runtime/runs
python test.py \
  --training "$RUNS/uv_input_frame_expanded_restoration_v1" \
  --validation-baseline "$RUNS/independent_validation_baseline_v1" \
  --out "$RUNS/test_uv"
```

`test.py` 加载训练目录中的 `best.pt`，生成 `30k/<物体名>/uv_restored/models/` 和 `uv_projected/models/` 下的 OBJ、MTL、PNG；后者经过输入点颜色投影。输入是已完成的 PointDreamer 结果，几何细化另用 `inference/geometry.py`。这里的 test 指模型推理；默认跑 validation 划分，不会自动启动最终 64 对象测试。
