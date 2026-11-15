# 研究重启记录 · 2026-11-15

当前分支为 `main`。以原版 PointDreamer `6fa8552e72b65f17060df617bcef40752bc49064` 为起点，归档旧创新路线。通过新提交记录回归，不删除旧提交历史。

## 当前保留

- 原版点云投影、独立 DDNM 补图、NBF 回投、纹理优化及 POCO 几何重建。`demo.py`、`pointdreamer/ours_utils.py`、`pointdreamer/unproject.py`、DDNM 推理和扩散核心、POCO 生成入口与上述上游版本逐字节一致。
- Kaolin 0.18 材质分配接口兼容；渲染和点云采样使用导入后的图像 UV，避免再次翻转 V。渲染函数仍支持显式 `texture_flip_v=True`。这些是运行环境及评测修正，不是算法创新。
- 数据脚本的直接启动路径修正。五份上游配置的结果统一写入 `output/experiments/baseline/<配置名>/`，算法参数保持上游设置。
- 原始 54 份 GSO 点云、网格、正确方向的 `rendered_imgs_vflip_false` 参考图、预训练权重、现有 Python 环境。原版独立工作区 `/home/liyh/code/PointDreamer-Original` 保持原样。

## 已归档

Surface-Gather、PA-Gather、Sync-DDNM、后续外观学习及其他试验代码、配置、日志、模型、指标、可视化和派生数据均从活动目录移出。归档是停止维护这些路线，不代表所有模块已被证明无效：历史 PA 内部对照的改善记录保留；最近一次全量复跑由用户中止，不能将未完成结果写成完整结论。

统一位置：`output/archive/restart_20261115/`，实际位于 `/media/data2/liyh/PointDreamer/output/archive/restart_20261115/`。

| 内容 | 归档入口 |
| --- | --- |
| 归档目录说明 | `README.md` |
| 切换前全部项目源码与文档，包括 Git 忽略的研究记录 | `code_workspace.tar.gz`、`code_manifest.json` |
| Git 离线历史 | `repository.bundle` |
| 旧实验结果 | `output/experiments/` 及 `output/` 内其他原始目录 |
| 派生训练数据、错误方向旧渲染缓存 | `datasets/` |
| 迁移路径、文件校验、原始链接目标 | `moves.json`、`manifests/` |
| 本次整理及检查记录 | `archive.json`、`workspace_cleanup.json`、`renderer_probe.json` |

源码压缩包已逐文件校验，Git bundle 已校验；17 项数据迁移已核对，同盘使用移动，跨盘文件使用 SHA256 校验。原来已有的 `output/archive/` 其他归档保持原样。

## 找回旧代码

- 完整保留停止复跑时的修改：`codex/archive-before-restart-20261115`，提交 `3a027d40ff94c7d2460c6614090f1c1cb819e329`。
- 原 `main`：`codex/archive-main-before-restart-20261115`，提交 `f820d71010b8f9ea67ec5259ebe07903f8097ffc`。
- 原 feature 分支也保留。可在单独工作区检出恢复分支；被 Git 忽略的旧文档从源码压缩包提取。实验记录内的旧绝对路径按 `moves.json` 对照新位置。

## 后续运行约定

当前机器已有 `pointdreamer` 环境和权重。原版入口示例：

```bash
conda activate pointdreamer
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python demo.py --config configs/default.yaml --pc_file dataset/demo_data/clock.ply
```

该环境变量仅用于加载现有可信的旧版 PyTorch 模型。新结果统一放在 `output/experiments/<研究方向>/<运行名>/`；临时检查使用临时目录并在退出时清理。不要在项目根目录新增 `output_*` 目录。

这次整理只做入口导入、语法及已知纹理方向检查，没有重新启动训练或完整重建评测；不能把启动检查视为全流程重建通过。GPU 四色纹理渲染检查通过，检查夹具已清理。采样接口检查结果另见归档验证记录。
