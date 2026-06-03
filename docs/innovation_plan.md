# 当前创新点定位

更新时间：2026-06-03

## 一句话版本

当前项目最值得收束成方法的创新点不是“又训练了一个 ControlNet”，而是：

```text
用 Screen-Splat Surface Fusion 替代 PointDreamer 原有 atlas-space unprojection，
再用 Surface-Guided Gated Residual View Correction 改善写入 atlas 的源视图。
```

也就是“一硬一软”两点：

```text
创新 1：Screen-Splat Surface Fusion
创新 2：Surface-Guided Gated Residual View Correction
```

Surface-ControlNet 保留为视图增强模块，为 fusion 提供更好的源图；confidence head 保留为诊断/辅助分支，但不建议把“只学 splat 权重”作为第二主创新。

## 创新 1：Screen-Splat Surface Fusion

### 解决的问题

PointDreamer 原流程把多视角补图结果贴回 atlas 时，主要依赖 atlas texel 到 view 的投影/采样和 NBF 规则。实验已经说明，在高频纹理、薄结构、碎 UV 岛上，这条路径会产生：

```text
moire / patch artifact
条纹错位
薄边破碎
viewer 中 texture 翻转/采样不一致
```

更关键的是，target-view oracle、GT geometry oracle、graph-cut MVS 等实验说明：

```text
2D view 本身可以很好；
native GT mesh/texture 也可以很好；
但旧 atlas bake / unproject 路径会把高频信息打坏。
```

### 方法

Screen-Splat Surface Fusion 改变贴图方向：

```text
旧路线：
atlas texel -> project to view -> sample color

新路线：
rasterize mesh in view
  -> 每个 visible screen pixel 得到对应 UV
  -> 把 screen pixel color splat 回 atlas
  -> 多视角加权融合
```

核心优势：

```text
1. 源颜色来自真实可见 screen pixels，减少错误的 atlas-to-view 采样。
2. 对高频条纹、薄边、UV 岛边界更稳。
3. 能直接兼容 diffusion / ControlNet 生成的 screen-space views。
4. 已经接入 demo.py 正式 pipeline，而不只是离线脚本。
```

### 当前证据

关键实验：

```text
output/10_大狠劲视觉补图/74_ScreenSplatTextureBake_GTTarget_TagDishtowelBasket/
output/10_大狠劲视觉补图/77_MultiViewScreenSplatFusion_TagDishtowelBasket/
output/10_大狠劲视觉补图/78_ScreenSplatFusion_MultiObject/
output/10_大狠劲视觉补图/79_ScreenSplatFormalPipeline/
output/10_大狠劲视觉补图/80_ScreenSplatAdvancedVariants/
```

四物体对比中，Screen-Splat 相对完整原版 PointDreamer 的 unknown MAE 平均下降约 55.7%，相对同 SCN45 views 的 PointDreamer-style fusion 下降约 50.9%，相对旧 tuned 路线下降约 47.2%。

### 写作定位

推荐贡献表述：

```text
We identify atlas-space unprojection as a major bottleneck in colored-point-cloud-to-textured-mesh reconstruction, and propose Screen-Splat Surface Fusion, a raster-visible screen-pixel-to-UV texture fusion method that preserves high-frequency view details during atlas construction.
```

## 创新 2：Surface-Guided Gated Residual View Correction

### 为什么需要第二个创新

当前 Screen-Splat 已经用到了：

```text
normal/view-direction weight
edge heuristic
conflict_tau
nearest fill
```

这些手工规则已经有效，但 81/82/84/86 的扫参说明继续调融合规则只带来千分级收益。109-112 的 learned/oracle confidence 进一步把这个方向的上界压出来了：

```text
baseline screenSplat_inpainted_weighted unknown：0.079853
LOO learned confidence best unknown：0.079697
oracle confidence best unknown：0.079307
target-view oracle unknown：0.072393
```

结论是：

```text
只改变每个 splat 的融合权重，有正收益，但上界不够高；
真正缺的是更好的 screen-space source views。
```

所以第二创新应从“只学选择/置信度”升级为：

```text
在 Surface-ControlNet / SCN45 之后增加 surface-guided residual correction，
让网络学习哪里应该保留 c_prior/SCN，哪里应该补回高频细节，
再把修正后的 views 通过 Screen-Splat 写回 atlas。
```

### 当前关键证据

92/113 的单物体上界已经证明这个方向能穿透到最终 mesh：

```text
原 SCN45 Screen-Splat unknown：0.079853
overfit residual-refined views + Screen-Splat best unknown：0.075340
target-view oracle unknown：0.072393
```

也就是 residual view correction 把 error gap 明显往 target oracle 方向推进，而 learned confidence 只能提供小幅保护。

118/120 进一步做了“可见效果优先”的组合诊断：

```text
原 SCN45 Screen-Splat unknown：0.079853
residual-only mesh best unknown：0.075340
residual views + oracle confidence tau sweep best unknown：0.074735
target-view oracle unknown：0.072393
```

可视化对比：

```text
output/10_大狠劲视觉补图/120_ReproVisibleBreakthrough_ResidualConfidenceComparison/
  mesh_texture_comparison.png
  mesh_texture_zoom_comparison.png
```

在 Tag_Dishtowel_Basket 的 view02/view05/view06 上，baseline 的红白条纹仍是大片糊纹；residualConf 版本恢复出更密、更连续的织物细条纹，已经肉眼接近 targetOracle。注意：这里的 oracle confidence 使用 target-error 生成，只能作为上界/诊断；可部署版本需要把这个 confidence/gate 学出来，或用 surface-memory 一致性替代 target supervision。

同时 104/114 的 object-level LOO 结果说明：

```text
LOO rich residual view-level 有小改善；
但接回 mesh 后 best unknown：0.080016，未超过原 SCN45 的 0.079853。
```

因此论文方法不能只写“泛化小 CNN refiner”；需要加入 surface-aware gate / shared surface memory，让 view 修改先经过表面一致性判断，再决定是否写入 atlas。

### 推荐网络形式

输入：

```text
SCN / DDNM inpainted view
c_prior
sparse_rgb
known / unknown mask
depth
normal
visibility
surface_confidence
view angle / normal dot view
multi-view color disagreement
screen-splat conflict score
local edge / gradient
current atlas/memory re-render
cross-view disagreement
```

输出：

```text
residual RGB
per-pixel residual gate
per-pixel write confidence
```

核心形式：

```text
refined_view = scn_view + gate * residual
gate = gate(surface_condition, scn-c_prior disagreement, atlas consistency)
```

再进入 Screen-Splat：

```text
screen visible pixel -> UV splat
weight = geometry_weight * write_confidence
```

### 低风险实验设计与当前实现

已经完成的第一步：

```text
scripts/train_surface_splat_confidence.py
  训练/导出 per-view confidence maps
  支持 oracle-confidence 上界诊断

scripts/multiview_screen_splat_fusion.py
  支持 --learned-confidence
  支持 learned confidence power sweep
  支持 learned confidence floor / final-weight sweep

scripts/export_rich_scn_refiner_views.py
  把 LOO residual refiner 批量导出为可复用 candidate views

scripts/train_surface_write_gate.py
  训练 no-target-at-test surface write gate
  支持 single-head gate 和 dual-head color/confidence gate
```

这个实现用于证明 confidence-only 的上界，而不是最终第二创新。

2026-06-03 的最新 no-target LOO Tag 实验结论：

```text
SCN45 Screen-Splat baseline unknown：0.079853

raw residual candidate + learned confidence best：
  0.079365
  output/10_大狠劲视觉补图/142_SurfaceWriteGateBceStrongConfidenceTauWide_LOO_Tag_step1500

hybrid residual views + learned confidence best：
  0.079072
  output/10_大狠劲视觉补图/145_SurfaceWriteGateBceStrongHybridConfidence_LOO_Tag_step1200

dual-head color/confidence gate：
  view-level best 到 0.050756，超过 single-head；
  但 mesh best 回落到约 0.079418，说明只提升 held-out view 不等于提升 atlas consistency。
```

阶段性判断：

```text
1. learned confidence 不是死路，作为写入权重可稳定超过 SCN45 baseline。
2. confidence-only 收益仍是千分级，不能作为“突破性”第二创新。
3. hybrid views + learned confidence 是目前最强可部署组合，但提升幅度仍不够明显。
4. dual-head 的方向有价值，但 color gate 不能只追 view-level MAE；需要引入 surface-memory / atlas-consistency 监督，否则会过度写入 candidate，破坏 mesh。
```

下一步真正要做的版本：

```text
V0：SCN45 + Screen-Splat
V1：SCN45 + learned confidence + Screen-Splat
V2：SCN45 + residual correction + Screen-Splat
V3：SCN45 + gated residual + surface-memory accept/reject + Screen-Splat
```

### 写作定位

推荐贡献表述：

```text
We further introduce a surface-guided gated residual correction module that refines diffusion-completed views only where the correction is consistent with geometry, visibility, prior color, and shared surface evidence, improving the source pixels consumed by Screen-Splat Surface Fusion.
```

## ControlNet 在当前系统里的定位

Surface-ControlNet 当前主要做：

```text
surface buffers -> better inpainted 2D views
```

它的作用是给 Screen-Splat 提供更好的源图。它有工程价值，也有实验价值，但单独包装成主创新风险较高，因为相关工作已经大量使用 depth/normal/mask/ControlNet 做纹理生成或视图补全。

建议文档和论文中这样放：

```text
Surface-ControlNet is our surface-conditioned view enhancement module.
The main reconstruction improvement comes from the proposed Screen-Splat Surface Fusion and its surface-guided gated residual extension.
```

如果后续确实要在 ControlNet 上做网络创新，建议做成：

```text
result = scn_view + gate * residual
```

即 Gated Residual Surface-ControlNet / post-SCN refiner，让模型显式学习“哪里值得改”，而不是整图重绘。

## 参考方向

需要对照但避免撞车的方向：

```text
PointDreamer：colored point cloud -> 2D inpainting -> textured mesh，是直接 baseline。
TexPainter / ConTEXTure / MVPainter / TEXGen：多视角 texture generation 与 texture atlas consistency。
传统 MVS texturing / graph-cut：view selection 和 seam-aware texture fusion。
Learned multi-view texture super-resolution：可学习 fusion / confidence 的参考。
Reference-guided / synchronized multi-view generation：shared surface memory 与跨视角一致修正的参考。
```

我们的差异化口径：

```text
不是再做一个通用 texture diffusion；
也不是只做传统 view selection；
而是在 colored-point-cloud reconstruction 场景中，
把 diffusion-inpainted screen-space views 通过 raster-visible screen splatting 写回 UV atlas，
并用 surface-guided residual/gate 改善真正被写入 atlas 的 screen pixels。
```

## 最小可交付版本

如果时间有限，优先完成：

```text
1. Screen-Splat Surface Fusion 全量 54 物体指标表。
2. PointDreamer full / face-best / graph-cut / screen-splat 消融。
3. learned confidence 上界诊断：作为 why-not / auxiliary confidence 证据。
4. Gated Residual Surface-ControlNet：至少先在复杂织物类做到 view-level 与 mesh-level 同时改善。
5. 失败案例和边界条件说明。
```

这样主创新已经能站住；第二创新的发力点也从低上界的“选得更好”，切到了更有上界的“源图真的更好”。
