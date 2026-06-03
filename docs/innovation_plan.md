# 当前创新点定位

更新时间：2026-06-03

## 一句话版本

当前项目最值得收束成方法的创新点不是“又训练了一个 ControlNet”，而是：

```text
用 Screen-Splat Surface Fusion 替代 PointDreamer 原有 atlas-space unprojection，
再用 Surface-Aware Confidence / Gated Fusion 网络学习每个 view/pixel/splat 的可信度。
```

也就是“一硬一软”两点：

```text
创新 1：Screen-Splat Surface Fusion
创新 2：Surface-Aware Learned Splat Confidence
```

Surface-ControlNet 保留为视图增强模块，为 fusion 提供更好的源图；它是系统贡献的一部分，但不建议作为最核心的论文创新。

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

## 创新 2：Surface-Aware Learned Splat Confidence

### 为什么需要第二个创新

当前 Screen-Splat 已经用到了：

```text
normal/view-direction weight
edge heuristic
conflict_tau
nearest fill
```

这些手工规则已经有效，但提升空间有限，且不同物体/视角的最佳权重不完全一致。

第二创新不要再做一个大而泛的生成网络，而应做一个小而准的 confidence/gated fusion 网络：

```text
学习哪个 view、哪个 pixel、哪个 splat 更可信。
```

### 推荐网络形式

输入可以包括：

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
```

输出：

```text
per-pixel confidence map
或 per-splat confidence weight
```

融合方式：

```text
atlas_color(u, v) =
  sum_i confidence_i(u, v) * color_i(u, v)
  / sum_i confidence_i(u, v)
```

可以先做轻量 CNN：

```text
输入：每个 view 的局部条件图
输出：1 通道 confidence
训练监督：target view / GT texture render 的 masked error，或 oracle-best-view label
```

### 低风险实验设计

先不要端到端训练大模型，先做三个版本：

```text
V0：uniform / normal-weighted Screen-Splat
V1：hand-crafted conflict-aware Screen-Splat
V2：learned confidence Screen-Splat
```

评价：

```text
1. render-to-target MAE unknown / foreground
2. known-region drift
3. high-frequency region error
4. viewer-compatible mesh 视觉对比
5. 失败案例：几何错、view 生成错、UV 岛太碎
```

### 写作定位

推荐贡献表述：

```text
We further introduce a surface-aware confidence estimator that predicts per-source-pixel splat reliability from geometry, visibility, prior color, and multi-view disagreement, enabling learned texture fusion instead of fixed hand-crafted view weights.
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
The main reconstruction improvement comes from the proposed Screen-Splat Surface Fusion and its confidence-guided extension.
```

如果后续确实要在 ControlNet 上做网络创新，建议做成：

```text
result = c_prior + gate * residual
```

即 Gated Residual Surface-ControlNet，让模型显式学习“哪里值得改”，而不是整图重绘。

## 参考方向

需要对照但避免撞车的方向：

```text
PointDreamer：colored point cloud -> 2D inpainting -> textured mesh，是直接 baseline。
TexPainter / ConTEXTure / MVPainter / TEXGen：多视角 texture generation 与 texture atlas consistency。
传统 MVS texturing / graph-cut：view selection 和 seam-aware texture fusion。
Learned multi-view texture super-resolution：可学习 fusion / confidence 的参考。
```

我们的差异化口径：

```text
不是再做一个通用 texture diffusion；
也不是只做传统 view selection；
而是在 colored-point-cloud reconstruction 场景中，
把 diffusion-inpainted screen-space views 通过 raster-visible screen splatting 写回 UV atlas，
并学习每个 splat 的可靠性。
```

## 最小可交付版本

如果时间有限，优先完成：

```text
1. Screen-Splat Surface Fusion 全量 54 物体指标表。
2. PointDreamer full / face-best / graph-cut / screen-splat 消融。
3. learned confidence 的小规模 proof-of-concept：4-8 个物体即可。
4. 失败案例和边界条件说明。
```

这样即使第二个网络创新提升不大，主创新也已经能站住。
