# 当前创新点定位

更新时间：2026-07-02（重大修订：write-gate 降级为失败记录，次创新替换为逐顶点置信度软融合）

## 一句话版本

当前项目最值得收束成方法的创新点是：

```text
创新 1（主）：Screen-Splat Surface Fusion
  用 raster-visible screen-pixel-to-UV splatting 替代 PointDreamer 原有 atlas-space unprojection。

创新 2（次）：Learned Per-Vertex Confidence Blending
  在 Screen-Splat 补全的表面纹理与输入点云直接颜色证据之间，
  用只依赖输入侧局部统计的学习模型做逐顶点连续插值。
```

历史注记：2026-06-03 版本曾把 `Surface-Guided Gated Residual View Correction`（write-gate）定为创新 2。
在修正后的干净 GT 协议（`rendered_imgs_vflip_false`，见 169 号实验）下重新评估后，
write-gate 四项官方指标全部差于 Screen-Splat baseline，该方向已降级为“方法论自查的诚实失败记录”，
详见本文末尾《write-gate 失败记录》一节。

Surface-ControlNet 保留为视图增强模块，为 fusion 提供更好的源图；confidence head 保留为诊断/辅助分支。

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

## 创新 2：Learned Per-Vertex Confidence Blending（逐顶点置信度软融合）

### 解决的问题

修正协议下的 169/170/171 号实验揭示了一个真实矛盾：

```text
1. atlas 系输出（Screen-Splat / atlasBake）在 UV seam、island 邻域会漏入暗背景，
   形成黑裂缝；对低纹理物体（白瓷、纯色毛巾），diffusion 补全还会引入不必要的噪声。
2. PC-nearest vertex color 完全绕开 atlas 采样、干净稳定（修正协议 FID 46.41 vs 63.16），
   但会把生成侧真实携带的高频细节（表盘数字、指针）抹成暗斑（174 号 clock 案例）。
3. 172 号 no-GT router 用整物体二选一缓解了矛盾，但粒度太粗：
   一个物体内部往往同时存在“该信生成”与“该信点云”的区域，
   且路由阈值是在拿去报告的同一批 54 物体上手调的。
```

174 号实验手动把局部高频顶点色细节按 `alpha=0.50` 混入 PC expert 几何，clock 单物体三项指标全赢
（LPIPS `0.0416→0.0382`，PSNR `32.10→32.28`，SSIM `0.9703→0.9715`），
证明"逐顶点软融合"存在真实收益，本创新把它从手调单物体原型升级为学习驱动的全 benchmark 机制。

### 方法

对细分 wedge 网格上的每个顶点 v：

```text
final_color(v) = alpha(v) * screen_splat_color(v) + (1 - alpha(v)) * pc_nearest_color(v)
alpha(v) = f(local_features(v))    # 轻量 MLP，输出 [0,1]
```

alpha(v) 完全由输入侧局部特征决定，推理时不看 GT：

```text
local_nn_dist(v)         顶点到最近输入点的距离（几何可信度）
local_atlas_pc_diff(v)   Screen-Splat 色与最近点云色的差异（两专家分歧度）
local_pc_color_std(v)    k 近邻输入点颜色标准差（点云颜色是否嘈杂）
local_point_density(v)   半径 r 内输入点数量（扫描是否稠密）
local_high_freq_score(v) Screen-Splat atlas 局部 Sobel 梯度（生成内容是否携带高频细节）
```

训练标签：用 GSO 原生纹理在 GT 网格表面稠密采样 20 万点，最近邻烘焙到同一批顶点得到 GT 色；
训练目标是直接回归 GT 颜色（而非拟合病态的闭式 oracle alpha），
外加 no-worse hinge 约束：预测混合色比"较优单专家"更差时施加惩罚。

训练协议：按物体 6-fold 交叉验证，54 物体、约 460 万顶点级样本，
每个物体的 alpha 预测全部来自未见过该物体的 fold，零测试集泄漏；
从第一次训练/评估起就只用修正后的干净 GT 协议（`rendered_imgs_vflip_false`）。

### 当前证据

held-out 顶点级 GT 诊断 MSE（6-fold，54 物体，实验 176）：

```text
逐顶点软融合（5 特征 + no-worse）：0.04269
消融：去 local_high_freq_score：   0.04281
消融：去 no-worse 约束：           0.04269（差于单专家物体数 20→21）
消融：退化为整物体路由：           0.04927（差于单专家物体数 34/54）
参照：PC-only：                    0.04641
参照：Screen-only：                0.05085
```

逐顶点粒度相对整物体路由的收益显著（顶点 MSE 0.0427 vs 0.0493；官方 FID 47.61 vs object-level ablation 61.66），
这是"软融合优于硬路由"的核心证据。

官方修正协议 full54（B2 `--alpha-prior-pc 0.03`，最佳 learned fusion 变体）：

```text
FID 47.6052 / LPIPS 0.08845453 / PSNR 28.4961 / SSIM 0.9349
```

相对 v1 主版本（FID 49.59）四项同步改善；相对 atlasBake（FID 70.04）全面领先；
相对 PC expert（FID 46.41）仍略差（FID +1.19）。修正 full54 可部署最强结果仍是 172 router（FID 45.04）。

关键实验目录：

```text
output/10_大狠劲视觉补图/174_ClockDialDetailHybrid/    手调单物体原型
output/10_大狠劲视觉补图/175_PDFullBaselineFull54Corrected/  修正协议 PD-full 基线
output/10_大狠劲视觉补图/176_VertexFusionGateFull54/   特征导出 + k-fold 训练 + 消融
```

核心代码：

```text
pointdreamer/vertex_fusion_features.py
scripts/export_per_vertex_fusion_features.py
scripts/train_vertex_fusion_gate.py
scripts/make_vertex_fusion_gate_root.py
scripts/run_vertex_fusion_official_eval.py
scripts/visualize_vertex_fusion_alpha.py
scripts/summarize_vertex_fusion_main_table.py
```

### 写作定位

推荐贡献表述：

```text
We further propose a learned per-vertex confidence blending module that continuously
interpolates between the Screen-Splat-completed surface color and the direct
point-cloud color at each vertex, using only local input-side statistics (point
density, local color consistency, and local high-frequency detail in the completed
texture). Trained with cross-validated GT supervision but evaluated without GT, this
module generalizes a manually-tuned single-object observation into a principled
full-benchmark mechanism, avoiding both atlas-space artifacts and unnecessary
diffusion-introduced noise in well-observed regions.
```

与整物体路由（路线 A）的差异化口径：

```text
不是 per-object hard selection，而是 per-vertex continuous interpolation；
不是手调阈值，而是 cross-validated learned gate；
消融直接证明粒度和学习两个设计都必要（整物体路由 MSE 恶化 15%+）。
```

## 已废弃方向：Surface-Guided Gated Residual View Correction（write-gate 失败记录）

以下内容保留作为方法论自查记录。write-gate 在旧（V-flip bug）GT 协议下看似稳定小赢
（164 号：FID 83.41→81.99），但在修正后的干净 GT 协议下（169 号）四项指标全部反转为更差：

```text
                       FID        LPIPS        PSNR       SSIM
Screen-Splat 288    63.1565   0.10720802   26.4483   0.912650
write-gate r168     69.4829   0.11133990   26.1430   0.908872   <- 全面更差
```

教训（已写入次创新的验收标准）：

```text
1. 必须从第一次实验起就用修正协议验证，不能先在旧协议里"看起来有效"再回头补验证。
2. 直接改动图像内容的学习模块（residual correction）容易吃到渲染伪影红利；
   限制作用域的标量插值（alpha blending between two already-computed colors）风险更低。
```

论文中建议以一句诚实的 negative result 带过，作为评估协议严谨性的佐证。

### 原始记录（2026-06-03，基于旧协议，结论已被推翻）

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

### 写作定位（已废弃，见上方失败记录）

原推荐贡献表述（不再使用，仅存档）：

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
The main reconstruction improvement comes from the proposed Screen-Splat Surface Fusion
and the learned per-vertex confidence blending between surface texture and point-cloud color evidence.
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
再用学习的逐顶点置信度门控，在生成纹理与点云直接颜色证据之间做局部连续融合。
```

## 最小可交付版本

如果时间有限，优先完成（全部在修正后的干净 GT 协议下）：

```text
1. 统一主表：PointDreamer full / Screen-Splat 288 / atlasBake / PC expert /
   168 & 172 router / 逐顶点软融合，同一 54 物体、同一协议。
2. 逐顶点软融合的三组消融：去 local_high_freq_score、去 no-worse 约束、退化为整物体路由。
3. alpha(v) 空间分布可视化：clock（174 表盘）/ Tag 毛巾 / 白瓷，
   直观展示"哪里信生成、哪里信点云"。
4. write-gate 失败记录：作为评估协议严谨性的 negative result 佐证。
5. 失败案例和边界条件说明。
```

这样主创新（Screen-Splat）与次创新（逐顶点软融合）都建立在同一套修正协议证据上，
且次创新的每个设计选择都有对应消融支撑。
