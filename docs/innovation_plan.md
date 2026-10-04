# 当前创新点定位

> 2026-09-06 数据审计更新：历史 185/193/195 full54 结果包含 TABLEWARE_SET、TWISTED_PUZZLE 两例对象缓存错配。入口已修复，旧产物和本页数字尚未重建重评；引用时必须披露这一限制。见[身份错配审计](experiments/surface_detail_legacy_geometry_mismatch.md)。

更新时间：2026-08-06（194/195/196 full54 官方指标回填；PA-Gather 主推变体改为 conflict_anchor）

## 一句话版本

当前项目最值得收束成方法的创新点是：

```text
创新 1（主）：Point-Anchored Surface Texturing
  输入点云颜色在补全 / UV 融合 / 测试时优化三处重新锚定；
  Surface-Gather 升级为 PA-Gather——点云颜色作为跨视角冲突的仲裁参考
  （conflict_anchor，UV FID 40.19，首次超过 185 的 40.82）。

创新 2（次）：Sync-DDNM + Surface-Gather（180–185）
  同步多视角补全 + pull/gather 融合；路由与局部 SD 精修（172–189）降为对照，
  用于证明 PA-Gather 吸收了外挂路由的功能。
```

实现地图见 [`docs/point_anchored_stack.md`](point_anchored_stack.md)；外部基线调研见
[`docs/paper/external_baselines_survey.md`](paper/external_baselines_survey.md)。

历史收束（仍成立，但不再是主叙事）：

```text
前代创新：Surface-Gather Surface Fusion（演进自 Screen-Splat）
  将 push/scatter 屏幕像素写入改为 texel-wise pull/gather 连续采样。

前代次创新：Sync-DDNM + Auto Local Detail Refine（180–189）
  189 顶点色 FID 42.27；相对 182 的 +0.59 不显著，暴露结构性瓶颈。
```

历史注记：2026-06-03 版本曾把 `Surface-Guided Gated Residual View Correction`（write-gate）定为创新 2。
在修正后的干净 GT 协议（`rendered_imgs_vflip_false`，见 169 号实验）下重新评估后，
write-gate 四项官方指标全部差于 Screen-Splat baseline，该方向已降级为“方法论自查的诚实失败记录”，
详见本文末尾《write-gate 失败记录》一节。

Surface-ControlNet 保留为视图增强模块，为 fusion 提供更好的源图；confidence head 保留为诊断/辅助分支。

## 创新 1：Screen-Splat → Surface-Gather Surface Fusion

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
相对 PC expert（FID 46.41）仍略差（FID +1.19）。

### full54 数字定位（2026-07-20；2026-08-06 补入 194/195/196）

```text
195 PA-Gather conflict_anchor (UV) FID 40.19  UV 协议新表头：点云做冲突仲裁，四项均不劣于 185
185 Surface-Gather (UV)        FID 40.82  前 UV 协议表头：pull/gather 相对 180 Screen-Splat(65.23) 大胜
190b Gather 高分辨率对照 (UV)  FID 40.90  676 视角 + atlas 2048，指标中性（说明分辨率不是瓶颈）
195 PA-Gather density (UV)     FID 41.50  密度驱动 α 直接混合，略差于 185
190 Gather + SD 精修视角 (UV)  FID 41.59  负结果：表盘字形被破坏（"3"断裂），四项同时退化
195 PA-Gather fixed α=.35 (UV) FID 42.03  固定 α 直接混合，差于密度驱动（自适应有效但路线不对）
189 Gather-router+refine12     FID 42.27  前代内部 SOTA（顶点色协议；185 屏幕回退 + keep-hires SD + top-12）
188 Gather-router+refine8      FID 42.66  同栈但精修预算截到 top-8（钟表落选）的消融
182 Sync-router+local refine   FID 42.86  前代 SOTA（181 Sync 屏幕回退 + 179 局部 SD）
179 auto local refine v1       FID 42.96  172 + 自动局部 SD
195 PA-Gather footprint (UV)   FID 43.63  负结果：T1 混合叠加 T2 footprint
194a 信号接线 (UV)             FID 44.13  负结果对照：四项全差于 185，剩余空间不在权重工程
181 Sync-screen router         FID 44.94  172 规则 + Gather 屏幕回退（188 的 45.15 略逊）
188 Gather-router              FID 45.15  172 规则 + Gather 屏幕回退
174 clockDialBlend a050        FID 44.87  手调 clock 诊断
172 no-GT router               FID 45.04  干净无 GT 整物体路由
176 B2 α-prior                 FID 47.61  最佳学习软融合
177 localHF b025               FID 48.03  Screen288 全局 HF 注入（负结果）
196 footprint 取代余弦 (UV)    FID 49.11  负结果：footprint 代理不能取代法向余弦项（193 无需改写）
178 O2 TopK-GT oracle          FID 49.20  Screen288 GT 稀疏上界仍差于 172（负结果）
192 nearest 无扩散 (UV)        FID 52.72  证明补全与融合缺一不可
178 O1 Sparse-GT oracle        FID 53.01  Screen288 GT 岛注入（负结果）
180 Sync-DDNM + Screen-Splat   FID 65.23  相对独立 DDNM+SS(83.5) 大胜；已被 Gather 超越
```

**协议提醒**：UV 协议与顶点色协议不可直接比较。上表已标注 `(UV)` 的行属 UV 协议，
表头对照是 185；未标注的 189/182/179/172 等属顶点色协议。

### 194/195/196 full54 结论（2026-08-06）

三组实验一次性回填了官方 UV 协议指标（日志
`output/10_大狠劲视觉补图/194_195_196_official_eval.log`）：

```text
                                   FID      LPIPS      PSNR     SSIM
185 Surface-Gather（对照）        40.82   0.09388   27.4226   0.92567
195 PA-Gather conflict_anchor     40.19   0.09227   27.5598   0.92770   <- 唯一跑赢
195 PA-Gather density             41.50   0.09218   27.5839   0.92867
195 PA-Gather fixed α=0.35        42.03   0.09269   27.5753   0.92824
195 PA-Gather footprint (T1+T2)   43.63   0.09435   27.5852   0.92798
194a 信号接线                     44.13   0.09535   27.4017   0.92418
196 footprint 取代余弦            49.11   0.10219   27.2565   0.92161
```

三条可写进论文的判断：

```text
1. 点云颜色的正确用法是"仲裁"而非"混合"。
   conflict_anchor（把 PC 色作为跨视角冲突的参考基准）FID 40.19，四项均不劣于 185；
   而两个直接混合变体（density 41.50 / fixed 42.03）都略差于 185。
   密度驱动 α 好于固定 α，说明自适应本身有效，但"直接改写 texel 颜色"这条路低于仲裁式用法。

2. 剩余头部空间不在权重工程里（194a 负结果对照）。
   一次性接入 auto_source_confidence / edge_weight_strength / nbf_multilevel / soft_depth_tau，
   FID 反而退化 3.31。这条与 193 的每项消融（余弦项独占 12.73 FID）合起来说明：
   现有权重项已接近饱和，叠加手工信号会互相干扰。194a 因此成为 195 结构性改动的对照锚点。

3. footprint 不能取代法向余弦（196 负结果，193 无需改写）。
   用 UV/world stretch × cos / depth 的 footprint 代理替换余弦项，退化 8.29 FID；
   在 195 上叠加也是负收益（43.63）。余弦项应作为独立的 surface-aware 权重项来写，
   不是 footprint 的退化特例。
```

**关于 189 是否降级为前代对照**：尚不能下结论。195 的验收标准写的是"PA-Gather 打平或超过 189"，
但 189 的 42.27 是**顶点色协议**，本轮 195 全部是 **UV 协议**，跨协议不可比。
要兑现这个判断，还需把 `195_pa_gather_conflict_anchor` 在顶点色协议
（`data/render_meshes.py --by kaolin_per_vertex`）下跑一遍 full54。这是下一步待办。

**对 T7（201 joint geo-texture）的影响**：201 的启用条件是"T2 显示残余误差由几何错位主导"。
196 的负结果不支持该条件——误差来自 footprint 代理本身的失配，而非几何。201 保持不启用。

177/178 说明：只把 Screen288 往 PC 上稀疏/全局混，官方 FID 打不过 172；  
174/179 说明：需要 **局部 SD 精修** 升级细节源。179 把 174 自动化后四项全面领先。

关键实验目录：

```text
output/10_大狠劲视觉补图/174_ClockDialDetailHybrid/    手调表盘混合（诊断）
output/10_大狠劲视觉补图/175_PDFullBaselineFull54Corrected/  修正协议 PD-full 基线
output/10_大狠劲视觉补图/176_VertexFusionGateFull54/   特征导出 + k-fold 训练 + 消融
output/10_大狠劲视觉补图/177_NoGTLocalHFDetailFull54/  Screen HF 注入（负结果）
output/10_大狠劲视觉补图/178_SparseDetailIslandFull54/ Screen288 oracle 天花板（负结果）
output/10_大狠劲视觉补图/179_AutoLocalRefineFull54/    自动局部精修（前代 SOTA）
output/10_大狠劲视觉补图/180_SyncDDNMFull54/            Sync-DDNM 屏幕路径 + 公平对照
output/10_大狠劲视觉补图/181_SyncDDNMRouterFull54/      Sync 屏幕回退路由
output/10_大狠劲视觉补图/182_SyncRouterLocalRefineFull54/ 前代 SOTA
output/10_大狠劲视觉补图/185_SurfaceGatherFull54/         Surface-Gather full54（UV FID 40.82）
output/10_大狠劲视觉补图/188_GatherRouterFull54/          Gather 屏幕回退路由
output/10_大狠劲视觉补图/188_GatherRouterLocalRefineFull54/ 精修预算消融（top-8，FID 42.66）
output/10_大狠劲视觉补图/189_GatherRouterRefine12Full54/  当前 SOTA（top-12，FID 42.27）
output/10_大狠劲视觉补图/190_GatherRefinedViewsFull54/    负结果：SD 精修进 UV atlas 破坏字形
output/10_大狠劲视觉补图/191_InputDensityStudy/           输入密度标定（分析实验，证明瓶颈在输入）
output/10_大狠劲视觉补图/192_GatherNearestFull54/         去掉扩散补全的对照（UV FID 52.72）
output/10_大狠劲视觉补图/193_GatherTermAblation/          Surface-Gather 每项消融（余弦项独占 12.73 FID）
output/10_大狠劲视觉补图/194_SignalWiring/                T0 信号接线负结果对照（UV FID 44.13）
output/10_大狠劲视觉补图/195_PAGather/                    T1 PA-Gather 四变体（conflict_anchor UV FID 40.19）
output/10_大狠劲视觉补图/196_FootprintGather/             T2 footprint 负结果（UV FID 49.11）
docs/paper/                                            论文表/图/贡献点
```

### 表盘清晰度的边界在哪：191 输入密度标定（分析实验，不参与基准）

187（Swin2SR）与 190（SD 精修进 UV）都是"越锐越坏字形"，186/190b 提分辨率又指标中性。
191 换个问法：30k 输入里到底有没有表盘数字。把输入点云直接投到管线自己的相机里，
30k 只有 0.24 点/覆盖像素，表盘上看不到任何数字结构——所以 30k 输入下的"清晰数字"
只能是扩散先验编的，这一次性解释了上面三个结果。

固定几何、**完全不用生成模型**（空洞插值补），只改输入密度跑同一套 Surface-Gather：

```text
185 基准（30k + Sync-DDNM，UV 表头）   LPIPS 0.0543
191 @ 30k  无扩散                      LPIPS 0.0514
191 @ 120k 无扩散                      LPIPS 0.0410
191 @ 500k 无扩散                      LPIPS 0.0340   表盘数字与 CROSLEY 字样接近 GT
```

结论：融合没有触顶，输入触顶了。这既是"为什么不用超分/生成式锐化"的正面论据，
也说明 Surface-Gather 能忠实兑现输入里存在的高频。基准数字仍以 189 + 185 为准。

核心代码：

```text
pointdreamer/surface_gather.py
pointdreamer/screen_splat_surface.py
pointdreamer/vertex_fusion_features.py
pointdreamer/pc_aligned_fusion_data.py
scripts/export_per_vertex_fusion_features.py
scripts/train_vertex_fusion_gate.py
scripts/make_vertex_fusion_gate_root.py
scripts/make_local_hf_detail_root.py
scripts/oracle_sparse_detail_ceiling.py
scripts/make_sparse_detail_island_root.py
scripts/run_auto_local_refine.py
scripts/make_179_hybrid_root.py
scripts/make_no_gt_pc_screen_router_root.py
scripts/upsample_views_swin2sr.py
models/DDNM/sync_ddnm_inpainting.py
configs/surface_gather_full54.yaml
configs/surface_gather_sync_ddnm_full54.yaml
configs/sync_ddnm_full54.yaml
scripts/prepare_sync_ddnm_runs.py
scripts/run_sparse_island_official_eval.py
scripts/run_vertex_fusion_official_eval.py
scripts/visualize_vertex_fusion_alpha.py
scripts/summarize_vertex_fusion_main_table.py
scripts/summarize_failure_success_analysis.py
scripts/prepare_paper_materials.py
```

### 写作定位

推荐贡献表述：

```text
On top of a PC-default no-GT router, we introduce automatic local detail refinement:
select a compact high-frequency view, SD-inpaint a peak-centered crop, recon texture,
and blend onto PC geometry (α=0.5) without object-name hardcoding. This upgrades the
detail source beyond Screen-Splat colors—which GT-oracle sparse injection (178) shows
cannot beat the PC router on FID—and surpasses both the clean router (172) and the
hand-tuned dial hybrid (174) on all four full54 metrics.
```

176 仍作为机制分析：

```text
Learned per-vertex α blending proves granularity matters (object-level collapse),
but dense soft fusion of Screen288 does not become the deployable SOTA.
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

## 最小可交付版本（2026-07-14 状态：已完成）

```text
1. DONE 统一主表：含 174 / 176 / 177（docs/paper/tables/table1_main_results.md）
2. DONE 176 消融三组 + B2
3. DONE α 热图 + gap abs-diff 图（优先用 fig_gap_* 讲视觉差距）
4. DONE write-gate 负结果（Table 4）
5. DONE 失败/成功分析（Table 7）
6. DONE 177 自动 HF 细节尝试（负结果，已写入 experiment_summary）
```

写作口径：主创新 Screen-Splat；次创新写 176 消融证据 + 174 诊断上界；177/write-gate 作负结果。

## 论文材料包

```bash
python scripts/prepare_paper_materials.py --skip-figures
python scripts/summarize_failure_success_analysis.py
python scripts/make_paper_gap_figures.py
```

输出目录：`docs/paper/`（Table 1–7、figures、中英文 contributions）。
