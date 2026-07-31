# 论文贡献点（中文）

## 主创新：Screen-Splat → Surface-Gather Surface Fusion

我们指出 **atlas-space unprojection** 是 colored-point-cloud-to-textured-mesh 流程中的主要瓶颈。早期 Screen-Splat 改为 **raster-visible screen-pixel-to-UV splatting**，相对完整 PointDreamer 与 atlasBake 显著领先（Table 1：FID 76.15 / 70.04 → 63.16）。进一步诊断表明退化发生在「视角图 → UV atlas」的 **push/scatter + 取整量化** 环节（孔洞、锯齿、多视角均值抹平），而非补全模型本身。

为此我们提出 **Surface-Gather**：对每个 atlas texel 用 `gb_pos` 反投影到多视角，经深度可见性筛选后做 **bilinear pull 采样**，再以表面感知权重（法线余弦幂、冲突抑制、sharpen）融合。副产物是 atlas 孔洞率归零。

逐项消融（193，UV 协议 full54，其余设置与 185 完全一致）显示承重的是**表面感知权重**而非 pull 采样本身：

| 去掉的项 | FID | ΔFID |
| --- | ---: | ---: |
| 完整 Surface-Gather（185） | **40.82** | — |
| 法线余弦视角权重 | 53.55 | **+12.73** |
| 冲突抑制 | 42.70 | +1.88 |
| NBF 可见性收缩 | 42.67 | +1.85 |
| winner-take-all sharpen | 42.55 | +1.73 |

所以论文里应写成 **surface-aware pull sampling**：去掉法线余弦权重后，掠射视角与正对视角等权投票，atlas 立刻退回 push/scatter 那种多视角均值糊。另外要修正一个此前的说法——**NBF 并没有被取代**，关掉仍要付 1.85 FID；Gather 消除的是孔洞，不是边界启发式的必要性。

- UV 协议（直接渲染带 UV 贴图的 mesh）：Sync-DDNM + Screen-Splat FID **65.23** → Surface-Gather FID **40.82**
- 顶点色协议（论文主对比）：Gather-router + Auto Local Refine（189）FID **42.27**，超过此前 182 的 **42.86**

需要注意协议本身的天花板：顶点色烘焙会吃掉表盘这类高频细节，无论融合多好都补不回来，所以纹理清晰度的收益必须靠 UV 协议来报告。

补全与融合都是必要的：把生成式补全整体去掉、只用 nearest 插值补洞（192，几何固定为 185 的网格），UV 协议 FID 从 40.82 掉到 **52.72**。190b 已证明高分辨率链路本身指标中性，所以这 11.9 FID 干净地归因到补全环节。

## 次创新 A：同步多视角 DDNM（Sync-DDNM，180）

独立 DDNM 补全在重叠区各画各的，事后融合只能平均成糊。Sync-DDNM 在每个去噪步把各视角 x0 泼到共享 UV 达成共识（前期强同步、后期衰减保细节）。公平对照下：

- 独立 DDNM + Screen-Splat：FID **83.46**
- Sync-DDNM + Screen-Splat：FID **65.23**
- nearest Screen-Splat：FID **63.16**

把 Sync 纹理接入 172 同款 no-GT 路由（181）后 FID **44.94**，略优于 nearest 屏幕回退的 45.04。

## 次创新 B：局部细节精修 + 逐顶点融合分析

修正协议下揭示矛盾：atlas 系易出 seam/黑裂缝；PC-nearest 稳但抹掉高频细节（表盘）。可部署系统在 PC 默认路由上叠加自动局部精修：

1. **189 Gather-router + Auto Local Refine（当前内部 SOTA）**  
   屏幕回退改为 Surface-Gather（185），保留 SD 精修的高分辨率粘贴（`--keep-hires`），精修预算沿用 179/182 的 top-12。  
   full54：**FID 42.27** / LPIPS 0.0817 / PSNR 28.61 / SSIM 0.9390，超过 182（42.86）与 179（42.96）。  
   188 是同一套栈但把预算截到 top-8 的消融（FID 42.66），钟表因此落选。  
   写作口径要注意：189 与 182 只在 **12 个物体**上有差异（其余 42 个渲染完全相同），逐物体配对检验为 LPIPS 9 胜 3 负、符号检验 p = 0.15。所以这一步应写成"稳定但幅度有限的改进"，不要当成显著性结论；承重的 claim 是 Surface-Gather 本身（UV 协议 22 FID 的差距）。

2. **182 Sync-router + Auto Local Refine（前 SOTA）**  
   在 181（Sync 屏幕回退）上复用局部 SD 精修；FID **42.86**。

3. **179 Auto Local Refine**  
   自动选高频紧凑视角 → 局部 SD → nearest 重建 → 混入 172；FID **42.96**。

4. **176 / 174 / 177 / 178**  
   176 最佳 B2：FID **47.61**；174 手调表盘诊断上界；177/178 为负结果。

## 辅助与负结果

- **Surface-ControlNet**：视图增强，不单独作为主贡献。
- **Write-gate**：修正 GT 下全面差于 Screen-Splat（Table 4）。
- **Swin2SR / 生成式超分（187）**：在表盘数字上引入锯齿与字形风险，未过 gate，不进主链路。
- **把 SD 精修视角推进 UV atlas（190）**：局部对比度上去了，但表盘"3"断成两截、"2""10"散成游离笔画，UV 四项指标同时变差（FID 40.82 → 41.59）。对照实验 190b 证明高分辨率链路本身是指标中性的（40.90），退化完全来自生成式精修。教训是这类方法必须在 texel 级放大下核对字形，物体级 crop 会掩盖问题。
- **Sync vs nearest**：Sync 治的是 DDNM 跨视角不一致；在本数据集稀疏点云设定下，nearest 曾是更强的独立屏幕路径，现已被 Surface-Gather 在 UV 协议下大幅超越。

## 推荐摘要句

> 我们提出 Surface-Gather Surface Fusion：将表面感知的多视角纹理融合从屏幕像素前推散射改为纹理元反查连续采样，消除孔洞、量化锯齿与错位重影；再叠加同步多视角 DDNM 与自动局部 SD 精修，在修正干净 GT 协议的 54 物体 full benchmark 上取得当前最强结果（FID 42.27）。
