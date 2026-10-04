# 表面细节恢复实验方案 v1

日期：2026-09-06。状态：P0 诊断实现及四物体过拟合训练已完成，采样与独立网格核验通过，颜色门槛仅 1/4 通过；P0 未整体验收，P1/P2 尚未执行。以下保留正式实验设计，实际差异见第 12 节。按单卡 RTX 5090 32GB 制定。

配套文件：

- [参数规范](surface_detail_spec_v1.json)：设计用 JSON，**不能**传给现有 demo.py 或训练脚本。
- [物体划分与输入指纹](surface_detail_split_v1.json)：36 train / 9 validation / 9 test；每个物体含现有 PC、网格、atlas、配置、8 张源图路径及文件哈希。
- [创新复审](../research_visual_quality_plan.md)：研究定位、文献和备选路线。

## 1. 本轮只检验三个假设

**目标：在 195 基础上，让最终 UV 网格的纹理细节出现可见改善，同时控制颜色漂移、错误图案和接缝。**

- H1：融合前保留并对齐多视角特征，比只处理已经融合的 atlas 或单一源图更能恢复细节。
- H2：原始稀疏点云观测约束能减轻感知恢复引入的颜色/结构错误，且不会把大部分收益抹掉。
- H3：原生高清监督对最终细节有效；只把 256 图插值放大不能获得同等收益。

“经过可微渲染训练”是系统设计，不独立宣称新颖：仓库的 `scripts/train_render_aware_atlas_gate.py`（165）已做过 render-space loss，且已有 LPIPS/梯度损失。165 的历史默认 GT 目录不是 corrected clean-GT；历史数值不能直接并表。新方法必须与其在新协议下重训的机制对照比较。

## 2. 固定什么、改变什么

| 项目 | 固定规则 |
|---|---|
| 输入 | 195 每物体保存的同一份 30k `input_pc.ply`；禁止用密度实验的 120k/500k 点作条件 |
| 几何与 UV | 195 输出网格，三角形/顶点/UV 不变，不重新重建几何 |
| 基础纹理 | 195 conflict_anchor 的 atlas T0 |
| 源图 | 195 缓存中来自 180 的 8 张 Sync-DDNM 256px 图，不重新生成，不按 GT 选 seed |
| 学习输出 | 一张静态 UV 纹理，不随测试相机改变；完整方法导出 2048² atlas |
| 分辨率公平 | 保留 195 native 结果；所有后处理对照都另给 2048² 输出和相同渲染采样 |
| 推理条件 | 仅 PC、重建网格、T0、缓存源图及它们可计算的条件 |
| 主要评估 | UV 协议；官方 20 views/512 指标，另做原生 1024 细节与旋转展示 |
| GT | corrected convention；训练 GT 只用于监督/训练有效区，推理不加载 GT |

推理读取到的所有路径必须与 train-label 路径分开。源图编码结果、相机投影表可缓存，但缓存键必须含物体、相机、分辨率、代码与输入哈希。不得复用 197 不匹配训练目标的 checkpoint。

## 3. 数据与物体划分

具体名单在 JSON，不从目录顺序动态推导。

- train 36：包含 clock、5 个 Tag 毛巾、Sushi_Mat、白瓷茶壶等。
- validation 9：3 个 Threshold 毛巾、Squirrel、Ecoforms cup、Embark cooler、Spritz basket、TriStar cooker、Ubisoft cable。
- test 9：3 个 Vtech 玩具、2 个 Top Paw 碗、2 个 Sootheze 玩偶、shark、lion。

TABLEWARE、TWISTED_PUZZLE、Tag、Threshold 毛巾、Vtech、Top Paw、Sootheze 等名称可识别系列不跨组。该划分目前标为 provisional：只检查了名称分组，还需用原资产和纹理做近重复检查；P0 已使用预登记的四个 train 物体；近重复审计仍须在 P1 开始前完成。若发现泄漏，按资产证据整体调整组、更新版本/哈希并保留 P0 使用历史，不能称这些训练物体为未见测试对象。对比结果出来后不得为了成绩更换划分。

已有 full54 被历史工作反复分析，因此新 test 只用于本轮的预先保留评估，不能宣称从未参与项目开发。优先后续补外部训练物体及一个全新测试集。当前 test 缺少独立的密集字符物体，clock 的训练内表现不能支持“泛化恢复文字”结论。

### 第一轮小样本

- overfit 训练诊断：clock、Tag 红白篮织毛巾、白瓷茶壶、Sushi_Mat（均来自 train）。
- pilot 泛化验证：Threshold 粉色毛巾、Squirrel、Ecoforms cup、Embark cooler（均来自 validation）。
- P0 的 overfit 仅使用上述 4 个 train 对象；P1 各学习变体使用全部 36 个 train 对象，快速检查 4 个 pilot validation。正式 checkpoint 选择使用完整 9 个 validation。避免把“四物体训练不泛化”误判为方法无效。
- 开发时可看 train/validation；test 不进入训练、ROI 选择、阈值选择、checkpoint 选择。

### 高清标签与相机

1. 从原 GT 网格和原纹理直接渲染 1024 图；先看源贴图是否有真实细节，禁止将 256 buffer 当高清答案。
2. 每个训练物体生成 32 个固定 Fibonacci 监督相机（独立于 8 个源相机与官方 self_defined 20 相机，记录完整 K/R/t）。对验证用独立固定相机集合，数量也为 32。
3. 源相机可以作为局部参考坐标；预测纹理必须从其他相机渲染后参与 loss。训练 GT 需包含参考相机图，以支持局部监督与去除 render loss 的对照。
4. 点云/重建网格/GT 必须共用原始归一化变换，不可分别中心化。保存归一化矩阵、投影约定、V-flip、像素中心和颜色空间声明。
5. 材质/灯光保持当前颜色图协议；纹理载入、网络监督均按同一 [0,1] RGB 约定，不引入未说明的 gamma 转换。

### 表面对应与有效区

重建网格不等于 GT 网格，不能让网络用颜色去补偿错误轮廓。训练 loss 排除不可靠对应，但最终官方指标保留完整图。

训练可用两套深度/法线进行对应 QA：默认深度差 < 归一化包围盒对角线的 0.01、法线夹角 < 30°，并排除轮廓 2 个像素；先在 train 可视化校验单位和对齐，这些只是初始化阈值。若有效前景少于 50%，该相机不提供纹理训练标签并计入 rejected_samples，不能静默忽略。

推理可见性只能来自重建网格：深度测试、face id 和遮挡有效性；训练用的 GT 有效区不得成为网络条件。所有 mask 覆盖率都记录。

## 4. 主模型：表面对齐的局部残差恢复

### 4.1 参考 patch

采用“参考相机中可见的连续表面区域”作为二维坐标图，避免首版网络直接跨碎 UV 岛卷积。每个像素保存 face id、重心坐标、世界坐标、法线和 UV。

- 首版只处理同一可见连通表面；深度断层、不同组件分开建 patch。
- 从原生 1024 参考渲染中裁 256 或 512 crop；条件重新投影，不把 256 源图冒充高清观测。
- stride 为 crop 的 1/2；训练均匀采物体，patch 比例初设为高颜色变化 50%、普通区域 25%、平坦/缝边 25%。区域由输入 PC/T0/重建几何确定，不读取 GT 误差。
- 推理只依赖相同规则，在 8 个固定参考视角中覆盖采样，最多 64 patches；固定相机序号作为平分时 tie-break，不按物体名特判。
- 未覆盖/不可靠区域保留 T0，并报告有效表面覆盖率。全物体指标包含这些区域。

### 4.2 条件与尺寸

对每个参考 patch，按投影面积与可见比例选 4 个源视角，次序固定；源不足时 padding，并用 valid mask 排除。

**源视图 8 通道**：源 RGB(3)、valid(1)、真实 known(1)、normal-view cosine(1)、log 投影 footprint(1)、深度残差(1)。共享 encoder 输出每视角 32 维特征，之后按世界坐标投影到参考 patch；只从有效视角计算均值和方差，共 64 通道。

**参考条件 16 通道**：T0 RGB(3)、PC 邻域 prior RGB(3)、局部重新投影的 raw sparse RGB(3)、raw support mask(1)、最近点距离(1)、normal(3)、surface-valid(1)、局部观测密度(1)。support=0 的 sparse RGB 置零；与人工扩张的 inpaint mask 严格区分。

decoder 输入共 80 通道；四尺度 U-Net 宽度 `[64,128,256,384]`，GroupNorm+SiLU，输出 RGB 残差 `0.25*tanh(head)`，head 零初始化。首版不加 attention、不学额外 gate、不引入判别器。已实现默认模型为 6,247,107 参数；5–20M 是原设计预计范围。

单视图对照使用同一 encoder/decoder，source variance 置零，确保参数数目一致。不同源数的计算量单独报告。

### 4.3 写回 atlas 与梯度

对 atlas 的每个有效 texel 计算其表面点，投影到预测参考 patch，用双线性采样获取残差；按固定视角权重、表面可见性和边缘平滑窗归一化融合，得到 `T=T0+ΔT`。边缘窗/可见权重由输入决定，不学习。训练尽量在 clamp 前计算颜色损失，越界记录；导出裁到 [0,1]。

固定几何允许提前缓存 atlas texel→patch 以及 atlas→监督相机采样映射，训练只对特征网络和纹理值求导。大型映射按需从 CPU 装载，禁止把 54 套高清栅格一次塞进 GPU。

导出前做同一表面 UV seam 两侧的值一致性检查；不能用二维图像相邻 texel 定义 seam。统一的 gutter padding 只作用于岛外无效区，所有方法一致。

## 5. 损失、训练与 checkpoint

每项先按有效元素归一化，再加权；对象等权采样，避免毛巾大面积像素独占梯度。

| 项目 | 初始权重 | 定义 |
|---|---:|---|
| chart RGB | 0.25 | 参考局部 RGB 对齐标签的 Charbonnier，ε=1e-3 |
| render RGB | 1.0 | atlas 写回后，另选相机的可见区域 Charbonnier |
| render LPIPS | 0.10 | frozen VGG LPIPS，输入映射到 [-1,1]，有梯度回传到预测 |
| render gradient | 0.10 | 预测与 GT 的 Sobel 向量误差；不单独最大化梯度能量 |
| point | 0.20 | 可信 PC→表面映射处的颜色误差，RGB [0,1] |
| overlap | 0.05 | 两个独立预测 patch 在重叠表面上的残差一致性 |
| flat residual | 0.01 | 输入确定的平坦区域残差 L1，约束无谓变化 |

LPIPS 只使用有效前景占比足够的共同 crop；若需要 mask，两张图无效区使用相同常数并记录有效率，避免黑边主导。不能将训练用的 mask 版 LPIPS 混写成官方 full-image LPIPS。

PC 监督只对距离可靠、法线/可见性相容的输入点成立；同一个 point 若重复落在多 patch 中，在总 loss 中归一化，不能重复放大。对原始 PLY 的采样颜色，先用几何最近表面位置采样纹理；仅在已知输入采样模型含 footprint 时加入相应滤波，不凭空对每个点大范围平滑。

overlap 要比较独立 patch 预测，不能比较同一 atlas 的两个必然一致的投影。每个 microbatch 取同一物体两个重叠 crop，microbatch=1 表示一对 crop。

训练起点：AdamW lr=2e-4、betas=(0.9,0.99)、weight_decay=1e-4、grad clip=1、有效 batch=4 对 patch（累积 4 个 microbatch）、bf16 条件允许时开启；几何/投影保持 FP32。warmup 200 optimizer steps，余弦衰减。`step` 统一指 optimizer update，不是 microstep。

- pilot：256 crop，2,000 updates，每 250 验证。
- formal stage1：256 crop，12,000 updates，每 1,000 验证。
- formal stage2：512 crop，从 stage1 末步 checkpoint 接续，lr=5e-5，3,000 updates，每 500 验证；高分阶段必须对同组 ablation 全部执行。
- seed：20260906、20260907、20260908。
- 初次先固定损失权重；pilot 确认各损失数值/梯度量级后如需改权重，写入 v2，再开始匹配对照，不能每个变体各自大扫参。

checkpoint 按验证集 ROI LPIPS 选择，同时满足第 8 节保护阈值；最终方法只取一个全局 checkpoint，不逐物体取最优。没有合格 checkpoint 时，报告实验未过关；不得逐物体借助 GT 回退 T0。

## 6. 对照矩阵

| ID | 设置 | 回答的问题 |
|---|---|---|
| B0 | 195 native | 原有可用水平 |
| B1 | 195 统一插值为 2048，无网络 | 排除 atlas 尺寸/采样本身的影响 |
| B2 | 岛内普通 unsharp，2048 | 排除仅提高锐度的表面收益 |
| L0 | 165-style gate，改用 195 证据、corrected GT、相同高清标签后重训 | 是否超过历史渲染感知融合机制 |
| L1 | 单源局部恢复，同一 decoder、相同 loss（无 point） | 单图恢复基线 |
| L2 | 4 源对齐恢复，无 point loss | L2 对 L1 检验多视角证据 |
| L3 | L2 + point loss | 主方法；对 L2 检验观测约束 |
| A1 | L3 把 render RGB/LPIPS/gradient 换成同权重 chart 空间监督 | 最终写回/渲染监督的作用；其他损失保留 |
| A2 | L3 的 GT 先 area 降到 256 再 bicubic 放回原生尺寸 | 原生高清标签的作用，输入/输出/训练预算相同 |

B2 仅在 validation 上选 amount ∈ {0.25,0.5,1.0}、radius ∈ {0.5,1.0}，之后固定。普通锐化必须限制在单个岛/有效区域，不能把背景晕圈带进纹理。

L0 是“165 机制在新协议上的适配对照”，不是复现其旧数值；保留候选混合/残差结构，比较已融合 atlas 证据，宽度选到与 L3 参数量相近（建议差异 ≤10%），报告真实参数量。其默认旧 GT 路径不可继承。

必做 pilot 为 B0/B1/B2、L0/L1/L2/L3。通过后做正式 L0/L1/L2/L3/A1/A2；先共同 seed，再对 L2/L3 做另两个 seed。学习变体统一训练物体、采样流、步数、有效 batch、输出尺寸；运行时间额外报告。

若 L3 优于 B0，却不优于 L0/B2，不能声称新结构成立。若 L2≈L1，应收缩多视角贡献。若 L3≈L2 且未降低颜色/结构错误，点云约束不能算独立贡献。

外部工作比较放在 pilot 通过后：至少一个任务相近方法或明确适配的纹理恢复方法，记录额外输入与训练条件。当前清单不表示已实现外部基线。

## 7. GPU 预算与执行阶段

本轮 GPU 时间是投入上限，不是已测耗时。每个配置 warmup 20 microsteps 后测 100 microsteps（CUDA 同步），记录峰值显存、每 update 时间、I/O、验证和导出时间。训练模型时间与一次性 DDNM 缓存时间分开列。

| 阶段 | 内容 | 投入上限 | 产物 |
|---|---|---:|---|
| P0 | 数据/坐标/往返采样/梯度 QA、B0/B1、overfit | 4 GPU h | QA 报告、输入和渲染对齐图、梯度核验 |
| P1 | pilot：B2、L0/L1/L2/L3 的 2k 步 | 24 GPU h | 4 个验证物体的固定 crop/全图、逐物体指标 |
| P2 | 36 train 上正式训练、核心消融、L2/L3 多 seed | 96 GPU h | 冻结 checkpoints、验证选择记录、最终 test 输出 |

上述 GPU 上限不包含 CPU 实现与人工标注时间。用实测 t_update 计算 `Σ(N_updates × t_update)+验证/导出`。若 P1 预计超预算，统一降低所有学习变体的 update 数后冻结规格；若 P2 超预算，先减少可选对照或统一匹配步数。不能仅延长主方法。此调整须发生在对应比较结果可见之前。

OOM 时按顺序：减少同时驻留对象/栅格 → encoder 顺序处理视角 → activation checkpoint → 降 crop；一旦改变训练分辨率，需要匹配对照同步改变。microbatch 已为一对 crop，先减少内存缓存，不默默移除 overlap loss。

**197 adapter 修复不作为 A 的前置依赖。** 它属于备选方法，另设试验；只要主方法不使用其 checkpoint，就可以独立推进。若 A 在 overfit 能恢复而 held-out 长期无收益，先扩训练数据/退化覆盖，再判断是否改走匹配训练的 adapter；不立即叠加多条网络路线。

## 8. 视觉验收与停止条件

所有数值门槛是提前约定的项目决策值，不是预测效果或论文规定。

### P0 链路通过

- 零残差网络应复现 B1：FP32 无损浮点平均 RGB 差 <1e-5；8-bit PNG 比较最大差不超过 1/255。若渲染器存在非确定性先量化空跑误差，再固定容差。
- 用常量残差、棋盘纹理和跨缝测试图检查 UV-V 约定、对应和写回方向；小随机 texel/参数的有限差分与 autograd 验证是必要数值检查。
- 开发样本 overfit：可靠区域 render RGB 误差相对 B1 至少下降 30%，且最终 UV 局部细节肉眼改善。训练内成绩只算链路上界。

### P1 决定是否扩大

- 四个 pilot validation 对象平均 ROI LPIPS 相对 B1 改善目标 ≥5%，至少 3/4 物体方向改善。
- 同时比较 L0/B2；若二者已能达到同等视觉效果，先调整研究假设。
- 全局 LPIPS 恶化不超过 0.002、PSNR 降幅不超过 0.2dB、SSIM 降幅不超过 0.002；point MAE/seam MAE 相对 B1 增量不超过 1/255。必须报告各物体变化，不能只让平均数掩盖严重失败。
- 若训练/validation 都不能改善：先排查数据、几何和表示能力。若仅训练好：查重复样本和数据规模。若画面更锐但文字/条纹更错：查感知损失与观测约束，停止扩训练。
- 明显字符/条纹结构破坏单独列为失败，即使数值通过也不算目标达成。

### 正式报告

- 固定视角与背景的全图、预先选定 ROI crop、固定速度 turntable；不得每个方法挑不同相机。
- 全物体 20-view 官方 LPIPS/PSNR/SSIM，按物体聚合再统计。9 个 test 物体 FID 只作高方差参考，不当主判据。
- 细节 ROI 根据输入/基线确定并在训练前保存；记录表面 face/重心坐标后跨视角一致投影。训练使用的 GT 误差不可用于 ROI 选择。
- seam MAE：同一 3D 缝边两侧颜色差；point MAE：可信输入点处颜色差；同时给有效样本数和覆盖率。
- 盲测分别问自然度、参考忠实度、连续性，左右随机且允许平局。pilot 可做内部筛查；正式人评使用冻结方法，不能根据结果再调参。
- 现有 test 9 个物体全部纳入；希望扩至约 20 个独立评估物体时需先补新数据，不能把 validation 当新 test。评审起点 20–30 人，报告物体与评审聚类依赖下的区间；多帧不是独立样本。
- 人评偏好目标约 60%，并检查区间是否支持超过随机；小样本区间宽时如实报告不确定性。

最终 test 只运行冻结后的全局方案和预先登记对照。若测试失败，保留记录；后续修改须明确新开发轮，不能继续称原 test 未被使用。

## 9. 模块与工作顺序

前三项和单物体 P0 训练器已实现；下表的职责仍是正式阶段目标，不能将存在文件等同于全部完成。当前推理复用训练器的 `--inference-only`，评估使用 P0 专用脚本；独立 `infer_surface_detail.py` / `evaluate_surface_detail.py` 尚不存在。

| 顺序 | 文件或计划接口 | 职责与最小验收 |
|---|---|---|
| 1 | `scripts/export_surface_detail_dataset.py` | 读 split/输入哈希、导出高清 GT 与条件/相机/有效区，train-label 与 input 文件分离 |
| 2 | `pointdreamer/surface_detail_sampling.py` | 构建表面对应、patch↔atlas 映射；恒等/常量/梯度检查通过 |
| 3 | `models/surface_detail/restorer.py` | 共享源 encoder、80ch decoder、零初始化残差 |
| 4 | `scripts/train_surface_detail.py` | 按 variant 切换、loss/梯度日志、相同采样 seed、resume、预算计时 |
| 5 | `scripts/infer_surface_detail.py` | 只读输入、不加载 GT；导出完整静态 mesh/atlas/patch coverage |
| 6 | `scripts/evaluate_surface_detail.py` | 官方指标包装、ROI/point/seam、对照图、结果 JSON |

每次运行保存 resolved_spec.json、split/input hashes、Git commit+dirty diff、版本环境、checkpoint、train_log.jsonl、validation_history.csv、选择理由和 runtime.json。中间结果写到新的 `output/12_surface_detail_v1/<variant>/seed_<seed>/`，原 180/195 缓存只读。

数据建议布局：`datasets/surface_detail_v1/<object>/{input,labels_train,geometry_cache,manifest.json}`；输入导出器应支持不加载 GT 的模式。测试推理通过移除/拒绝 label 目录访问验证其独立性。保存 checkpoint 时记录训练物体列表。

## 10. 已有可复用工具

| 已有工具 | 用途 | 注意 |
|---|---|---|
| `scripts/benchmark_surface_fusion.py:load_fixed_inputs` | 读取固定 mesh/PC/xatlas/camera | 检查当前导出路径及归一化；不继承旧 GT |
| `scripts/train_render_aware_atlas_gate.py:render_atlas` | 固定 UV 的可微颜色渲染参考 | 165 只是参考实现；其 mask/旧 GT/低分设置必须重新审核 |
| `scripts/render_corrected_gso_gt.py` | corrected GT 官方相机渲染 | 支持官方相机，不支持本方案全部新增相机；后者需新导出器 |
| `data/render_meshes.py` | 导出 mesh 的官方 UV 渲染 | `--by kaolin` |
| `scripts/official_per_object_metric_table.py` | 指定方法/GT 的逐物体指标 | 必须显式指定 corrected GT，不使用默认旧路径 |

以下是已有工具的真实接口示例，生成结果后可执行；不代表本次已运行：

```bash
python data/render_meshes.py \
  --rootpath output/12_surface_detail_v1/L3/seed_20260906/official_eval \
  --by kaolin

python scripts/official_per_object_metric_table.py \
  --gt-root datasets/google_scanned_objects/rendered_imgs_vflip_false \
  --pred-root output/12_surface_detail_v1/B1/official_eval/rendered_imgs \
  --label B1 \
  --pred-root output/12_surface_detail_v1/L3/seed_20260906/official_eval/rendered_imgs \
  --label L3 \
  --out output/12_surface_detail_v1/comparison_per_object.csv
```

正式比较前两个 pred roots 必须都只包含相同 test 对象；脚本读取目录并不自动执行本方案 split。需要全量 full54 可视化时可额外导出，但不得混入 trained objects 后称为 held-out 性能。

## 11. 第一批交付物

以下为原定 P0 交付清单；实际完成范围见第 12 节，尤其不将自定义诊断分数代替官方 B0/B1 比较或 P1 预算标定：

1. 四个开发对象的 PC/GT/条件/渲染对齐图和高清源纹理检查。
2. B0/B1 的官方渲染对照，证明分辨率与采样差异可控。
3. surface_detail_sampling 的恒等和梯度数值核验。
4. 四个对象 overfit 后的同位置 crop 与完整 UV 网格。
5. 100 microsteps 的速度/显存报告，据此冻结 P1 共同训练预算。

只有这些成立，才进入 pilot 的独立验证。论文最终可写“可靠融合 + 观测约束细节恢复”，各机制是否作为贡献由 L0/L1/L2/L3/A1/A2 的结果决定。

## 12. 2026-09-06 实际执行记录

结果入口：[完整报告](../../output/12_surface_detail_v1/p0_overfit_v2/summary/README.md)、[训练视角细节](../../output/12_surface_detail_v1/p0_overfit_v2/summary/details.png)、[未训练相机细节](../../output/12_surface_detail_v1/p0_overfit_v2/summary/unseen_camera_details.png)。复现入口为 `bash scripts/run_surface_detail_p0.sh`，使用已安装的 pointdreamer Python 环境及现有 195/180/原始资产。

- 已实现高清数据导出、表面对齐采样、624.7 万参数恢复模型、单物体训练、无标签推理和真实网格重渲染。数据缓存位于 `datasets/surface_detail_v1_p0/`，主结果位于 `output/12_surface_detail_v1/p0_overfit_v2/`。
- 四个预登记的 train 开发物体分别训练 4,000 updates、seed 20260906，各自保存第 4,000 步 checkpoint。只使用相机 0/4/9/14 的 GT 训练；相机 2/5 仅检查同一训练物体的新视角。未读取 9 个 test 物体作本轮训练/结果筛选。
- 训练相机可靠前景 MAE 降幅：时钟 22.1%、红白篮织毛巾 24.7%、茶壶 12.4%、寿司帘 44.3%。仅寿司帘达到 30% 门槛，不能宣称 P0 整体通过；LPIPS 改善及可见细节恢复不能替代这一门槛。
- CPU/CUDA 采样与有限差分、模型零初始化和反向传播、禁止 GT/label 文件访问的真实推理检查均通过。四物体 × 六相机的导出 OBJ 独立重渲染与训练采样最大误差为 2.38×10⁻⁷；网格几何保持一致，改善已写入纹理。
- 当前计时是每物体缓存加载、训练、阶段评估和导出的整轮时间（约 80–87 秒，峰值约 1.4 GiB）；不含一次性数据导出、独立渲染、开发调试及旧失败试跑。正式 P1 的 warmup 后 100 microsteps 预算标定仍未完成。

### P0 与正式规格的差异

P0 使用已有 self_defined 相机的四个训练视角，不是 32 个 Fibonacci 监督相机；训练一次一个 256 patch，没有梯度累积与独立重叠 patch loss，也尚未实现全物体均匀采样、全部 variant 开关或优化器状态续训。源图先几何对齐再编码；RGB 使用 L1，残差幅度为 ±0.5。原始点约束是最近有效 atlas texel 的近似对应；尚无完整点法线/footprint 筛选、连通表面 patch 切分和正式 seam 指标。它是用于定位恢复能力的 P0 模型，不能标成完整 L3。

数据使用输入点云的共同归一化；原生 1024 GT 来自原网格纹理。推理可见性采用重建几何深度与精确 face id，当前深度容差 0.0005（NDC z 单位）。该数值不等同于 GT 对应筛选的世界坐标阈值。诊断 LPIPS 使用可靠前景及裁剪，不能与既有官方 full54 表合并。尚未完成 B0/B1 的完整官方分辨率公平比较、B2/L0/L1/L2/L3 匹配预算消融、人评或 turntable。

### 下一步由当前证据决定

时钟小表盘文字、寿司帘横向绑线仍不完整，时钟背面 view2 的固定局部 ROI 还有轻微回退。独立 GT 直接优化 atlas 的时钟诊断在 300 步达到训练相机 MAE 降幅 83.65%（记录在 `p0_atlas_oracle_clock/`）；这说明当前几何与标签下仍有拟合空间，不能把网络未通过门槛完全归因于几何。该 oracle 依赖 GT 和逐 texel 自由参数，不是可部署方法，不作为主方法成绩。

下一阶段先在同一 train 开发组定位 patch 覆盖、单 patch 训练与整张 atlas 融合的差异，并补齐 formal 对照所需接口；通过 P0 门槛后再冻结 P1 共同预算。H1/H2/H3、新物体泛化以及论文贡献目前均未由本轮 overfit 证明。

## 13. 第二轮执行及准入结果

已完成S/J/O融合对照、G固定权重选区对照、六组岛内锐化与33train/4validation共享模型探索。完整结果和准入说明见[第二轮结论](surface_detail_iteration_results_v1.md)。实际共享数据名单基于几何QA，由原36train中保留33个；原split及排除证据未删除。

J相对S四个训练物体方向改善，额外一致性和选区没有普遍收益。共享point模型平均diagnostic LPIPS改善1.04%，未达到5%目标，也没有明显新物体细节恢复。训练对象诊断仅0.212%改善，不能将有限预算现象说成已证明的纯泛化失败。正式P1/P2未验收，H1/H2/H3仍需充分训练与正式对照支持。
