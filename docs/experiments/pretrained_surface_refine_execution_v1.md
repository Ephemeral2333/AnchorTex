# 预训练表面修复 2×2：实施记录 v1

2026-09-07；已获用户授权实施。新结果根为 `output/14_pretrained_surface_refine_v1`，旧12/13实验保持原样。当前状态：27个新模型、统一评价、45模型包及视觉复核均完成。效果存在局部清晰度收益，但没有稳定跨物体改善；见[最终结果](pretrained_surface_refine_results_v1.md)。

## 固定研究问题

P为冻结PiSA-SR修复伪目标，O为原始PLY彩色点的表面测量约束。R00复用195；R01仅O；R10仅P；R11同时P/O。三个新组各9对象、每对象300次atlas更新；R10/R11复用逐字节相同的8张目标图。33对象训练产生的旧MB仅作历史对照，训练预算另列。此轮不训练新的共享神经网络，不宣称直接组合已有模块构成论文创新。

## 落地规格

- 沿用broad固定九对象和原六评价视图，52个合格图像指标；困难视图仍展示。
- 八个优化视角取原fibonacci源相机，半径1.6；重建mesh重渲1024，area下采样512，再由PiSA输出1024目标。几何固定，atlas2048。
- PiSA默认像素/语义双LoRA，空prompt，单步t=1、VAE latent sampling，官方AdaIN色彩校正；每对象视图用稳定seed，保存预测文件SHA。
- 兼容实现采用现有diffusers 0.38/PyTorch 2.8 CUDA12.8，原生SDPA，全图UNet/VAE，BF16；atlas FP32。与官方旧软件/默认FP16分块实现有数值差异，不能叫逐位复现。若显存检查需要改规格，在观察正式验证输出前统一冻结并记录。
- 官方PiSA LoRA由作者Google Drive获取；SD2.1原HF地址实测401，使用Manojb声明从原库克隆的0094d483a120f3f33dafbd187ea4aa60d10de75c存档，来源及逐文件SHA另存。存档来源有披露，不冒称本次直接从Stability下载。
- 已检查PEFT0.9.0官方LoraConfig默认alpha=8、checkpoint rank=4；独立兼容层按scale=2合并pixel/semantic LoRA，并检查所有张量使用和Linear/Conv2d前向代数。
- Adam lr0.005、betas(0.9,0.99)、每通道残差界±0.25；每步1视图，八视图整轮乱序，各组同序列。最终固定步数输出，无GT选checkpoint。
- 先验颜色Charbonnier权重1（epsilon0.001），LPIPS VGG权重0.1；原点观测权重1；大尺度外观权重0.25（32像素块均值）；平坦区残差梯度权重0.05；共享3D边上UV接缝的残差差权重0.05；atlas残差L1权重0.001。颜色/点/平坦/外观按支持与通道归一化，接缝按采样对均值。
- 先验视图损失mask来自重建几何：轮廓腐蚀2像素、视角余弦平方。不用GT、先验RGB或指标筛选视角。flat区域仅由输入RGB差分阈值0.005定义。
- 原PLY经已记录仿射进入输入mesh坐标；最近三角形重心UV、局部点间距footprint、估计法线/距离/边界可信度来自输入。footprint是保守采样近似，不是实测传感器PSF；不把补全source或raw_known当真实测量。

## 执行与结果边界

独立入口 `scripts/run_pretrained_surface_refine.py`；准备/先验/优化分阶段，可在provenance一致时重用完成文件，失败的对象尝试另存而不覆盖。Python文件访问审计禁止labels_train、labels_eval和原GT textured mesh；评价在独立进程、固定优化结束后进行。

输出 `restored_atlas.pt` 保留FP32用于旧口径指标；PNG和标准OBJ供真实查看。标准OBJ沿用经过验证的UV转换，Blender独立导入及24帧转台另验。新评价/包装入口为 `scripts/postprocess_pretrained_surface_refine.py`，记录真实每对象优化元数据，不伪造共享网络训练checkpoint。

同时保存：512输入、1024先验、写回后1024渲染、原点支持统计、拟合前同表面多视图RGB差异。后者是诊断，不等于共享atlas天然颜色一致。

工程试跑仅使用训练集Sushi_Mat检查尺寸/梯度/资源，不以单对象视觉过拟合结果决定是否跑九对象。首轮预计GPU投入上限4小时，安装/下载单列，实际耗时尚待测量。任何“改善”结论需等全九模型与视觉检查完成。

来源：[PiSA官方](https://github.com/csslc/PiSA-SR)、[SD2.1存档](https://huggingface.co/Manojb/stable-diffusion-2-1-base/tree/0094d483a120f3f33dafbd187ea4aa60d10de75c)、[PEFT0.9.0配置](https://github.com/huggingface/peft/blob/v0.9.0/src/peft/tuners/lora/config.py)。

下载依赖不纳入本仓库版本控制，需单独准备：将 `https://github.com/csslc/PiSA-SR.git` 克隆到 `third_party/PiSA-SR`，并 checkout 到本轮使用的 `9c76e12e261d1980148738a0cff41e5e27d18c9f`。官方 LoRA 的 Google Drive 文件 ID 为 `1PWFM5zUd6lNMOyKX64anvUXhKEOCrf8L`，保存为 `pretrained_models/pisa_sr/pisa_sr.pkl`；上述固定版本的 SD2.1 基座放在 `pretrained_models/pisa_sr/sd21_base`。入口 `scripts/launch_pretrained_surface_refine.py` 复核基座权重 SHA，运行溯源记录软件版本；项目原有 `requirements.txt` 尚未覆盖新增 PiSA 运行依赖，启动前须准备本文所述环境。

## 已完成的工程证据

训练集Sushi_Mat十步R01/R10/R11运行成功，输出了可用的静态atlas和标准OBJ。正式输入准备耗时22.24秒；PiSA正式72视图阶段耗时41.37秒，峰值GPU分配5.17GB（十进制）；1032个LoRA张量全部使用，516组A/B合并通过。模型下载及环境接线耗时单列，不算成GPU训练耗时。

正式生成目标前修正了FP32归一化→BF16转换顺序；当时0张正式目标、0个正式优化结果。旧源码及hash保存在新根`provenance/pre_prior_preprocessing_revision`，准备好的几何和原点缓存保持原样。新增总入口 `scripts/launch_pretrained_surface_refine.py` 在恢复时额外复核观测输入来源及prior输入/输出/权重来源，避免仅凭文件存在跳过。
