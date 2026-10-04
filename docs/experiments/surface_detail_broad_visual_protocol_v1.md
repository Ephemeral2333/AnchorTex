# 跨物体网络比较：冻结视觉与汇总协议

本协议已于 2026-09-06 在新网络结果出现前冻结。机器可读依据为 [JSON](surface_detail_broad_visual_protocol_v1.json)，SHA256 为 `3e9e90f377a5b176e4771ab6fad6f1fc98e7c5cad32459b889f7bb8251077a3b`。后续不能按模型效果修改分类、ROI、展示相机或指标合格视图。

33 个训练对象和原 9 个 validation 均按冻结划分保留；三例历史训练排除理由仍是身份错配或训练视角不足。没有查看本轮新模型输出，也没有读取 test 效果。原 full54 曾参与历史开发，不能把 validation 或原 test 重新称为从未接触的新测试集。

## 全部对象和视图

全部 validation 采用相机 `0,4,9,14,2,5`，总览入口固定为 view 5，六相机的完整对照全部交付。原四 validation 的 foreground/detail ROI 原样继承旧 pilot 的输入选取记录。新增五个 validation 从 `geometry_cache.base_rgb` 的 195 基线有限差分能量选取 192 像素细节窗口，不读取 GT 或新方法输出。JSON 存有 54 个绝对像素 ROI、输入文件指纹和原始点支持等条件统计。

输入 QA 共有 52/54 合格视角。Spritz_Easter_Basket_Plastic_Teal 的 view 4、5 可靠前景比例为 42.35%、45.27%，低于既有几何 QA 门槛。它们保留原图与诊断值并标红，但不进入主指标；Spritz 物体本身保留，主指标使用其余四个合格视角。其余八对象各使用全部六视角。汇总严格检查每行 `metric_eligible` 与冻结输入 QA 一致，不按输出质量删除视角。

[输入 195 全九对象总览](../../output/12_surface_detail_v1/broad_architecture_v1/protocol/input_195/overview.png) · [输入固定细节](../../output/12_surface_detail_v1/broad_architecture_v1/protocol/input_195/details.png)

## 标签与广度边界

标签通过实际查看上游输入源图 0/2/4/6 登记，描述可见输入内容，不代表可恢复程度，也不是正式字符识别标注。每个对象允许多标签；下表不能再次求平均当作对象宏平均。

| 纹理标签 | train 对象数 | validation 对象数 |
|---|---:|---:|
| 规则织纹或条纹 | 8 | 3 |
| 局部图案或标记 | 10 | 4 |
| 平滑低纹理 | 15 | 5 |
| 非规则自然纹理 | 0 | 1 |

| 几何标签 | train 对象数 | validation 对象数 |
|---|---:|---:|
| 薄结构或片状表面 | 16 | 4 |
| 凹面、分离部件或遮挡 | 21 | 6 |

非规则自然纹理只有 Squirrel 一个 validation 案例，当前训练标签中没有对应实例。局部图案标签也不等于文字足够清晰的测试集。对这些小类只描述案例，不得声称该类别普遍有效。原始点支持、零源区域和仅一个有效源的比例按视角保留为连续输入条件，不能在看到效果后临时选一个“低支持”分界来强化结论。

## 数值判断与视觉偏好分开

先对每对象的输入 QA 合格视图取均值，再对对象等权，分别报告完整九对象、旧四对象子集和每个预登记分组。同时给对象中位数、对 195/M0 的逐对象差值与胜/平/负。视角不是独立样本；多 seed 独立汇总后再报告均值与离散程度。

数值平局绝对容忍为 LPIPS `1e-4`、MAE `1e-5`、点颜色 MAE `1e-5`、PSNR `1e-3`。这些是训练前固定的工程容忍量，不是肉眼可见差阈值，也不是已估计的 LPIPS 重复渲染噪声。重大退化提示阈值对 LPIPS 为 `max(0.005, 10%×参考)`，对颜色/点 MAE 为 `max(0.002, 10%×参考)`；仅触发人工复核，不自动等同显著差异。

33k 筛查只有四组完整九对象评估后才能晋级：M0 必须继续，MQ/MB/MQB 依据九对象宏平均 LPIPS、MAE、点 MAE、参数量依次排序，保留前二。全部指标及参数完全相同则按 MQ、MB、MQB 的固定顺序分配预算。缺失对象或失败 QA 阻止完整宏平均和晋级，不能通过静默删行获得排名。数值晋级只分配后续实验预算，不等于视觉目标已经达成。

人评采用随机左右、隐藏方法名，分别询问清晰/自然与颜色/图案/身份保持，允许平局。当前没有开展人评，脚本不会生成虚假的偏好率。正常锐化如果列入，明确沿用此前旧四 validation 选择的全局参数，具有开发集选择偏差。

## 标准模型和真实转台

定量相机继续 1024 分辨率。用户可打开的模型采用 `viewer_models` 的标准 OBJ UV 约定。独立 Blender 导入逐一检查 OBJ/MTL/PNG、原始几何、材质加载和明确的 1−V 导出关系；不会在渲染时二次修正 UV。legacy 兼容渲染链仅用于与训练指标及固定 ROI 对照，不能单独作为标准 OBJ 正确性的证据。

33k/66k 最终模型生成 24 帧真实标准 OBJ 转台：方位角 0 至 345 度、间隔 15 度，仰角 25 度、半径 3、正交尺度 1.6、512×512 预览、无光照纹理材质、CPU 2–4 线程。16.5k 快照只需标准导入与一帧核验。六个原相机的图像轮播不称为真实转台。所有物体和方法使用相同轨迹；薄片的正反面仍需配合固定六视角细节图查看。

Blender PNG 的 GIF 转台和标准 OBJ 总览由汇总脚本生成，原帧保留。CloudCompare 模型包强制检查全部学习模型的 Blender 导入证据和标准源指纹，保留 OBJ 相邻的 MTL/PNG。本机没有实际运行 CloudCompare GUI。可选 195 基线的转换 QA 与独立导入状态分别登记，不借用学习模型的证据。

## 脚本接口

```bash
# 输入195全9×6总览（只CPU，不读GT/新方法）
python scripts/summarize_surface_detail_broad.py --input-preview

# 四组固定快照；指标/原生1024图必须先完成
python scripts/summarize_surface_detail_broad.py \
  --steps 16500 33000 \
  --unsharp-root output/12_surface_detail_v1/broad_architecture_v1/controls/unsharp

# Blender每个33k标准模型的真实转台
blender -b --python scripts/validate_surface_detail_broad_blender.py -- \
  --steps 33000 --variants M0 MQ MB MQB --turntable --threads 2 \
  --out output/12_surface_detail_v1/broad_architecture_v1/viewer_qa/step_033000

# 合入标准OBJ接触表与GIF，生成最终33k汇总
python scripts/summarize_surface_detail_broad.py --steps 33000 \
  --unsharp-root output/12_surface_detail_v1/broad_architecture_v1/controls/unsharp \
  --blender-qa output/12_surface_detail_v1/broad_architecture_v1/viewer_qa/step_033000/blender_qa.json

# 完整九对象标准模型包（默认4方法×9对象，可另附9个195参考）
python scripts/package_surface_detail_broad_models.py --steps 33000 --include-baseline \
  --blender-qa output/12_surface_detail_v1/broad_architecture_v1/viewer_qa/step_033000/blender_qa.json
```

66k 以 `--steps 66000 --methods M0 <候选1> <候选2>` 处理，Blender 对应 `--variants`。其他 seed 使用 `--root .../seeds/20260907` 或 `20260908`，沿用同一份协议。脚本不会自行训练、推理、下载或修改已有模型。
