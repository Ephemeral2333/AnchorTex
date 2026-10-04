# 标准 OBJ 查看器 UV 导出勘误

日期：2026-09-06。

**旧 CloudCompare 模型包存在 UV 方向错误。** 用户打开上一版 P0 时钟后看到钟面错位和下部条纹；在 Blender 5.0.0 的标准 OBJ 导入中复现了相同映射问题，将 UV 的 V 坐标翻转一次后恢复正确映射。这是导出约定问题，不能归咎于用户的视角、材质开关或模型本身不够清晰。

修正入口：[标准 OBJ 模型包](../../output/12_surface_detail_v1/cloudcompare_models_v2_fixed_uv/README.md)。导出脚本：`scripts/export_surface_detail_viewer_models.py`。旧包 `cloudcompare_models_v1` 已标记弃用，原 OBJ、PNG 和 ZIP 保留。

## 已确认根因

当前环境的 Kaolin OBJ 导入实现 `/home/liyh/anaconda3/envs/pointdreamer/lib/python3.10/site-packages/kaolin/io/obj.py:296` 在读入 UV 后执行：

```python
uvs[..., 1] = 1 - uvs[..., 1]
```

项目 [camera_utils.py](../../utils/camera_utils.py) 第 425 行通过这个导入器读取 OBJ，在第 438 行使用其 UV，随后在第 517–518 行依据 `texture_flip_v=True` 再次翻转 V。PNG 加载没有同步翻转。

设原 OBJ 的 V 为 `v`，PNG 按图像从上到下存储：

| 路径 | 加载后的 V | 最终读取 PNG 的纵向位置 |
|---|---|---|
| legacy Kaolin + 项目默认纹理采样 | `1-v` | `v` |
| 标准 OBJ 查看器读取旧交付文件 | `v` | `1-v` |
| 标准 OBJ 查看器读取修正副本 | `1-v` | `v` |

因此内部实验图和标准 OBJ 查看器显示的是不同纹素映射。数据导出 [export_surface_detail_dataset.py](../../scripts/export_surface_detail_dataset.py) 第 227 行也使用同一个 Kaolin 导入器，并将其插值 UV 存入几何缓存。缓存采样与重新导入 OBJ 的 QA 共享这一转换，因此原 QA 没有发现该错误。

旧 P0 导出 [train_surface_detail.py](../../scripts/train_surface_detail.py) 第 355–359 行和新实验导出 [train_surface_detail_study.py](../../scripts/train_surface_detail_study.py) 第 214–217 行都复制原 OBJ / MTL 并写出内部 atlas，没有转换成标准查看器所需的 UV 方向。

## 独立证据与排除项

- [逐元素 Kaolin 导入审计](../../output/12_surface_detail_v1/viewer_mapping_audit_v1/kaolin_import_qa.json)：手工解析实际 OBJ，再与当前 Kaolin 导入结果对比，覆盖 195、P0 v2、J、旧包 P0、旧包 J 五个时钟文件。顶点、三角形索引、逐角 UV 索引和 U 全相同；Kaolin V 精确等于 `1-原始V`，最大误差为 0。Kaolin 的 `map_Kd` 与 PIL 读取的原 PNG 逐像素完全相同。证据记录了实际依赖版本与源码 SHA-256。
- 五个时钟 OBJ 的 SHA-256 相同，UV 全在 `(0,1)` 内；两个旧包时钟的 PNG 与各自实验源文件字节相同。文件复制、索引越界和纹理图片损坏没有得到证据支持。
- [Blender 同视角两列对照图](../../output/12_surface_detail_v1/viewer_mapping_audit_v1/blender_mapping_comparison.png)：左列为标准导入旧文件，右列为翻 V 后映射；使用同一网格、相机和 emission 材质，以免灯光造成额外解释混淆。[纯灰几何图](../../output/12_surface_detail_v1/viewer_mapping_audit_v1/blender_clock_v1_gray.png)另存，未放入这张两列对照图。
- [原标准导入图](../../output/12_surface_detail_v1/viewer_mapping_audit_v1/blender_clock_v1_standard.png)、[翻 V 后图](../../output/12_surface_detail_v1/viewer_mapping_audit_v1/blender_clock_v1_flip_v.png)、[Blender 版本与网格记录](../../output/12_surface_detail_v1/viewer_mapping_audit_v1/blender_probe.json)、[复现脚本](../../output/12_surface_detail_v1/viewer_mapping_audit_v1/blender_probe.py)均保留。

这里的独立查看器证据来自 Blender；不将它表述为已经在 CloudCompare GUI 中完成实测。相同材质名本身不是此次已确认根因。

## 修正范围与使用约定

标准交付副本只将 OBJ 中每条 `vt u v` 的 V 写为 `1-v`，PNG 保持逐字节不变，几何顶点、三角形连接与逐角 UV 索引不变。MTL / 纹理引用可为独立交付命名；以新包清单为准。这是对原实验纹理映射的兼容性转换，不是重新训练或新的视觉质量提升实验。

**修正后的标准 OBJ 如果重新进入当前项目的 `render_textured_mesh`，必须显式使用 `texture_flip_v=False`。** Kaolin 导入已执行坐标转换，不能再次套用旧默认值。不要把修正副本混回依赖原 OBJ 指纹和 legacy UV 的历史训练缓存；需要重建缓存或重新评价时应另建明确版本。

原实验 OBJ、训练缓存、checkpoint、指标、PNG、源码快照和旧模型 ZIP 保留，不覆盖历史证据。此次模型交付修正不自动修复其他历史导出或改写既有训练实验。

## 对此前结论的限制

此前 S/J/O/G 的 96 视角、共享四组的 96 视角和选中锐化的 24 视角，共 216 视角检查，应称为 **legacy Kaolin 约定下的网格重读与缓存采样一致性 QA**。原报告使用“独立渲染”容易让人误认为已跨查看器验证，现予以更正。

原 LPIPS、MAE 和对比图保留为原诊断协议结果；很小的渲染一致性误差不能自动证明旧标准 OBJ 交付模型的质量。修正包能消除已定位的纹理映射错误，但共享模型尚未显著恢复独立对象细节、P0 尚未整体验收等研究限制仍然存在，不能因修复导出而改称研究效果已达标。

## 标准导出副本的最终复核

16 份实际修正 OBJ 已由 Blender 5.0.0 标准导入，未在新模型渲染时修改 UV；材质/PNG 加载、逐角 UV 和旧新导入几何一致性均通过。见[批量 QA](../../output/12_surface_detail_v1/cloudcompare_models_v2_fixed_uv/viewer_qa/blender_qa.json)、[16 模型联系表](../../output/12_surface_detail_v1/cloudcompare_models_v2_fixed_uv/viewer_qa/standard_import_contact_sheet.png)和[实际修正前后时钟](../../output/12_surface_detail_v1/cloudcompare_models_v2_fixed_uv/viewer_qa/clock_export_before_after.png)。

新导出 V 使用十进制补数，Blender 内翻旧 UV 则使用 float32；两版时钟相同相机渲染的差异最多为一个 8 位色阶，分别 22、23 个像素不同，不声称逐像素严格一致。粉毛巾旧/新均被 Blender 从原 10000 面导入为 9999 面，文件中的几何和面索引未改变。这些导入细节已记录于 QA；CloudCompare GUI 仍未在本机实测。
