# 原生1024渲染固定ROI：次要视觉诊断

本说明登记于正式 M0 训练启动后、查看任何学习组 validation 结果前；它不是训练前预登记。首次计算原生 ROI 分数前已固定80%门槛与公式。目的在于检查最终 1024 PNG 的局部细节；不修改已经冻结的主 LPIPS、ROI、相机资格、33k 晋级或66k规则。工具为 `scripts/evaluate_surface_detail_native_rois.py`。

输入为每个实际导出 OBJ 的 `external_render_qa/view_NNN_{GT,baseline,restored}_1024.png`，与原视觉协议中固定的192像素ROI。不得根据 GT、预测或任何指标重新定位ROI；小物体 ROI 若已有不同尺寸，沿用原JSON，不扩大或缩小。数据只从固定九个 validation 的 `labels_eval/view_NNN.pt` 读取共同可靠 `valid` mask。GT 仅供评价，脚本没有模型推理或训练操作。

在本诊断中固定以下规则：

- `valid_fraction = ROI内共同可靠像素数 / ROI总像素数`。覆盖不足80%时，LPIPS、颜色MAE和gradient MAE均记NA/null，保留覆盖率及原因，禁止记0或按模型结果降低阈值。
- LPIPS采用现有 VGG LPIPS、原生ROI尺寸、RGB转换到[-1,1]，不缩放ROI。无效像素在GT及候选中均填RGB=0.5。此方法使无效内容相同，但LPIPS感受野及mask边界仍可能影响分数；它不是严格逐像素mask的标准LPIPS指标。
- gradient MAE计算RGB的水平/垂直相邻有限差分，再求预测与GT差分之差的绝对值平均。仅保留一对相邻像素两端均可靠的边，两个方向按有效边数合并，每条边按三个颜色通道平均；方向相反或缺失边不可互相抵消。
- 同时报告可靠像素上的PNG颜色MAE。所有图像均为已导出的8bit PNG；量化、GT背景合成及导出链与主指标的浮点512渲染/256感知裁剪不同，数字不能直接替换或混排。
- 六相机均保留逐ROI记录；Spritz view4、5仍属于输入QA不合格相机，不进入次要宏平均，即便局部ROI通过80%阈值。其余相机如果ROI覆盖不足，也标NA。只用相机资格与标签mask决定可用性，所有方法共用同一名单。
- 先平均每个对象可用ROI，再对可用对象等权，明确列 `objects_with_valid_roi / expected_objects=9` 与每对象ROI数。若对象没有可用ROI，保留NA行，不声称完整九对象宏平均。比较方法必须具有相同ROI名单；部分方法尚未产出时只作阶段报告，不能选择晋级者。
- 不为此新增与主表混淆的“视觉胜率”或显著性判断。LPIPS、颜色及gradient差值只辅助解释固定总览，不能单凭高频误差改善断定数字/图案忠实恢复。

调用：

```bash
python scripts/evaluate_surface_detail_native_rois.py \
  --root output/12_surface_detail_v1/broad_architecture_v1 \
  --steps 16500 33000 --methods M0 MQ MB MQB \
  --unsharp-root output/12_surface_detail_v1/broad_architecture_v1/controls/unsharp
```

仅完整方法初步报告可以缩小 `--methods M0`；`--allow-incomplete` 会显示尚未完成的对象/方法，不能补零。CPU 固定两线程；现有训练环境已缓存 VGG权重，脚本不申请GPU。结果位于 `native_roi_diagnostic/step_NNNNNN/`，包括逐视图、对象、宏平均CSV/JSON，输入和协议指纹，mask资格与缺失清单。
