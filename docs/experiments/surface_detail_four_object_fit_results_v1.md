# 四物体共享训练结果：预算有效，结构细节仍未学好

日期：2026-09-06。状态：一次连续 8,000 步训练、三个预登记快照评估、72 个 legacy 渲染视角核对、12 个标准 OBJ 的 Blender 导入、四对象无 GT 推理核验、CloudCompare 模型包均已完成。

**增加训练预算确实改善了红毛巾和寿司帘的可见纹理，但时钟数字和茶壶标签仍然模糊。** 这轮确认了共享模型能恢复部分规则重复纹理，尚未达到已有单物体 J 的拟合程度。全部四物体均参加训练；本轮没有新物体验证，不能据此确认泛化效果。

## 直接看结果

- [完整模型对照](../../output/12_surface_detail_v1/shared_four_object_fit_v1/summary/overview.png)、[固定细节对照](../../output/12_surface_detail_v1/shared_four_object_fit_v1/summary/details.png)、[同物体新相机细节](../../output/12_surface_detail_v1/shared_four_object_fit_v1/summary/heldout_view_005_details.png)。
- [三个阶段和基线的标准模型包](../../output/12_surface_detail_v1/shared_four_object_fit_v1/cloudcompare_models.zip)、[逐模型入口](../../output/12_surface_detail_v1/shared_four_object_fit_v1/cloudcompare_models/README.md)。共20份，包含195、单物体J、共享2k/4k/8k。完整复制OBJ/MTL/PNG；同物体坐标重合，切换显示比较。
- [完整指标与阶段说明](../../output/12_surface_detail_v1/shared_four_object_fit_v1/summary/README.md)、[损失曲线](../../output/12_surface_detail_v1/shared_four_object_fit_v1/summary/training_loss.png)、[目视复核](../../output/12_surface_detail_v1/shared_four_object_fit_v1/visual_review.md)。

## 固定预算结果

协议在新训练前写入[四物体拟合协议](surface_detail_four_object_fit_protocol_v1.md)，并随实际源码保存于运行目录的 `provenance/`。同一个网络连续更新8,000次，在2,000、4,000、8,000步各保存快照；没有根据评价成绩挑选权重或改变训练配置。

| 方法 | 每物体更新数 | 六视角宏平均LPIPS↓ | 相对195改善 |
|---|---:|---:|---:|
| 195 | 0 | 0.104395 | 0.00% |
| 单物体J | 2,000 | 0.054375 | 47.91% |
| 共享2k | 500 | 0.101918 | 2.37% |
| 共享4k | 1,000 | 0.085354 | 18.24% |
| 共享8k | 2,000 | 0.075241 | 27.93% |

| 物体 | 共享8k LPIPS改善 | 独立J LPIPS改善 | 目视判断 |
|---|---:|---:|---|
| 时钟 | 3.13% | 48.25% | 数字仍破碎模糊，远未达到J |
| 红毛巾 | 32.74% | 50.44% | 织纹可见、斑驳减少，仍不均匀 |
| 茶壶 | 2.80% | 10.40% | 底部标签不可读，整体变化很小 |
| 寿司帘 | 56.45% | 69.85% | 竹条边界更连续，绑线和毛边仍弱于J |

共享8k的宏平均MAE改善为 **15.90%**；训练相机LPIPS改善 **30.42%**，同训练物体保留相机改善 **21.98%**。以宏平均LPIPS计算，共享8k达到了195到单物体J改善量的约 **58.28%**；这个比值是本轮描述性拟合参照，不是预先定义的论文验收门槛。

指标沿用共同可靠前景和裁剪的VGG LPIPS诊断协议，不与官方full54数字混用。四物体P0/P1的56个对应张量文件一致；本轮采用P0缓存，训练仅使用0/4/9/14相机，2/5仅评价。共享8k与各独立J的每物体更新数一致，但网络参数共享、总优化器轨迹及逐对象采样序列不同，不能称完全相同优化过程。

## 导出与检查

- 正式训练与纯推理入口会同时写出内部 `models` 和标准 `viewer_models`；用户查看入口为后者。标准转换只修改OBJ的V坐标为1−V，PNG、MTL与几何保持原样，拒绝对已转换模型重复处理。实现见 [surface_detail_export.py](../../pointdreamer/surface_detail_export.py)。
- [Blender QA](../../output/12_surface_detail_v1/shared_four_object_fit_v1/viewer_qa/blender_qa.json)：12份新阶段模型由Blender 5.0.0标准导入，材质/纹理路径及逐角UV均通过；未在渲染时修正UV，每份10,000三角形完整保留。[联系表](../../output/12_surface_detail_v1/shared_four_object_fit_v1/viewer_qa/contact_sheet.png)。本机没有运行CloudCompare GUI。
- [无GT推理审计](../../output/12_surface_detail_v1/shared_four_object_fit_v1/pure_input_audit/no_label_audit.json)：四对象共521次Python文件打开、33次张量读取，禁止标签/GT读取次数为0；[24文件SHA核对](../../output/12_surface_detail_v1/shared_four_object_fit_v1/pure_input_audit/equivalence_qa.json)全部与8k正式评估的legacy/standard OBJ、MTL、PNG一致。
- [结果关联与比较QA](../../output/12_surface_detail_v1/shared_four_object_fit_v1/summary/comparison_qa.json)：检查真实checkpoint步数/SHA、配置、连续8,000条日志及准确曝光次数、共同六视角/基线/ROI，全部通过。内部72视角是legacy Kaolin缓存一致性；独立查看器验证由前述Blender另行承担。
- 训练用时约6.9分钟；评价及原生渲染另计。这是本机这次运行记录，不是方法延迟排名。原实验数据、checkpoint和历史数值保持不变。

## 后续判断

本轮给出的证据比上一轮33物体低预算探索更清楚：共享网络已经学到部分重复纹理，训练预算不足是此前弱结果的一个值得重视的因素；但仅增加到每物体2,000次更新，仍不能让时钟接近其单物体结果。时钟最后200次更新的训练损失分项也基本没有明显下降，见[训练损失诊断](../../output/12_surface_detail_v1/shared_four_object_fit_v1/qa/training_fit_loss_diagnostic.json)。不同阶段采样patch不同，损失均值只作辅助解释。

目前不直接扩大为33物体正式实验。下一项应保持四物体与相同8k预算，诊断各物体对共享参数的梯度与损失尺度，再比较按物体平衡监督的单一改动。对象间梯度冲突、损失不平衡、条件表达不足都仍是假设，不能把它们写成这轮已证实的原因；也不能因局部织物变好就宣称研究创新已成立。
