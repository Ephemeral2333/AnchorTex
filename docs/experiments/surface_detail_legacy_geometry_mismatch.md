# 历史几何对象错配审计

审计日期：2026-09-06。**已确认两例跨物体缓存混用，根因是按对象名前缀匹配后取第一个目录。它不是模型近重复，也不是新恢复网络产生的问题。** 本次只修复入口并做 CPU/文件检查，没有重建、覆盖历史输出或替换历史指标。

| 目标对象 | 实际复制的 180 源对象 | 目标应有的原始 geo SHA256 前 12 位 | 错误 geo SHA256 前 12 位 |
|---|---|---|---|
| `TABLEWARE_SET` | `TABLEWARE_SET_5ww1UFLuCJG` | `42ec2b5cd020a` | `b339e7861e1b` |
| `TWISTED_PUZZLE` | `TWISTED_PUZZLE_twb4AyFtu8Q` | `53f7e82fe072a` | `5e2314297a5e` |

比较的是各运行 `geo/*_untextured/models/model_normalized.obj` 的文件 SHA256。两例的 195 `xatlas_1024.pth` 和全部 **8/8 张补全源图**也与错误源逐字节相同，但 `input_pc.ply` 仍与正确基名的 180 输入相同。正确对象与错误变体的输入点云和 GT mesh 哈希均不同。

两例错误 UV 缓存的 SHA256 分别为 `700de8f688198f33e1111b7b4b0e711ec470e810dfbcb50762e05886b21f35fa`、`53814423e66b74275c101aaed9dfa1f4b255459dc75cc9d82374aba0b46b5efc`。195 最终 OBJ 的重复哈希分别为 `d1731ffc969a9fbc09a65900a4eb13bac14ff6170b55fde25b50463d3be84840`、`7a9bc61b89548c5b9019a179a33856aa01d069b87ece81de3943a4744df4803c`。

## 来源与传播

修复前 `scripts/run_point_anchored_stack.py:82–87`、`scripts/seed_fusion_pilot_from_sync.py:68–75` 使用以下选择：

```python
candidates = list(source_root.glob(f"{name}_*"))
source_run = candidates[0]
```

只读复现时，`TABLEWARE_SET_*` 的首项确实是 `TABLEWARE_SET_5ww1UFLuCJG_sync_ddnm_full54`，`TWISTED_PUZZLE_*` 的首项确实是 `TWISTED_PUZZLE_twb4AyFtu8Q_sync_ddnm_full54`。目录顺序不是可靠的对象身份。

`seed_one` 随后复制整个 `geo` 与源图，并把内部 `_untextured` 目录改成目标对象名，掩盖了错配。`demo.py:932–936`、`959–964` 直接复用已经存在的几何和 xatlas，没有核验它们与当前点云是否来自同一对象。

| 已检查范围 | 数量 | 确认结果 |
|---|---:|---|
| 180 原始源目录 | 54 | 54 个原始 geo 哈希互不重复；本结论不等同于所有几何质量均合格 |
| 185 Surface-Gather full54 | 54 | 恰好上述 2 个对象与正确 180 几何不一致 |
| 193 `sharpen_off / nbf_off / cos_off / conflict_off` | 每组 54 | 每组均为同样 2 个对象错配 |
| 195 `fixed / density / conflict_anchor / footprint` | 每组 54 | 每组均为同样 2 个对象错配 |
| 185、195 conflict_anchor 的 official_eval | 两个问题对象 | official_eval OBJ 与错误 recon OBJ 相同，污染已进入评测输入 |
| 新 `surface_detail_v1_p1` 缓存 | 两个问题对象 | manifest 明确引用错误 195 OBJ；全部已导出视图均 `accepted=false` |

新缓存的可靠 GT 对应覆盖：`TABLEWARE_SET` 为 **0–0.0599%**，`TWISTED_PUZZLE` 为 **1.06–4.97%**。接近 100% 的源视图覆盖不能证明身份正确，因为几何和源图一起来自错误对象。当前工作按已批准的 **33 个 QA 合格训练对象**继续；两例不应进入训练。额外 QA 排除项不自动归因于本次身份错误。

`scripts/benchmark_surface_fusion.py:34–49` 接收指定 `source_run` 后加载该运行的 UV、首个 untextured mesh 和点云，因此会继承已污染缓存，不能据“fixed inputs”自动认定输入属于同一对象。`data/run_evaluation.py:76–90` 仍按完整对象目录读 GT/pred；本次证据指向错误预测资产，不是这里重新按前缀配错 GT。

其他待迁移入口包括 `run_gather_term_ablation.py:113–118`、`seed_gather_with_refined_views.py:54–59`。它们仍保留前缀搜索，但现在共用 `seed_one` 会在复制前明确拒绝错误对象。`export_per_vertex_fusion_features.py:42–47`、`train_render_aware_atlas_gate.py:124–129` 等“前缀匹配后选最短目录”也不满足身份唯一性，后续应迁移；本次未据此推断这些分支的全部旧结果均受污染。

## 本次修复与验证

- 新增 `scripts/run_identity.py`：以**完整对象名＋显式实验后缀**精确解析；缺失时不退回变体，多种允许后缀同时存在时报歧义。
- `run_point_anchored_stack.py` 和 `seed_fusion_pilot_from_sync.py` 改用精确解析。后者新增 `--src-exp-name`，默认 `sync_ddnm_full54`。
- `seed_one` 在任何写入前检查源/目标身份与内部几何目录唯一性，直接调用者也无法再把变体缓存写到基名对象。
- `scripts/check_run_identity.py` 的 9 项临时目录回归通过，包含基名/变体、缺失、歧义、下划线、错误源不改已有输出，以及 mock 的 195 完整入口。真实 54 个源目录也全部通过只读精确解析。报告：`output/12_surface_detail_v1/p0_joint_v1/qa/run_identity.json`。

## 后续修复与论文处理

1. 保留历史 recon、评测图与数值，新增带版本的修复输出。不能只改 OBJ 文件名：要从正确的两个 180 源精确复制**几何、UV 和 8 张源图整套缓存**，重新运行受影响的 185、193、195 分支。
2. 刷新修复版本的 official_eval 模型和渲染、相关 vertex protocol/下游派生缓存，并重新计算 full54 指标。FID 依赖整体分布，不能从旧总分减去两个对象来“修正”。
3. 将历史 full54 结果标为“含两例对象身份错配，等待修复重评”。185 对 180 的几何一致前提在这两例失效；185 与 195 同样受污染也不保证误差抵消。52 个身份一致对象可另做敏感性分析，但不能冒充原 full54 的修复结果。
4. 修复后创建新数据版本和文件指纹，重新导出这两例的新恢复数据，保留旧版本记录；同时给各 seed bundle 记录对象 ID、源运行、PC/geo/UV/view 哈希，未来在复用前核验。

本次代码修复只阻止新的错误选择。已有输出的“already done”机制仍会跳过历史文件，**没有自动修复旧缓存，也没有重跑或改写旧指标**。
