# 安装身份、机制身份与包 B 登记方式更正

结论：此前“dcatpfi_tools 在实现身份内，所以包 B 必须与 B.3 合并并重跑49项”的推论错误。身份确实变化，但已有经过审查的版本迁移路径。包 B 前四项按行为等价的独立候选推进；不再强制与 B.3 合并。段1–6保持原计划。

## 当前代码到底绑定什么

以下位置相对本仓库，基线为 r4 源码 a6ddef39，B.2 尚未冻结。

1. `dcatpfi_tools/frozen_identity.py:6` 的 PRODUCT_ROOTS 包括 dcatpfi_tools；`:32` implementation_manifest 计算产品源码/数据、包元数据及三个Native的整体清单。`experiments/q38_a2_full_20261201/freeze_candidate.py:30` 用它产生 implementation_sha256。这不是 ZIP 字节 SHA，也不是单机制闭包 SHA。
2. `worker_extension/formal_registration.py:30` 的 RUNTIME_PACKAGES **同样包含 dcatpfi_tools**，`:34` implementation_identity 对实际安装模块计算 runtime_sha256；`:119`、`:149` 在安装和使用时检查它。因而不仅构建清单包含宿主包，当前正式运行时校验也包含。`dcatpfi_tools/__init__.py:1` 的旧注释不能描述当前正式L3路径；本文先纠正文档，不为改注释触碰正在验证的r4身份。
3. `dcatpfi_tools/records.py:65,75,122–136` 将 L3 和证据绑定 implementation_sha256。实际 r2/r3 的49条L3仍绑定 `2c4d0c83720e37a4cef7413f8558185289685c7eda871a12fe95edaa7ec36755`；r3顶层 implementation_sha256 为 `e22a30d1fc943841db1ef337ba39e6c13ba5f09d901759c41f4f967a976de3d7`。并非把旧证据重新写成新身份。
4. `worker_extension/formal_registration.py:77–92` 校验 reviewed transition、目标实现SHA、审查SHA，以及原L3与source实现SHA一致。`tools/b1_r3/prepare_window.py:17–24` 保留原records，更新顶层runtime/implementation和transition目标及审查SHA。**这才是r2/r3沿用登记的实际发行路径。** 当前r4沿用同一做法，但必须完成其独立实机审查才发行。
5. `dcatpfi_tools/mechanism_identity.py` 的 build/binding_identity/verify_reuse 计算另一种机制闭包与部署绑定，release_sha256只是来源。不能用该模块的存在推断当前49条正式L3已经切成仅绑定闭包：核对实际records没有机制闭包字段。旧 `product_registration.py:20` 的Worker/fault_injection身份也不是上述正式L3的runtime校验函数，不能混用。
6. `dcatpfi_tools/equivalence.py:90–125` 按环境、语义、问题、采样、独立进程、hidden/logits/命中指纹及恢复判断等价。它不会因为文件名属于宿主就自动放行，也不自行授予资格。`:34–85` 的通用逐项最终版本计划及 `release_chain.py:44–46` 并不等于“任意改动抽查四项即可”。r3/r4的代表项范围是已批准的特定发行影响审查，不能机械推广到全部宿主变化。

## 按实际行为决定登记方式

| 改动 | 条件与证据 | 登记/发行安排 |
|---|---|---|
| 显示、固定索引 | 原JSON、命令、目标、准入、生命周期及Worker/机制/Native字节不变；原件回放、CPU、安装与代表项实机等价 | 更新安装身份，保留原L3，经reviewed transition迁移；不因SHA变化自动重跑49项 |
| list能力缓存 | 缓存只作展示，部署/进程/身份变化失效；inject仍检查实时身份与准入；不得缓存许可或开启结果 | 证明上述行为不变并做失效/漂移负例和实机等价后，可走独立迁移 |
| 单控制socket、部署query | 机制名分派、owner隔离、返回码、聚合计数、失败/恢复语义不变；并发控制不能误操作另一会话 | CPU路由/互斥/错owner负例及普通、持久、Native代表实机；行为不等价则不能沿用 |
| 启动只做能力摘要 | 只延迟检查时点，完整可信检查必须在首次使用前完成，失败项不拖垮其他项；无许可/身份漂移仍拒绝 | 需额外验证首次使用、进程重启、单项失败隔离；满足后独立迁移，否则列为行为变化，重新确定回归范围 |
| B.2恢复校验迁移、Worker请求归属、持久预算和失败恢复 | 生命周期和Worker行为变；“49机制文件未变”不足以证明整体行为等价 | 新身份共享路径验证+49项单循环含恢复校验+新L3，全部通过才冻结 |
| B.3 N-rank/TP通用化 | Worker组、分片、准入语义变 | 4-rank CPU模拟+TP2回归；新版本重新登记。TP4未实测不授正式资格 |
| 持久query分页 | 修改Worker协议，需证明游标、遗漏/重复、恢复及clean独立性 | 不纳入纯宿主包B；随后续修改Worker的版本统一验证，不临时塞入正在推进的B.2 |

## 包 B 的安排

段7③仍在独立分支先做CPU，不打未经验证的标签，也不修改B.2身份。前四项按照本表形成影响分析和代表项计划，完成等价性门禁后可以独立发行，无需等B.3。快照分页另排Worker版本。若CPU或实机发现某项改变准入、生命周期或执行语义，明确报告该项，不能只靠“宿主文件”标签把它判成等价。段1–6继续，黄区LATEST不变。

另纠正对照行号：r4当前第7行已改为MLP，单列新结果；14、30（旧文中的18 under4）和40才与r3相同机制逐位对照，不把旧input_gain效果当作MLP的等价证据。
