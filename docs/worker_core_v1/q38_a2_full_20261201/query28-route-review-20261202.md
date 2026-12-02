# 第 28 行显式名称映射

负责人已批准单条映射并回归。`external.row28_legal_query32_proxy` 映射为 `28.fia.query_partition_proxy`，生产改动仅在 approved_external_names.py 增加该条目。机制文件、计算、租约和生命周期均未改。

实际执行继续使用 ExternalFaultConfig 和经过源码 SHA 审核的 ExternalSite；普通 FaultConfig 仍按原目录限制拒绝该外部站点。这不是放开旧 legal_tiling 或 denominator_replay。旧别名的站点登记与查询现在统一解析到同一个 canonical key，未知名称仍拒绝。

CPU 已验证旧别名、新显式名称、真实站点表检索以及未知名称拒绝。首轮测试错误地要求普通 FaultConfig 也可执行，已修正为要求它继续拒绝，并保留失败记录。

工具随之调整：原 row28_product.py 的 profile/许可名称改为 canonical 名；共享服务 effect_shared_query28 使用同一名称执行 A/B/B，随后在原服务上通过实际 Unix socket 和 dcat 命令完成 list/show/inject/query/clean 及重复操作负例。此文不宣称实机已通过，回执到达后另登记。

最终回归不再有这项批准阻塞；仍需新源码的实机三循环、dcat 握手与冻结身份验证。
