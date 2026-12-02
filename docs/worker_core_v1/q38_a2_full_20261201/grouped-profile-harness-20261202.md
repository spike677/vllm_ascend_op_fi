# 同一服务分组接线（开发中）

状态：未冻结；不是最终身份 49 项回归结果。正在运行的三项共享服务试验使用独立快照 9f77d1b801da3eb0dd449d978bfd4537aa9262e8b1bdc5616ff46f84c501452f。之后的工具扩展不追溯算入该快照。

实现位于 experiments/q38_a2_full_20261201/shared_profile_control.py、shared_profile_sites.py、shared_profile_probe.py。每个作业只有一次真实 API server 启动；Worker 组身份在每个机制之间比较。没有模拟 Popen，没有换成新服务后冒充原 Worker。

顺序：initialize（第一次产品 RPC 之前）→ 用真实请求采 canary tokens 和 census → configure 一次 → 每项 select / 缺许可负例 / audit / 安装许可 / A、B、B 三循环 / 移除许可 / audit。所有 profiles 一次设置，继续复用既有 ProductClient、PersistentProductClient、Runtime 和恢复协议。

切换前要求：租约、租户、binding、census、采集钩子、实例上的执行包装均已释放；持久边界已经 drain；KV 活跃 provider 和页面 ticket 不能残留。工具拒绝切换，不替用户清空这些状态。持久 Runtime 只在第一次 RPC 之前安装；普通机制仍走其原有基础路径。

已接线的开发分组：

- effect_shared_text_smoke：18、22、持久 21；正在 A2 验证。
- effect_shared_weight_more：row2 两档、row12；3600 秒。
- effect_shared_kv：row14 八档、row40 两档；7200 秒。
- effect_shared_visual：九个视觉变体；7200 秒。真实 64×64 图片、图片身份和展开的 canary tokens 由现有视觉工具取得。
- effect_shared_communication：入口与原生 HCCL 两档；5400 秒。16 token profile，两个原有本地库均构建并记录 SHA；两项回执文件名不同，不能覆盖前一项。

以上时限在启动前声明，隔离在整窗 finally 中撤销；未经过实机审查的分组不能记通过。B8 和 8K 仍使用各自单项部署，不混入串行 1024 profile。正式全量文本分组和跨进程恢复点仍需在冻结阶段锁定，当前不能宣称 49 项完成。

取证工具 collect_effect_run.py 新增 --effect effect_<名称>.json。它保留该项三个完整循环的标量原件和整份宿主回执，逐件校验引用 SHA，并保留源码清单、job exit 和隔离记录。没有删除或截断原件；其他机制原件留在远端。用已完成的通信原件验证，分项与整窗收集共有八个文件逐字节一致，两种方式独立审查均通过。

39op 的共享入口沿用已通过的非有限值口径：只有 fault 不请求概率 JSON，实际 Worker 记录完整 logits、非有限个数和首个观察边界；OFF/health 恢复正常概率请求。持久 row40 仍要求其既定消费者、页面归属、字节恢复和完整新请求恢复，不能仅凭 NaN 放行。

生产机制和 Worker Runtime 未修改。相对 c6d7f450，生产范围仍只包含已批准的 product_host.py 和 persistent_product_host.py 修复。第 28 行 canonical 单条映射现已获负责人批准并加入；本工具仍验证实际显式路由，不根据显示名推断实现。

跨进程和中断续跑使用 `--run-only` 选择本轮执行项，但 `--mechanisms` 必须保留整个 profile 的完整配置。否则产品部署身份可能随 profile 清单变化，无法作同部署跨进程对照。选择工具只验证子集；最终资格仍需按冻结身份和原件逐项审查，不能仅凭参数跳过未通过项。

负责人已批准跨进程代表项按“类别＋实际部署摘要”补足，原16项仅为种子。最终数量在49项原件齐全后生成；consistency_gate 不放宽。详见 cross-process-deployment-decision-20261202.md。
