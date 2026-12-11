# B：Qwen4 实测与未完成边界

| 顺序 | 项目 | 当前结论 | 读取与恢复证据/剩余工作 |
|---|---|---|---|
| 1 | INT8 weight.requant_bias | 当前选点不适用 | 实际 o_proj 为 BF16 unquantized，不能把 INT8 机制泛化冒充通过 |
| 1 | LM-head 指定词表权重 | w60 通过 | 所属 rank 写入并恢复 12288 字节，非所属 rank 合法零写；本题回答不变 |
| 2 | HC/Norm、MoE 激活代理 | 已实现候选，实机未闭环 | w64 初测、w65 重试、w66 重建均拒绝；预算耗尽。CPU 修正不是实机通过 |
| 3 | logits Inf/NaN/random | w62 通过 | 三个命名变体分别验证，原件和恢复独立审查；不把非有限输出记成 API 合法概率 |
| 3 | LM-head 累加精度 | w63 通过 | 采样帧计数、通信搬运后的数值消费者与输出影响完成验证 |
| 4 | QSA 量化 projection | 已实现候选，实机未闭环 | w67/w68/w69 均在 arm 前拒绝。最后为 method_adapters.py 来源固定缺口，CPU 已修；本线预算耗尽 |
| 4 | QSA 主 KV、indexer 状态故障 | 尚未实现适配，不是天然不适用 | 两条 writer 分支、raw-key 环形槽/位置字、selector 与 GBSA 消费关联仍须实现；现有全状态 reset 不能替代故障证明 |
| 5 | GDN 递归状态故障 | 尚未实现适配，不是天然不适用 | conv/SSM、prefill/decode 分支与逐请求 state index 的故障边界仍缺；原位重置已有证据 |
| 6 | 第13行 router 噪声 | 尚未实现适配，不是天然不适用 | gate 实际在 AscendMoERunner 内；外层 router_logits 是 hidden_states，不可当作浮点路由分数。仍需生产→top-k→dispatch 关联 |

只把原件完整且独立审查通过的结果列为通过。当前未新增资格、标签或 LATEST。预算用完的验证线不再自动重启；其余事项按周末冻结计划继续。
