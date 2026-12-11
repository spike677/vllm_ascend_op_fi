# V2-Lite 新镜像修复复验 w87

候选：`p3-core-head-group-20261212`；源码提交 `4cefd1b9d`。窗口耗时 344.80 秒，已关闭，窗口隔离已撤销；周末卡位保护继续。

10 项经原件 SHA、全部 Worker、真实消费者、恢复和审计独立复核通过。通过指注入及恢复证据完整；回答文字是否变化另列，不把通过等同于回答错误。

| 能力 | 审查 | 位置数 | 回答变化数 |
|---|---|---:|---:|
| lm_head.vocabulary_collapse | PASSED | 2 | 0 |
| lm_head.accumulation_precision | PASSED | 2 | 1 |
| activation.bitflip_exponent | PASSED | 216 | 未记录 |
| activation.bitflip_sign | PASSED | 216 | 1 |
| activation.inf | PASSED | 216 | 未记录 |
| activation.precision | PASSED | 216 | 1 |
| activation.random | PASSED | 216 | 1 |
| logits.inf | PASSED | 2 | 未记录 |
| logits.nan | PASSED | 2 | 未记录 |
| logits.random | PASSED | 2 | 1 |

Norm 与激活使用已核对的 MoE 真实消费边界；LM-head 接受与实际 TP group 同一对象的标准 output_reduce_group，仍拒绝陌生包装和不同组对象。

冻结预测不变，首轮失败不覆盖。新镜像最新复验累计为 22 通过、12 失败但已恢复、33 改写前拒绝；预测与结果同粒度相符 54/67。首次结果仍为 9/20/38，相符 41/67。

CPU 评分工具回归 13 项通过。Native HCCL 尚未完成设备验证，w88 已启动旧镜像专用预加载窗口。
