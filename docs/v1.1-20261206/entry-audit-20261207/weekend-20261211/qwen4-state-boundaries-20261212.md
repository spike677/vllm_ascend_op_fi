# Qwen4 下一批状态边界

依据固定新镜像的实际源码，逐个符号、文件 SHA 和行号见 `qwen4-state-boundary-review-20261212.json`。这是开发边界清单，不是注入通过记录。

| 项目 | 已确定的实际边界 | 仍需实现和验证 |
|---|---|---|
| HC / Norm 代理 | `mix` 输出三元组；`combine_and_mix` 存在独立 NZ 分支 | 只能把 mixed 输出的扰动称为代理。保留 residual、injection 权重，并证明下一 attention / MoE 的真实消费；普通 `forward` hook 不覆盖此方法 |
| QSA 主 KV | 独立 cache update，或 indexer 的 pack-and-store；GBSA 消费 | 两条写入分支都要覆盖。按请求核对 token 行、实际槽、块表和选中索引；不得把普通 attention writer 接口视为等价 |
| QSA indexer | raw key 环形槽、位置字、compressed key、LightningIndexer 选择 | key 与位置字分开；压缩比例和槽位归属明确。证明被选择器读取及选择变化，再关联 GBSA。后续合法环形写入不能被旧快照覆盖 |
| GDN 递归状态 | convolution 与 SSM 两类状态；prefill/chunk、decode/fused recurrent | 逐请求 state index 与读写边界绑定。此前全状态清零及恢复验证不能代替故障有效性验证 |
| 行 13 router | `AscendMoERunner` 内部 gate 产生浮点分数 | 外层参数 `router_logits=hidden_states` 不是路由分数。需覆盖普通及 overlap gate 路径，连接同一步同一层的 top-k、dispatch 行及专家结果 |

现有证据只证明 QSA/GDN 的原位重置路径能完成，不能据此宣称这些状态故障已实现。清单中的缺口均记为“尚未实现适配”，不把有真实计算边界的模型标成天然不适用。

实现继续使用同一源码组合证明和运行时门槛。A4 已单独冻结，随后完成 V2-Lite/GLM 双镜像观察与评分；此表保留 Qwen4 的未实现边界，不把后续其他模型通过项扩展为 Qwen4 资格。
