# V3 第 3 步：0.26 代表项（负责人 2026-12-09 修订）

此阶段覆盖共享代码和驱动升级的代表路径；交付候选确定后再执行完整 61 项及 L3 要求的代表项三循环。不授予 L3。

每项仍执行基线、正式 inject、真实命中/消费、query、标准 clean、同实例完整 logits 逐位恢复、双 rank 审计。任何恢复失败停止窗口。

| 组件 | 代表名 | 依赖契约（计划覆盖） |
|---|---|---|
| 临时模块 | `norm.output_gain` | C01, C02, C03, C23, C36, C37, C38 |
| 临时模块 | `mlp.contribution_loss` | C01, C02, C03, C23, C36, C37, C38 |
| 量化 | `quant.scale_overestimate` | C04, C05, C06, C23, C36, C37, C38 |
| 量化 | `quant.requant_path` | C02, C04, C05, C06, C07, C23, C36, C37, C38 |
| 权重持久写入 | `weight.requant_bias` | C02, C23, C32, C34, C36, C37, C38 |
| 权重持久写入 | `weight.scale_corruption` | C02, C23, C33, C35, C36, C37, C38 |
| KV | `kv.key_quant.int4.token_post` | C16, C17, C18, C19, C20, C23, C36, C37, C38 |
| KV | `kv.key_quant.int4.token_pre` | C15, C16, C17, C18, C19, C20, C23, C36, C37, C38 |
| logits/采样 | `logits.random` | C02, C09, C23, C36, C37, C38 |
| logits/采样 | `sampling.noise_bias` | C22, C23, C36, C37, C38 |
| 通信入口 | `comm.allreduce_quant.entry` | C23, C24, C36, C37, C38 |
| Native | `projection.input_buffer_swap` | C04, C05, C06, C23, C26, C27, C28, C36, C37, C38 |

没有代表项覆盖的契约：C08, C10, C11, C12, C13, C14, C21, C25, C29, C30, C31。

契约相同不代表其他名字已通过；未执行名字及 F 影响结论见同名 JSON。Prepared、视觉、B8、8K、其他 Native 和其他数值配方没有被这张表自动证明。

按各组已验证启动配置开窗，Native 独立窗口；每窗最多 7200 秒，/home 至少 10 GiB。Native 先核对升级后 ABI/库身份，不重编、不替换旧库、不放宽准入。若不适用，保留原因并报告，不能用别的代表项掩盖。

顺序：V3 新镜像步骤 1–2通过 → 本表 → A2 状态模型。完整回归留到最终交付候选；若之后再改共享代码，影响范围重新计算。所有行目前 PLANNED。
