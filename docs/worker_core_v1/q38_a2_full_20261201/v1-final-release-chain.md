# v1 最终发布证据链实现

本文解释 `v1-effective-task.md` §3 的实现，不改变验收规则。当前只有 CPU 验证，尚无 RF 实机最终复核记录，不据此登记通过。

L3 仍以最终发布的 implementation_sha256 登记。新增可选 `release_chain` 原件引用，schema 为 `dcat.release_chain.v1`。没有该字段的历史记录继续走原有三循环加同发布跨进程检查。

链内保存下列带 path/sha256 的原件引用：

- `acceptance_record`：原发布下的完整待登记记录。原实现、部署、review、admission、census 和三循环原件都保留原身份。重新执行原有身份、两 owner、逐 rank 负例、消费者、恢复和三循环检查，不接受一行 PASSED 替代原件。
- `acceptance_environment`、`final_environment`：各自绑定原发布或最终发布及部署 SHA；比较硬件、驱动、固件、CANN、torch/torch_npu、vLLM/vllm-ascend、模型 config/量化描述/全部权重索引、TP、eager、profile、部署参数和 range。
- `final_cycle`、`final_product_effect_raw`：最终发布新 Worker 进程的一循环标量及产品原件。核对逐 rank 计数、消费者、字节恢复、资源清零、金丝雀、detach 和原件关联；完整 logits/hidden/命中指纹必须精确一致。
- `final_service_closing`：使用服务级基线时必需，验证真实收尾原件。
- `semantic_review`：绑定机制、原/最终实现、两侧语义 SHA 和 `source_comparison` 原件，结论必须为 UNCHANGED。语义变动必须回到该项三循环，不能套用本链。

最终记录的 census 必须来自 RF，不能复用原发布 census 冒充最终选点；实际目标名也必须与原验收一致。

只有原验收已经在 RF 下通过，才允许额外引用 `representative_acceptance_record` 和 `representative_environment`：代表必须是同一故障类、同一实际部署和 RF 发布，并重新核对其完整验收原件。旧发布通过项不能借代表项替代自身的 RF 一循环。

链内不允许嵌套链或递归借资格。所有引用都校验文件 SHA；不改写原验收的 implementation、admission、计数或恢复证据。最终计划仍先选持久区和临时站点试点，指纹不一致先定位，不自动重跑全部 49 项。
