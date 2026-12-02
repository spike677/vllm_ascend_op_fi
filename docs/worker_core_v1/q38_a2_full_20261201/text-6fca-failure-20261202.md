# 文本最终回归：LM-head 消费证明失败

组合：A2 / Qwen3.8 W8A8 / 0.26 / CANN 9.1 / TP2，卡 2、5。产品冻结身份仍为 `730b2e9b5c341c41f56f0873cc924a7d4ada94be4071c24bec6b3b58b0352c9d`，未改产品。

原窗口 `p1-1796210748604887467`，源码清单 `6fcaa72a82ae9cad3095f06316d61427582fb5993dd345899c3dfbd972cded1e`，总耗时 1277.492 秒，exit 1。2026-12-02 19:47:21（北京时间）结束，隔离监控已撤销。

| 首批项 | 实际耗时/秒 | 原件结论 |
|---|---:|---|
| external.row2_faulty_requant | 168.544 | 三循环已完成；缺服务收尾，不通过最终审查 |
| external.row14_int8_token_post | 246.071 | 同上 |
| external.row40_in_block | 307.710 | 同上 |
| external.row24_exponential_noise | 133.670 | 同上 |
| external.row12_lm_head_weight | 30.715 | fault_tf 中引擎退出，失败，不作为耗时样本 |

Worker rank0/rank1 的直接异常均为 `lm_head_provider.py:104` 的 `LM_HEAD_SAMPLER_VALUE_READER_UNPROVEN`。`FullNormConsumerMode` 没能给出该次采样的完整区域读取证明，provider 抛错，引擎退出；之后 disable 和失败审计均无法连接。不能把这个错误直接写成“实际消费者没有读取”，也不能声称恢复已通过。

本次独立审查把前四项全部记为 NOT_PASSED：缺少服务 closing 原件。没有沿用前四项为正式资格。LM-head 单项保持未登记，L3 的非词表 owner 合法零写入修复与本次采样消费证明错误是两个不同问题。

35 个 JSON 原件共 438163675 字节已经拉回，另保留完整 Worker 日志、控制器日志和 isolation.jsonl。原件索引在 `evidence/text-6fca-failure/sources.json`、`log-sources.json`；提交的摘要见 `text-6fca-failure-review.json` 和 `text-6fca-first-four-review.json`。

固定镜像只读源码核对：runner sample_tokens 把 execute_model_state.logits 交给 _sample；AscendSampler.greedy_sample 的普通路径使用 logits.argmax。强制参考解码按既有工具契约不请求 API logprobs。仍需确认本次未观测到读取的直接原因，不能仅从源码推测定性，也不放宽消费者守卫。

已在新 Worker 窗口 `p1-1796212129382567119` 重跑其余 35 项，保留完整 36 项部署配置，仅通过 --run-only 跳过待定位的 LM-head。新源码清单 `f7d95d5af6c622c4144401a8eceed314297df399e9fc35d81675862ab91e6e82`，产品身份不变；新增的是离线原件传输工具，未改变采集与机制。前四项从头重跑，不借用失败窗口结果。

以前四项的平均 214.0 秒粗估，35 项约 125 分钟，尚不含特殊项的波动与最终审查；这是文本实测外推，未使用 B8 耗时。第五项没有完成，因此不能报告“前五项均通过”。
