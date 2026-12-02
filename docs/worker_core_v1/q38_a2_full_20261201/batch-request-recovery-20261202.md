# B8 恢复证据：按真实请求逐位比较

组合：A2、0.26、CANN 9.1、Qwen3.8 W8A8、TP2、卡 2/5。本记录是开发验证，不授予最终登记资格。

## 已确认的旧运行失败

运行 p1-1796191793771246000，源码清单 c2f0e7f3068a6f76d2407afc399c290be20bb9d52e34cb114ab00be42a70d2f2，B8 用时 578.87 秒。scope0 恢复通过，scope1 的 B8 OFF 在 PUBLIC_FULL_RECOVERY_NOT_EXACT 停止；后续 k=3 未启动。两 rank 的失败后审计均为零租约、零 owner、零 binding、零 wrapper，隔离已撤销。

scope1 的 normal/health 有 5 次前向，logits 行数为 1/8/8/8/7；OFF 有 6 次，为 1/6/8/8/7/2。旧工具直接比较整批张量 SHA，批次划分不同就会失败。旧原件没有逐请求的完整行指纹，因此只能确认这项证据口径不充分，不能据此断言数值无差异，也不能把旧结果改为通过。完整失败记录见 experiments/q38_a2_full_20261201/batch-c2f0-failure-review.json。

## 本次只读工具调整

从真实 runner.input_batch.req_ids 与 runner.requests 读取请求归属，以 prompt token 序列摘要关联同一道题，以真实 output_token_ids 长度关联生成位置。采集每个请求的完整 hidden 区间和完整词表 logits 行，包括形状、dtype、SHA256、有限性；保留原整批指纹及实际调度记录。

比较只排除临时请求 ID、批次序号和批内偏移，不排除任何数值指纹。必须覆盖 8 请求 × 4 位置、两个 rank；请求丢失、重复 prompt、hidden 区间缺口或重叠、padding/chunk 无法证明、hidden 与 logits 的请求映射变化均拒绝。每个阶段仍必须实际出现 B8。任何逐请求数值差异仍判失败，没有容差、底噪或均值豁免。

只改实验采集与 CPU fixture；不改产品机制、恢复生命周期或登记门禁。历史缺少行关联的原件仍只能按原先整批完全一致审查。

CPU：514 项，512 通过，2 项按既定理由跳过。包含不同真实请求装批下全量切片比对，以及隐藏值变化、缺行、错归属、重叠、错误形状的拒绝测试。677 个 CPU/NPU 共有文件 SHA 一致，详见 batch-request-cpu-npu-match.json。

新实机窗口 p1-1796192899363959813，源码清单 a7e25c82376bf5244c402b1fdfde1f8ae0e079df13add507f1717cc7d3ce3e57。已结束，940.523 秒，exit 2，隔离已撤销。两个 owner 的按请求恢复通过，但三循环 EFFECT-RAW 指纹不一致，整体 NOT_PASSED。正在按负责人新决定做从未附着故障的服务对照；详见 freeze-compression-status-20261202.md。
