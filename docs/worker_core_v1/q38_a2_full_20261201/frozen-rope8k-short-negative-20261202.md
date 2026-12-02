# 冻结 8K 短请求负例：工具状态误判

窗口 `p1-1796198604789133934`，Qwen3.8 W8A8 / A2 TP2 / 0.26，真实部署 max_model_len=max_num_batched_tokens=8192，短请求 512 token。原 exit 1，墙钟 309.533 秒；不改写失败结果。原件与 SHA 映射保留在 `experiments/q38_a2_full_20261201/evidence/frozen-rope8k-08b1/`，摘要 `frozen-rope8k-08b1-diagnosis.json`。

两个 rank 分别实际观察到 64 次调用，状态为 OBSERVED；eligible、attempted、applied、changed、consumed、restored、failed 均为 0。64 个逐站点事件均写明 `POSITIONS_WITHIN_4096_UNCHANGED`。正常请求与故障开启期间的短请求 API choices 完全相同，disable 的 bytes_restored、resources_zero、canary_exact、restored 全部为 true。

压缩采集器错误地把短请求要求写成顶层 NOT_INJECTED 并要求顶层 reasons 非空。这个变体已经观察到了真实调用，但它们全部不符合位置阈值，理由记录在 sites 中，故实际产品状态为 OBSERVED。修改只在 `row6_product.py` 的采集判定：逐 rank 校验实际调用、全零命中计数、每个站点的明确阈值理由、输出相同及完整恢复。缺 rank、缺站点、未知原因、非零 applied 或恢复失败仍拒绝。

CPU 15/15 通过，记录 `cpu-1796199116108977900.json`。机制和产品冻结 SHA 未变化；8K profile 必须重跑，当前尚无长请求注入通过结论。该失败窗口已解除隔离；不等待本地归档，卡 2/5 已接着运行修正版 B8 窗口 `p1-1796199031479807963`。
