# 第 3 行 k=3：A2 三循环开发验证

组合：Qwen3.8 W8A8 社区权重、A2、vLLM 0.26、CANN 9.1、TP2、物理卡 2/5。固定变体 `3.act_fn_output_mantissa3_round`。

窗口 `p1-1796193970501534773/effect_shared_mantissa3`，源码清单 `a7e25c82376bf5244c402b1fdfde1f8ae0e079df13add507f1717cc7d3ce3e57`。实机用时 2083.831 秒，exit 0。

独立审查 `experiments/q38_a2_full_20261201/mantissa-a7e2-strict-review.json` 为 PASSED，无 issue。原件映射与完整审查保留在 `evidence/mantissa-a7e2/`。同一 Worker 先 owner A，再 owner B，再同 owner B 关闭后重开；三循环每循环记录 4096 条双 rank 实际命中位置。完整 hidden、logits 和命中指纹分别逐位一致；消费者、OFF/health 和资源恢复通过。

三循环共同指纹：

- logits：`808cfa1df741b75102d957e7b1aef69a69e7ac98c04e57b5bd92ea80ae945c6b`
- hidden：`401dc03f5bb8324b2a985dd5ec4d20e9f897b4a8babafeb6febee576043103e7`
- 命中位置：`78301b8f09650b37b51468a60acb86f7ed05ac90dd0f4bcbfde8e9ef5dfbfa27`

此变体有可观测效果，不记 E0。旧 `3.act_fn_output_fp16_round` 继续作为历史 E0 保留，不借用新变体资格。这次也不替代冻结身份后的最终回归。

抢占与隔离：沿用已授权的卡 2/5 独占窗口；窗口后续 query28 因负责人最新“B8 优先”而取消，记录为优先级取消，不是机制失败。窗口结束 UTC `2026-12-02T07:22:38.967737+00:00`（北京时间 15:22:38），确认隔离已撤销。随后 B8 对照在新窗口、新服务启动。
