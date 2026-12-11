# C3：w78 原件审查

026 + Qwen3.8，候选62984cf46，411.378秒。本线首次重试已使用；重建预算未使用。

- Norm 输出增益：256个观测位置通过，实际消费与状态恢复均通过独立审查。
- prefix-cache：无注入业务同提示第二次命中4608 token；完成 clean 后同提示命中0；全部 Worker 审计归零。
- weight.requant_bias：两个 Worker 在写入前拒绝，M2_COMPONENT_IMPLEMENTATION_UNREVIEWED，实际 method_adapters.py 未被组件协议覆盖。
- logits.random：两个 Worker 在写入前拒绝，M2_HEAD_DIRECT_PROJECTION_REQUIRED。两项不算通过，不绕过门禁。

窗口状态是部分通过。结束时无 teardown 失败、无恢复未决；服务和窗口隔离均关闭。server.log 的 EngineDeadError 位于已发出 shutdown/SIGTERM 之后，发生在完成请求、控制与审计后的资源拆卸，不是试验期间引擎退出。

新镜像以相同三个代表项开 w79。当前结论只证明 Norm 这一已准入机制的 prefix 复用与 clean 失效，不能扩展为全部65项均可开。
