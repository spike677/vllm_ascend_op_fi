# Qwen4 真实权重窗口中止复核

以下均为北京时间。各次均未执行注入，不能解释为机制拒绝、恢复失败或测试通过。原件在 124 同名证据目录和本地归档，复核文件包含 SHA256SUMS.json 和 startup17.jsonl 的 SHA256。

| 窗口 | 首次观测到信号 9 | 位置 | 容器内 Worker PID | 证据 |
|---|---|---|---|---|
| qkv-r4 | 19:36:04 | 首次预热，随后 HTTP 500 | 271、272 | [复核](dcat-blue-1214-q4-qkv-r4-review.json) |
| qroles-r3 | 19:41:42 | 模型初始化 | 278、279 | [复核](dcat-blue-1214-q4-qroles-r3-review.json) |
| qroles-r4 | 19:50:57 | 权重加载 | 277、278 | [复核](dcat-blue-1214-q4-qroles-r4-review.json) |
| qroles-r5 | 19:56:43 | 权重加载 | 276、277 | [复核](dcat-blue-1214-q4-qroles-r5-review.json) |

容器内部每 0.5 秒读取进程状态。Linux /proc/PID/stat 的第 52 列显示退出信号，无法给出发送进程。四次容器内存失败计数均为零。现有日志没有证据将退出归因于内存超限或某一控制器。

qroles-r4 运行时卡 2 出现约两秒的 ATK 探测容器。qroles-r5 前已停止卡 2 的 ScatterAdd 探测任务，窗口内卡 5 的同类重派于 19:54:04 启动并在当秒停止。其后仍观察到信号 9。两次停止都仅涉及使用 2 或 5 的 ATK，不修改调度入口。Docker 事件中的信号 23 和 Worker 的信号 9 分开看待。
