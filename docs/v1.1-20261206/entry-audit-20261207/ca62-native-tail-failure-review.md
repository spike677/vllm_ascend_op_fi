# ca62 第 41 行：故障观测返回关联失败

- 窗口：ca62-native-tail-w53，520.655 秒；已关闭本任务容器，双 rank 审计归零。
- Native 基线和 Engine 页面证据通过，当前窗口绑定 10/38、开放 1/65；故障 capture 不完整，未完成 16 条恢复对照，不计入累计通过。
- inject 3.761108 秒，实际故障 capture 两个 rank 各 448 条 Native lease 事件（各 112 次 acquire/apply/consumed/restore）。错误均为 `NATIVE41_ACTUAL_READER_RETURN`。
- 原因：原始 KVTail 模式在外侧，外层算子观测在 KVTail 恢复后才记录 FIA 返回，无法提供 apply 与 consumed 之间的真实读取事件。原件顺序例为 acquire 253、apply 254、consumed 255、restore 256、FIA 257。
- 标准 clean 0.315079 秒，owner、hooks、leases、snapshots、Native regions 均归零，recovery_required=false。
- ca63 为本项第 2 次、最后一次修复：在原始 KVTail 调用内观测真正的 FIA，记录写入字节、实参、输出，再与外层实际 FIA 返回严格关联。算子只执行一次；不改 Native、故障数学和恢复方法。CPU 新增实际模式嵌套重现。
- ca63 CPU 658 项无失败（本地 3 项服务依赖跳过）；无设备容器 658/658。ca62→ca63 只有观测器、关联审查及测试三个文件变化。
- ca63 若不通过，本项记本轮阻塞，保留原件，不追加第三次修复。

原件包 SHA256：`0bf5ade4157938ddcf55cfe095843396ba2d545a6bde998924ba8613720eac29`。
原件清单 SHA256：`fc7a725cf85702532490147793e0d4806d4ee36c4bae1fc156b1a7f27daa6980`，128 个文件已逐个核验。
