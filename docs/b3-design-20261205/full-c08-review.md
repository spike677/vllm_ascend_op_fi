# c08 开发候选记录

源码清单：`08ec1611a719075c6940abe57ba5d53d735e49c9eed3dcf07ed935e868df0092`。
归档 SHA256：`e2e4994a1cbd5cd1819c42a9bc646ba077498ee607b543276f285ef9011b9aac`。
wheel SHA256：`a0a34fb89d7cc6d061e3ba9ffd4d3725874b460ba88e7f9aed34891960a4f027`。

CPU 108 项通过；wheel 内 36 个实现文件逐文件 SHA 与清单一致。
在 c07 基础上增加验收证据：权重的 CPU 参考、实际矩阵乘读取和标准快照恢复；新写 KV 槽位的实际写入、真实 attention 读取和页面释放前恢复；动态量化的真实 QMM、输入、采样噪声、RoPE 和 attention 输出链。
验收计数按应用事件或持久区域计，另记 reader_calls 和实际请求归属，不把多次读取当成多次改写。

已接 51/67 项证据适配，剩余项见 acceptance-adapter-matrix.json；未接的验收入口仍拒绝。这个数量表示代码接线，不表示 NPU 通过或资格。
未上传、未无设备安装、未 NPU 验证、没有新 L3。运行中的 c04 未改变。c07 及更早的归档仍保持原字节。
不打标签、不发布、不切换 LATEST。
