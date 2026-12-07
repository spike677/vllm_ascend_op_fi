# C16/C17 后续准备：尚未接入准入

已核对本机存档的实际 0.26 AscendAttentionBackendImpl.reshape_and_cache、forward_impl 与 DeviceOperator.reshape_and_cache。A2 路径使用 npu_scatter_pa_kv_cache；310P 的 _npu_reshape_and_cache 是另一条路径，不能代签。MLA 分支仍未知。

新增纯 slot/页检查器：用 Engine 实际请求代际、页顺序、token_start/count，与 writer 的 slot_mapping、block_tables、seq_lens、cache 实际布局逐项核对。跨 block 时不能按物理页号连续推算。KV 头检查接收适配器实际读取的头归属与复制关系，覆盖 TP1/4/8 和非连续成员；不会自行按 rank%2 推断。

新增方法内观测器：按实际函数 code 和 self 进入原 backend 方法，内部观测真实算子及参数；不包装/替换方法、不重放算子。writer 返回后核对 K/V 目标槽字节与此次实际 writer 输入。原产品 Consumption 模式保留，观测自己的快照读取不算消费。CPU 证明嵌套 opaque 算子只执行一次、真实写坏会被记录且不强行改回、真实异常继续传播、退出后 modes/profile 恢复、原消费模式仍收到真实写入。

下一步：完成实际 backend 类/函数/schema 的身份检查；独立关联 writer→cache→FIA/PA 的实际读取及 C20 释放回执，再接入 C16/C17/C18或C19绑定。当前仅 CPU 工具准备，没有 RPC、没有写入准入、更没有 NPU 或资格通过声明。ca35 包不含这些新增文件，其运行身份保持不变。
