# KV 分配页与 kernel 块的核对

ca43-kv-survey-w34 只读窗口用时 415.554 秒，双 rank 均因 `KV_SLOT_BLOCK_LAYOUT` 未完成取证。没有开启故障，退出时双 rank 审计零。原件归档 SHA256：`9e1145983ce1b0668656ea7a62f8293535d51f612ae1503f0425d79f34413b62`；清单 SHA256：`90af18310c9e40e6d893384f3de6687a9a49875f9bcad181a44b78b53eabf3a7`。

旧的只读 `slot_map` 要求 Engine allocation_block_size 等于 cache.shape[1]。实际安装的 vllm-ascend/worker/block_table.py 中，BlockTable 保存 physical_block_size 与 logical_block_size，二者可以不同。`_convert_physical_to_logical_blocks` 将物理页 p 展开为 `[p*r, ..., p*r+r-1]`，其中 r=physical/logical；model_runner_v1.py 也按该比例构造 cache 的块维度。

ca46 在纯审查函数中核对整除关系、展开后的实际 block table 顺序、物理页范围、有效 token 起止和实际 slot 值。slot 仍由 `physical_page * allocation_block_size + token_offset` 得到，不接受推断出来的 slot 代替实际值。CPU 覆盖跨物理页、错序、缺块、越界及非法比例。现有注入数学、KV ledger、Native、Engine 释放协议均未改变。

只读观测新增实际 BlockTable 类方法身份和源码 SHA，以及每次 backend 调用时的物理/逻辑块大小、比例、DCP 成员字段。停止采集时重新核对方法对象与源码字节。下一轮实际值与写入/读取链还必须通过；本修正本身不授予任何公开名或契约绑定。

ca45 只在本地 CPU 阶段失败（新增实际 BlockTable 要求未更新测试夹具），未上传、未开设备窗口，保留失败回执。ca46 更新夹具及方法替换负例后完整本地检查 566 项，其中 563 通过、3 项由无设备镜像补验。当前候选及字节范围见 ca46-byte-comparison.json。
