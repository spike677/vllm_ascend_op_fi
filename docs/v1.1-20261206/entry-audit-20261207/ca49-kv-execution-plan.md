# ca49 KV 写入、读取和恢复实测

ca48 已关闭（444.406 秒）：双 rank 各 192/192 writer、160/160 decode reader，16 层；32 个 fresh-prefill 直接读 K/V，单独验证而不算 cache reader。两个 rank 的实际 QKV 构造和绑定 loader、参数分片字段完整：rank 0 对应 heads 0/1，rank 1 对应 2/3。实际 selector 源码、head_size=256、eager/CUDAGraphMode.NONE 共同证明当前部署所有请求 shape 都不进入 PA；不是靠短请求中没观察到 PA 来推断。

ca49 首先通过 582/582 无设备测试，再在新进程依次完成：底座检查 → KV 与 Engine 同步只读采集 → C20 绑定 → C16/C17/C18 全 rank 绑定 → 精确检查当前只开放 10 个 KV post/generic 名字 → 每项 16 组 baseline/fault/restored 与 c22 完整回答和 logits 逐位对照。

采集源与故障数学均不由外部 RPC 提供。未知 head/loader、缺 rank、不同 Engine 步骤、错 page/cache、源码或方法变化均拒绝。新绑定不代替故障恢复证据；C15 pre-RoPE、C21 错槽、Native KV 仍未知。

计数口径依据 c22 原件：每请求 prefill 写 cache，但直接读原 K/V；decode 才读 cache。故每层 applied=该 rank 实际 logits 步数总和，consumed=总步数减实际请求数，failed=0。c22 int4.token_post 为 93/77，nan 为 96/80；均是 16 个请求，不套用其他机制 applied=consumed 的口径。

首个 fault 使用正式 inject 内的 M2 请求，不额外重放，不重置调用序号。故障对照不一致时仍完成标准 clean 和 16 组恢复，标记失败并保留原件；恢复、绑定或采集公共路径失败则停止本窗口。所有窗口最多 7200 秒，启动前 /home≥10 GiB，仅使用空闲卡 2/5，不停止其他任务。

rc1、标签、LATEST、Native 20/26/41、第 39 行及数学参数不变。当前 A2 累计故障加恢复仍 43/65；ca49 完成独立复核前不增加。
