# 服务级切换条件核查

## 源码条件

[Qwen4 A2](service-q4-a2.json)、[Qwen4 A3](service-q4-a3.json) 与 [DeepSeek V4.1 A3](service-v41-a3.json) 均按归档 SHA、镜像配置 ID 和每文件摘要核对。记录含九个实际安装文件的方法名、参数名、控制条件和行号。两款 Qwen4 镜像这九个文件的摘要与方法记录一致，以下 Qwen4 列适用于两者。硬件分派、异步在途和缓存失效仍须按实际实例核对。

|检查边界|Qwen4 A2 与 A3|V4.1 0.32rc1 A3|
|---|---|---|
|公开 pause_generation(wait)|async_llm.py 1010 → core.py 2478，多进程路径将新请求标为可重试拒绝|async_llm.py 952 → core.py 2061 调用调度暂停，新入队项等待|
|本地调度暂停|core.py 2431 的 wait 设 PAUSED_NEW，继续排空|core.py 2061 同样保留排空路径|
|排空确认|core.py 2537 → 1788，检查引擎状态、调度中请求及 batch_queue|core.py 2105 → 1534 检查同类条件|
|完成暂停|core.py 997 调用全部设备同步，另有检查点分支|core.py 914 调用全部设备同步|
|前缀失效|core.py 981 默认会要求重置运行请求和连接器，block_pool.py 861 有拒绝路径|core.py 898 有相同默认值，block_pool.py 827 有拒绝路径|
|异步调度|config/vllm.py 1779–1818 依据 executor 等配置决定|config/vllm.py 1553–1644 还需检查推测解码、草稿 padding、PP 和 runner|

Qwen4 的公开暂停与内部调度暂停对新请求的处理有区别。没有额外的准入排队层时不得承诺所有请求自动排队。保留直接业务入口，记录实际等待或可重试拒绝。已进入计算的序列在原阶段完成，暂停期间尚未开始的请求按重新放行后的生效阶段处理。不得用 keep 在序列中途换故障。

## 控制器与证据

保留既有 `SchedulerControl` 的 wait 和 `clear_cache=false`，单独核实是否需要本地缓存失效。若前缀可能被污染，需在排空后限定 `reset_running_requests=false`、`reset_external=false`，核实 API 回包的 `success`、旧命中资格归零和全组状态。视觉还需单独确认编码器和多模态缓存。外部传输不明、不能独占或未取得管理权时拒绝对应操作。

新增 `service_transition_evidence.py` 是候选的证据校验器。它要求匹配服务、owner、代际、操作和阶段。每个 rank 均须确认异步设置、设备同步、输出和读者排空。只有确认安装、全组未写、或精确恢复并完成审计，且满足缓存条件后才允许持有暂停的控制器继续。超时或部分回滚时保持隔离并保留首错。

11 项 CPU 测试使用既有宿主配合模拟执行器，覆盖启用、关闭、重开、8 rank 证据缺失、未排空、缓存失败、其他控制器暂停、超时、全组无写、完整回滚和同步对照。尚未接入真实调度观测，不能据此宣称支持异步、并发或前缀恢复。实机门槛见[迁移与回归单](engineering.md)。
