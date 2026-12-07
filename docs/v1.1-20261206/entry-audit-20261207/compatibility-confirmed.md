# 环境匹配与兼容性（仅已确认事实）

rc1 的已验证组合和范围以其冻结日常回执为准：蓝区 A2、vLLM-Ascend 0.26、Qwen3.8 W8A8、TP2，在已记录的文本/B8/8K/视觉/通信配置中验证；不能推广到不同模型制品、TP或软件栈。rc1保持冻结，截图和既有报告基线不变。

独立 M05 开发候选已完成 A2 0.26 TP2 的15个正例和1个负例、325项无设备检查；这不是65项在新环境的完整验收，也不授予L3。公开0.30源码和选定函数体已经核对；.87现场NPU验证未完成。

以下四个公开能力依赖自建原生故障库：`projection.input_buffer_swap`、`attention.destination_misdirect`、`kv.tail_corruption` 使用postwrite；`comm.allreduce_quant.native` 使用HCCL拦截库。`comm.allreduce_quant.entry` 是独立的Python入口变体，不代替Native调用证明。

其余能力仍受模型结构、vLLM/vLLM-Ascend实际执行路径、torch/torch_npu算子和CANN/硬件约束。INT8权重物理快照还直接调用CANN内存复制接口；“不编译自建.so”不表示没有原生依赖。通用KV依赖cache布局、页生命周期和真实读取；logits依赖实际采样边界。

更换镜像、模型/量化制品、TP/EP/CP、驱动/CANN、插件或关键启动参数后，按部署重新发现和验证。无设备加载、源码SHA一致、CPU模拟和A2回归各有证据范围，不能替代A3/0.30实际命中、消费、恢复和审计。使用list/show查看每个名字的当前状态与原因，不按“61项Python/20项通用”批量宣称可用。

本文是待合入说明书的独立文本，没有修改已冻结产品或截图包。
