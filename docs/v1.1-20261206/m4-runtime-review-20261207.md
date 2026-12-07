# M4：0.30 分支契约与运行时接线

M04 的 M1–M3 A2 代表项已完成 8 正例＋1 负例。以下接线进入独立候选 M05，未发布、未登记；rc1 不变，rc1.1 已取消。M7/M8 等待黄区 Y1 原文。

CPU 结果：m4-runtime-paths-r3-cpu.json 共 325 项，执行 324 项，1 项服务依赖检查留待无设备镜像；m4-source-fixtures-r5.json 的 12 项公开原函数体测试全部通过。公开文件先核对固定清单 SHA，再执行原函数体；CPU 调用记录器替代 NPU 算子和通信，不构成 0.30 实机通过。

|路径|接线与验证|尚未支持的分支|
|---|---|---|
|AscendRMSNorm.forward_oot|原有 ResidualMode 已识别 npu_add_rms_norm_bias。核对公开 C++ 注册：无输入写入别名，三个输出分别新建存储；CPU 执行原 forward_oot 并验证前 3072 列替换、尾部不变、精确恢复和租约归零。现场仍检查实际 schema 和输出 storage。|未知原地写入、返回别名不得强写旧快照。|
|AscendW8A8DynamicLinearMethod|真实 prepare_input_for_overlap 返回后登记，实际 apply/QMM 消费时检查同一对象、site、owner、代际、frame、请求和原字节；源浮点张量来自真实 producer，未从整数值反推。7 个量化 handler 接线，原 Tensor 路径保留。|input_gain、Native input_buffer_swap、row39 的 Prepared 路径尚未适配；记录拒绝，返回框架原结果，M2 不会把零命中算成功。|
|PreparedLinearInput|精确声明类型、dtype、布局和 squeeze 视图检查；一次消费，256 项/64 MiB 上限，超限拒绝且不淘汰原证据。未消费记录阻止成功并留到标准 clean。验收模式分别证明替换参数被真实 QMM 消费、输出被后续算子读取，参考值拒绝时保留原参数。|外部生产者、跨帧/请求/代际、生产后修改、无记录对象拒绝。|
|shared-expert overlap|公开 shared_experts.py 的 prepare_for_router_overlap 与 enqueue_gate_up_after_router 都在 shared_experts_calculation_stream 上调用 producer/consumer；私有快照保持强引用。适配针对 scheme-owned registered linear 路径。|A8_INT_FUSED/A8_MXFP_FUSED 直接算子分支不由本适配器宣称支持；现场仍须证明目标实际命中和消费。|
|PCP attention|实际 prepare gather 后临时替换 slot_mapping/num_actual_tokens，finally 恢复；原函数体覆盖成功和失败。|rank-local notice 尚不能证明 gathered 请求/页归属，pcp_enabled 或 PCP size 非 1 时明确 unknown，写入前拒绝。|
|AscendQwen3_5DecoderLayer|契约覆盖实际 Ascend 补丁 decoder。非 SP residual 路径沿用标准 Native 生命周期。|SP gather/reduce-scatter 下的行归属未证明，相关 Native 能力 unknown。|
|AscendQwen3NextAttention|按真实 multimodal 条件，将一维 positions 展成 3×T，再与实际 cache、device/dtype、fused mRoPE 调用逐项核对。|非 multimodal 分支 unknown；未审定的 pre-RoPE 内核保持拒绝。|

源码依据固定为 vllm-ascend v0.30.0 提交 c09d3e20b9c45c80b34ae3781440d90904a44023；结构契约比较完整类及其本文件依赖闭包，含装饰器和模块赋值。SHA 用于识别证据，不通过现场学习新 SHA 放行。

改动文件：prepared_runtime.py、prepared_linear.py（文档）、quant.py、runtime.py 负责生产消费和清理；source_contracts.py、stack.py、reviewed_source_contracts_030.py 负责源码契约；attention.py、native.py、rope.py、unreviewed_path.py、environment_runtime.py 负责分支和 unknown 状态。Native 二进制、共享 owned_copy/complete_copy、row39 数学及已冻结 rc1 均未改动。另附 CPU 测试、源函数体夹具和生成工具。

后续检查已完成：325 项安装候选无设备测试、M06 的 15 正例＋1 负例（含全部 7 个量化 handler、RoPE、KV、Native）、913 份原件封存及逐文件比对。M04/M05 的 7 个共同项完整业务输出逐位一致，详见 m06-result-20261207.md。A2 为 0.26 TP2，只证明本轮旧路径未退化；0.30 的实际 schema、producer/consumer、PCP/SP 分支及 .87 自定义镜像仍须黄区现场验证。
