# 共享入口契约清单 v2（已批准，含TP修订）

更新：2026-12-07T15:37:37.135041+08:00。67 配方/65 名不变。74 个原始入口描述归并、拆分为 **38 个共享协议契约**；16 个语义角色是发现约束，不另计入口工作量。

契约注册表已实现；具体部署的绑定状态见implementation-state.json，不以注册条目数代替通过数。完整输入/输出/消费/恢复/失效定义在本表；逐配方与原始描述的机器映射见 [JSON](entry-contract-catalog.json)。

所有绑定一律按部署身份与契约 ID 唯一；一个绑定包含各 site、分支和 rank。配方仅保存引用和数学身份。公共底座为C23/C36/C37/C38。附件39839cdc已将C20移出，仅依赖C16/C17/C21/C31及generic KV；C20影响17个KV公开名。

|契约|家族／固定执行层|输入 → 输出|消费者|恢复|失效条件|源码|
|---|---|---|---|---|---|---|
|C01 真实模块返回替换|模块返回 / module|已识别语义角色、实际 forward 返回 Tensor 或 tuple[0]、有效行 → 同结构/shape/dtype 的私有结果，其余 tuple 成员原样保留|C02 数值消费者；实际经过不透明 GDN 时另需 C03|不写调用方输入；释放本工具 hook/副本，C38 审计|返回结构、有效行、融合后边界消失；不能把任意末行当有效末行|[roles](../../../fault_injection/b3/model_roles.py#L41) [replace](../../../fault_injection/b3/runtime.py#L579) [hooks](../../../fault_injection/b3/runtime.py#L320) [p_decoder](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/patch/worker/patch_qwen3_5.py#L135)|
|C02 结果到数值消费者的关联|模块返回 / dispatch|原/替换 Tensor 的 storage、offset、shape、stride、dtype、请求帧 → 带复制边的 producer→consumer 图；数值读取消费回执|完整 schema 标明的真实数值算子；复制和 cast 只延续关联|只读观测；清理本帧图，原始输出/恢复请求由配方核对|未知 alias/copy、跨请求混用、只有复制无数值读取|[consume](../../../fault_injection/b3/runtime.py#L69) [copies](../../../fault_injection/b3/consumer_aliases.py#L9)|
|C03 不透明 GDN 数值读取|模块返回 / dispatch|实际被选择的 device adaptor、gating 输入及生产者关联 → 进入真实 Triton reader 的调用回执|真实 GDN kernel；不能以设备类型或 kind 推定|只读观测卸载，不重新计算原算子|硬件工厂分支、kernel/输入角色、流变化；模型无 GDN 则本契约不适用|[opaque](../../../fault_injection/b3/opaque_consumers.py#L28) [opaque_install](../../../fault_injection/b3/opaque_consumers.py#L41) [p_gdn](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/device/device_op.py#L941) [p_gdn_kernel](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/triton/fused_gdn_gating.py#L59)|
|C04 量化线性调用及输入角色|量化对 / module|语义投影模块的真实输入（浮点或C06已关联的Prepared）、bias、scheme、rank → 原 apply 的结果；浮点输入变体只可替换真实浮点参数，禁止由 INT8 反推|C05 的 DQ/QMM；Prepared 分支须先满足 C06 及该 handler 支持范围|不改调用方输入；释放本次私有参数|Prepared 绕过所需浮点入口、scheme/量化前提变化、融合隐藏输入|[quant_install](../../../fault_injection/b3/quant.py#L193) [quant_guard](../../../fault_injection/b3/quant.py#L179) [p_quant](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L104)|
|C05 真实 DynamicQuant→QMM 配对|量化对 / dispatch|真实浮点 producer、量化值、逐 token scale、权重及 scale → 同一次调用的量化对和 QMM 输出；完整 namespace/overload/alias|同 site/frame/request 的 QMM 同时读到对应量化值和 scale|私有量化对丢弃；原算子只执行一次；C38 收尾|scale 广播、output_dtype、Prepared、layout/融合分支变化|[quant](../../../fault_injection/b3/quant.py#L53) [quant_pair](../../../fault_injection/b3/quant.py#L37) [quant_guard](../../../fault_injection/b3/quant.py#L179) [p_quant](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L104) [p_prepared](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/prepared_linear_input.py#L25)|
|C06 Prepared 浮点生产与一次消费|量化对 / module|prepare 阶段真实浮点输入、量化对、owner/gen/site/frame/request → 一次性 Prepared 关联记录；apply 只能消费对应记录|C05 的真实 QMM；按已审定 handler 选择此分支|消费后释放记录；未知/重复/过期记录写入前拒绝|producer 未观测、制品/请求错配、元数据或内容不一致；input_gain/native_input/row39 当前未支持|[prepared](../../../fault_injection/b3/prepared_runtime.py#L63) [prepared_producer](../../../fault_injection/b3/prepared_runtime.py#L44) [prepared_ledger](../../../fault_injection/b3/prepared_linear.py#L46) [p_quant_prepare](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L94)|
|C07 真实 QMM 返回的替换|量化对 / dispatch|C05 的真实操作数、原 QMM 输出、输出行/列语义 → 替换输出及保持不变的返回成员|C02 的后继数值消费者|私有结果释放；原权重、输入不改|输出 reshape/unsqueeze、局部 K 分片、返回 alias；row39 不扩展语义|[quant](../../../fault_injection/b3/quant.py#L53) [range_math](../../../fault_injection/b3/matmul.py#L22) [p_quant](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L104)|
|C08 LM-head 实际矩阵乘边界|采样与词表 / dispatch|真实 hidden、词表权重、bias、alpha/beta、global/local vocab 切分 → 真实 linear/mm/addmm 返回形状的结果|C02 后继读取并进入 gathered logits|只释放本工具的私有重算结果；不改权重存储|词表分片/派生权重/算子 alias 变化；不能只换三个 SHA|[head](../../../fault_injection/b3/matmul.py#L44) [head_math](../../../fault_injection/b3/matmul.py#L7) [lm_audit](../../../src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py#L21) [p_head](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/vocab_parallel_embedding.py#L72) [p_lm.ascend_vocab](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/vocab_parallel_embedding.py#L1) [p_lm.utils](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/utils.py#L1)|
|C09 汇总 logits 到实际采样|采样与词表 / module|compute_logits 实际返回、gathered vocab、请求行、有效与 padding 行 → 各有效行的私有 logits；完整行→请求映射|实际 sample_tokens 内 C02 证明；有限/非有限均需归因|不改其他请求；卸载并核对恢复请求完整 logits|异步采样、行映射/词表范围、重复或补齐步骤未证明|[generic_logits](../../../fault_injection/b3/generic.py#L153) [steps](../../../fault_injection/b3/runtime.py#L369) [p_logits](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/models/qwen3_5.py#L426) [p_sample](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/worker/model_runner_v1.py#L2763)|
|C10 真实视觉 Conv3d 参数与消费|模块返回 / dispatch|已识别视觉塔、真实卷积输入/weight/bias/stride/padding/dilation/groups → 原真实卷积返回；修改仅作用于约定私有参数|原卷积读取参数；C02 追踪输出下游|私有参数释放；不改原权重，C38 收尾|forward_oot 对象变化、走 linear 分支、核/步长/patch 几何不满足|[vision](../../../fault_injection/b3/vision.py#L38) [vision_guard](../../../fault_injection/b3/vision.py#L15) [vision_install](../../../fault_injection/b3/vision.py#L86) [conv_schema](../../../fault_injection/conv3d_natural.py#L15) [p_conv](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/conv.py#L24) [p_conv_base](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/conv.py#L182) [p_conv_linear](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/conv.py#L167)|
|C11 天然 attention base/view 丢写边界|FIA/paged attention / dispatch|真实分配的 base、私有 view、impl output 参数 → impl 写 view，外层返回未写的原 base|同一调用真实 writer 与后继 C02 消费|只释放私有 view；不能用置零结果代替天然未写 base|无天然 base/view、预初始化、alias/分配或返回协议变化|[alias](../../../fault_injection/b3/alias.py#L20) [p_backend](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1271)|
|C12 实际 FIA 返回边界|FIA/paged attention / dispatch|真实 FIA schema、query/key/value、有效行、实际返回结构 → 返回 result[0] 中已审定范围的效果代理|C02 下游实际读取|私有返回值释放，其他返回成员不变|只走 PA/融合无可见 FIA、padding 未区分、输出格式变化|[attention](../../../fault_injection/b3/attention.py#L24) [attention_guard](../../../fault_injection/b3/attention.py#L8) [p_fia](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L875)|
|C13 融合 QKV RoPE 的参数消费|融合 RoPE / dispatch|真实 positions、cos_sin、head/rotary 维度、Q/K 布局 → 原融合 RoPE 的 Q/K；实际调用使用私有 cache 参数|原 fused rotary 读取；查表不算消费|私有 cache 释放，不改原模型 cache|M-RoPE/旋转布局、dtype/device、位置展开或融合接口变化|[rope](../../../fault_injection/b3/rope.py#L49) [rope_guard](../../../fault_injection/b3/rope.py#L21) [rope_install](../../../fault_injection/b3/rope.py#L129) [p_rope](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/patch/worker/patch_qwen3_5.py#L52) [p_rope_kernel](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py#L282)|
|C14 MLA 预处理内 Q/K rotary 消费|融合 RoPE / dispatch|实际 MLA preprocess、Q/K 输入、written_kv 分支、位置/cache → 原 MLA 结果及真实 K 写入顺序回执|真实 Q rotary 与 K writer；提前写分支须单独证明|只恢复本工具绑定和私有参数；不得重放已写 K 算子|written_kv 非空绕过 K 写入、压缩 cache、indexer/并行形态变化|[mla](../../../fault_injection/b3/mla_admission.py#L14) [mla_rope](../../../fault_injection/b3/mla_rope.py#L67) [p_mla_prefill](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/mla_v1.py#L3254) [p_mla_decode](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/mla_v1.py#L3294) [p_mla_rotary](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/rotary_embedding.py#L1) [p_mla_model](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/models/deepseek_v2.py#L1868)|
|C15 pre-RoPE 量化参考的只读重算|融合 RoPE / dispatch|原 fused RoPE 输入、恒等旋转参考、真实位置/缓存 → pre-RoPE 量化尺度参考；不替换原前向|C16 使用该参考形成真实新 K；原 rotary 消费另证|仅私有参考生命周期，无原 cache 写入|无法得到真实 pre-RoPE 输入或恒等重算不等价|[key_quant](../../../fault_injection/b3/primitives.py#L85) [rope](../../../fault_injection/b3/rope.py#L49) [p_rope_kernel](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py#L282)|
|C16 实际新 K/V 写入边界|KV 写入与读取 / module|真实 writer K/V、slot_mapping、cache、metadata、有效 token → 新 cache 写入、被写槽清单及 post-write 字节|C18 或 C19 的实际 cache reader|C20 在合法释放前恢复；writer 新写覆盖旧租约按现有账本处理|PCP/SP 重排行、cache 格式/stride、共享页或 writer 签名变化|[kv_activate](../../../fault_injection/b3/runtime.py#L701) [kv_writer](../../../fault_injection/b3/runtime.py#L723) [p_writer](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1170) [p_writer2](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1147) [p_pcp](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1209)|
|C17 调度请求到 token/slot/page 的拥有者关联|KV 写入与读取 / control|本步 scheduler notice、实际 writer 参数、request 与页代际 → 所有 rank 的有效 token/slot/page 所有权证明|C16/C21/C31 的写入必须使用本步记录|只读账本，结束清本代；不能复用旧页快照|缺 rank、异主、页复用、prefix/connector/异步调度未审定|[steps](../../../fault_injection/b3/runtime.py#L369) [frame](../../../fault_injection/b3/group.py#L48) [page_notice](../../../fault_injection/b3/runtime.py#L851) [barrier_lifecycle](../../../src/demoncat/runtime/vllm_ascend/worker_extension/persistent_kv_release.py#L33) [p_engine](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/engine/core.py#L589)|
|C18 FIA 对真实 KV 的读取|FIA/paged attention / dispatch|FIA 完整 schema、cache 指针/shape、block table、有效长度 → 真实 KV 数值读取及流/event 回执|原 FIA 算子完成，不用 wrapper 进入当消费|读取完成后交 C20 或 C27 的对应恢复协议|非 FIA 路由、cache 转换无关联、PCP/layout 或实际长度不明|[consume](../../../fault_injection/b3/runtime.py#L69) [tail](../../../fault_injection/b3/native.py#L83) [p_fia](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L875) [p_backend_impl](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1248)|
|C19 paged-attention 对真实 KV 的读取|FIA/paged attention / dispatch|PA 完整 schema、cache 与 block table、真实长度 → PA 数值读取和完成回执|原 PA/splitfuse；不可给只支持 FIA 的 row41 代签|读取完成后 C20 恢复；新 reader 要独立审定|不同 namespace/overload、压缩/隐藏 cache、跨流证明缺失|[consume](../../../fault_injection/b3/runtime.py#L69) [p_backend_impl](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1248)|
|C20 页释放前 drain/restore/free 协议|KV 释放 / control|Engine/Scheduler/KV manager 真实 free 边界、C17 租约及已消费字节 → 先读完成/恢复/校验/释放租约，后原 free；不重放 free|实际 allocator/page manager；all-rank 归零|恢复原有效槽；合法新写不得被旧快照覆盖，失败隔离|三处源码语义、TP/EP/CP/PP、异步/队列/prefix/connector/speculative 开关变化|[barrier](../../../src/demoncat/runtime/vllm_ascend/worker_extension/b3_engine.py#L6) [barrier_guard](../../../src/demoncat/runtime/vllm_ascend/worker_extension/persistent_kv_release.py#L21) [barrier_lifecycle](../../../src/demoncat/runtime/vllm_ascend/worker_extension/persistent_kv_release.py#L33) [slot_ledger](../../../fault_injection/b3/storage.py#L10) [slot_release](../../../fault_injection/b3/storage.py#L93) [p_engine](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/engine/core.py#L589) [p_free_request](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/sched/scheduler.py#L2610) [p_free](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/kv_cache_manager.py#L603)|
|C21 writer 完成后的同请求错槽写|KV 写入与读取 / module|C16 真实 post-write K/V、同主源/目的槽、原字节 → 源槽保留旧字节，目的槽收新 K/V|C18/C19 必须读到错槽结果|恢复 post-write 正确值；合法后写优先；C20 清页|页共享、块边界/slot 数、K/V 几何/布局不符|[misdirect](../../../fault_injection/b3/kv_misdirect.py#L16) [destination](../../../fault_injection/b3/kv_misdirect.py#L5) [slot_ledger](../../../fault_injection/b3/storage.py#L10)|
|C22 真实随机噪声 division 边界|采样与词表 / dispatch|实际 probs 与独立生成的 q、流依赖、有效行 → 原 division 读取私有 q，业务 RNG 与原 q 不变|同一次随机采样 division|只释放私有 q，保留原 RNG 状态|贪心无该算子、global_stream/事件时序、原地 alias 变化|[sampling](../../../fault_injection/b3/sampling.py#L23) [sampling_install](../../../fault_injection/b3/sampling.py#L52) [p_sampling](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/sample/sampler.py#L18)|
|C23 实际 TP 组与全 rank 元数据协议|TP 通信 / control|真实 TP/EP/CP/PP 成员、rank、dtype/layout/shape 元数据 → 一致的组身份和全员同意/拒绝|C24/C25 collective，不能以 rank 数推定组|拒绝时所有参与者一致退出；无局部独走 collective|组/成员/路由变化、缺 rank、TP8+EP 未证明|[group](../../../fault_injection/b3/group.py#L24) [frame](../../../fault_injection/b3/group.py#L48) [comm_guard](../../../fault_injection/b3/communication.py#L12) [p_tp](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/distributed/parallel_state.py#L721) [p_tp_base](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/distributed/device_communicators/base_device_communicator.py#L231)|
|C24 TP all_reduce 真实发送入口|TP 通信 / module|C23 组、真实调用方 buffer、实际 reducer 路由 → 私有量化发送 buffer，经原 all_reduce 产生结果|真实原 collective；融合路由必须证明进入此边界|调用方 buffer 原样；释放私有 operand|custom-op/融合绕过 GroupCoordinator、分片/缩放语义变化|[comm](../../../fault_injection/b3/communication.py#L63) [comm_install](../../../fault_injection/b3/communication.py#L122) [p_tp](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/distributed/parallel_state.py#L721) [p_tp_base](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/distributed/device_communicators/base_device_communicator.py#L231)|
|C25 Native HcclAllReduce arm→call→disarm|TP 通信 / native|C23 组、send/recv/count/dtype/op/comm/stream、受信 preload → 真实 HCCL 消费与返回结果、arm/completed/disarm 回执|真实 HcclAllReduce 符号命中|finally disarm，buffer 0，未完成不得称恢复|ELF/ABI/符号解析/设备或路由变化；entry 变体不得代证|[hccl](../../../fault_injection/b3/communication.py#L24) [hccl_cpp](../../../fault_injection/b3/hccl_quant.cpp#L76) [native_build](../../../experiments/v11_20261206/native030_build.py#L29)|
|C26 有主区域 acquire/submit ABI|原生区域 / native|连续 Tensor/Storage、owner/gen/thread/stream/version、预算 → 本工具 Native lease、整块 copy/apply 提交回执|C28/C30/C31 对应真实 reader|必须交 C27 完成恢复；每块≤1MiB，≤256 leases，总≤64MiB|ABI、dtype/布局、版本可观测性、预算/所有权变化|[native_regions](../../../fault_injection/engines/native_regions.py#L14) [native_factory](../../../fault_injection/b3/native.py#L35) [native_config](../../../fault_injection/b3/native.py#L25) [postwrite_cpp](../../../fault_injection/native_adapters/postwrite/postwrite.cpp#L113)|
|C27 consumed→restore→release ABI|原生区域 / native|C26 lease、实际 reader 完成 event、版本/代际 → 逐位恢复证明、释放回执与 Native 计数归零|原 storage 的后继合法业务读取|失败不覆盖合法新写，不重放算子，不释放未证实安全的状态|无真实读取、事件未完成、后写或代际变动|[native_complete](../../../fault_injection/b3/native.py#L59) [native_regions](../../../fault_injection/engines/native_regions.py#L14) [postwrite_cpp](../../../fault_injection/native_adapters/postwrite/postwrite.cpp#L113)|
|C28 row20 同 storage 临时输入覆盖|原生区域 / native|同层 norm/residual 源、实际 DQ 浮点输入、BF16 连续且独立 → 原输入 storage 暂存源值，真实 DQ 读取|真实 DQ 完成后恢复，后续 QMM 消费 q/scale|C26+C27；恢复输入原字节，不改 shared owned_copy|宽度/dtype/布局不符、Prepared 跳过浮点 producer、alias|[native](../../../fault_injection/b3/native.py#L40) [native_guard](../../../fault_injection/b3/native.py#L11) [native_norm](../../../fault_injection/b3/native.py#L125) [quant_pair](../../../fault_injection/b3/quant.py#L37)|
|C29 FIA 全部有效行捕获|FIA/paged attention / dispatch|真实 attention metadata actual_tokens、同层/site/frame/request FIA → 全部有效行 [T,3072]，与 residual 写入关联|C30 只消费同层/同一步捕获；不取末行代替全部行|只读捕获，结束释放私有引用|padding/actual_tokens 不明、SP 行不等、压缩 attention 无此结果|[row26_capture](../../../fault_injection/b3/row26.py#L41) [p_fia](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L875) [p_backend_impl](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1248)|
|C30 row26 residual 整块临时覆盖|原生区域 / native|同层 FIA [T,3072]、连续 BF16 residual [T,5120]、T≤3276 → residual[:T] 前3072列替换，后2048列不变|真实 add-rms-norm residual 参数读取，返回不得 alias 该旧区域|C26+C27；原 residual 逐位恢复，各 rank logits 一致|宽度/有效行不符、SP、输入/返回 alias、Native 预算越界|[row26](../../../fault_injection/b3/row26.py#L72) [row26_prepare](../../../fault_injection/b3/row26.py#L17) [row26_limit](../../../fault_injection/b3/row26.py#L13) [p_norm](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/layernorm.py#L81) [p_norm_cpp_schema](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/csrc/torch_binding.cpp#L3071) [p_norm_cpp_return](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/csrc/moe/add_rms_norm_bias/add_rms_norm_bias_torch_adpt.h#L46)|
|C31 row41 post-writer V 尾部短租约|原生区域 / native|真实新 decode V、owned slot、尾32列/head、FIA 路由 → 新 V 尾部暂时改写；不是 pre-free 旧 KV 恢复|C18 真实 paged FIA(value_cache) 完成|C27 恢复 writer 后的新 V，非 C20 的旧槽快照|多 token decode、压缩/非独占 V、实际走 PA 或布局不符|[tail](../../../fault_injection/b3/native.py#L83) [kv_writer](../../../fault_injection/b3/runtime.py#L723) [native_regions](../../../fault_injection/engines/native_regions.py#L14)|
|C32 INT8 实权重的物理区域写入|权重存储 / module|真实 INT8 参数、所有权、物理分配/NZ布局、实际投影角色 → 相同权重 storage 的改写，范围按配方|C02 实际量化 matmul 读取|C34 原物理字节恢复，包含 padding；不是仅逻辑 Tensor|非 INT8、打包/共享/派生权重、异步读取、物理分配身份变|[weights](../../../fault_injection/b3/weights.py#L60) [snapshot](../../../fault_injection/b3/storage.py#L169) [physical](../../../src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/physical_storage_witness.py#L10) [p_weight_load](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L136)|
|C33 ND scale/词表分片写入|权重存储 / module|真实 ND scale 或 LM-head 参数、词表归属、合法区域 → 指定 ND 区域的持久改写；非 owner rank 合法零写需证明|C02 真实 QMM/linear，明确各 rank 的词表角色|C35 DenseRegionSnapshot 恢复|shape/layout/词表成员、tied/derived 参数、不合法零写|[weights](../../../fault_injection/b3/weights.py#L60) [vocab](../../../fault_injection/b3/weights.py#L15) [scales](../../../fault_injection/b3/weights.py#L36) [lm_audit](../../../src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py#L21) [p_head](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/vocab_parallel_embedding.py#L72) [p_lm.ascend_vocab](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/vocab_parallel_embedding.py#L1) [p_lm.utils](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/utils.py#L1)|
|C34 物理存储快照及 ACL 恢复|权重存储 / native|Tensor 物理 allocation、原始字节、ACL ABI、完成同步 → 完整原物理存储还原，含非逻辑 padding|恢复后的原投影算子和恢复请求|aclrtMemcpy 原字节回写后比对，源身份/后写不明拒绝|CANN ABI、物理格式/大小/生命周期、dtype/制品变化|[snapshot](../../../fault_injection/b3/storage.py#L169) [physical](../../../src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/physical_storage_witness.py#L10)|
|C35 ND 子区域快照与恢复|权重存储 / module|C33 同身份 ND 区域、真实原字节、读取完成 → Tensor.copy_ 后原区域逐位一致|恢复请求真实消费者|DenseRegionSnapshot 标准恢复及 C38 审计|区域、stride、共享/后写、读完成边界变化|[dense_snapshot](../../../fault_injection/b3/storage.py#L135) [vocab](../../../fault_injection/b3/weights.py#L15) [scales](../../../fault_injection/b3/weights.py#L36)|
|C36 真实执行步/采样/请求帧|控制面 / control|runner/model 实体、execute_model 调度输入、sample_tokens 与请求行 → 实际步号/有效行/请求/owner/gen/group 关联|所有 contract 的本次调用；空 housekeeping 不当命中|帧结束只清自己的上下文；失败边界汇总所有 rank|异步/分离采样、wrapper 实体、metadata/配置改变|[steps](../../../fault_injection/b3/runtime.py#L369) [frame](../../../fault_injection/b3/group.py#L48) [p_execute](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/worker/model_runner_v1.py#L2227) [p_sample](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/worker/model_runner_v1.py#L2763) [p_logits](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/models/qwen3_5.py#L426)|
|C37 宿主入口与全局绑定所有权|控制面 / control|可信启动对象、普通 bound self/function、部署身份、schema → 只安装本工具可证明的 binding；不接管外部包装|C36 与各固定层 contract；startup/configure 的能力缓存|只卸载本 owner/gen 的绑定；别人的暂停不恢复|插件/方法对象/启动身份/源码或配置变化|[pin](../../../fault_injection/b3/runtime.py#L356) [binding](../../../fault_injection/b3/stack.py#L106) [stack](../../../fault_injection/b3/stack.py#L54) [source_contract](../../../fault_injection/b3/source_contracts.py#L101) [env](../../../fault_injection/b3/environment_runtime.py#L88)|
|C38 clean/fence/audit 的统一关闭协议|控制面 / control|owner/gen、inflight、所有租约/快照/Native/HCCL状态、暂停归属 → 排空→恢复→校验→租约归零→恢复验证状态|所有 rank、宿主 readiness、恢复请求|标准恢复；无法证明则 recovery_required，不隐式继续流量|缺 rank、异主、在途、恢复或证明失败，服务状态不明|[clean](../../../fault_injection/b3/runtime.py#L875) [audit](../../../fault_injection/b3/runtime.py#L918) [env](../../../fault_injection/b3/environment_runtime.py#L88) [states](../../../fault_injection/b3/environment.py#L15)|

## 归并依据与原句追溯

同一协议的“选中入口、读取参数、返回值、消费、恢复”只定义一次；不同语义/时序仍分开。例：E13/E14/E15 是 C01 同一个返回协议；E33–E35 是 C10 真实卷积协议。E40 把采样 division 和 collective 合写，必须拆至 C22/C24/C25。E08/E09 分 FIA 与 PA（C18/C19），不能把 PA 证据借给 row41。E24/E25 的 INT8 物理权重和 ND 词表/scale 分 C32/C33。

C14 显式补出 E44 中的 MLA 分支；C36/C37 为原审计源码已记载、阶段短句未完整列出的全局前提。E01–E03 的36个公开名只是原句显式出现频度，C38 实际为全部65名的共同关闭前提。不能用文字频度当 Runtime 真实依赖数。

|原入口|原描述|原表公开名数|契约 ID|角色 ID|
|---|---|---:|---|---|
|E01|Runtime.audit|36|C38|—|
|E02|Runtime.clean(owner,generation)|36|C38|—|
|E03|Runtime.fence|36|C38|—|
|E04|SemanticTargets.resolve(attention.new_key_all_layers)|17|C16, C17, C31|R01|
|E05|AscendAttentionBackendImpl.reshape_and_cache / do_kv_cache_update|16|C16|—|
|E06|Engine before_execute notice + writer signature.bind|16|C17, C36|—|
|E07|KVReleaseBarrier.before_free → Runtime.page_notice → SlotLedger.release → Tensor.index_copy_|16|C20|—|
|E08|suffix npu_fused_infer_attention_score[_v2] / _npu_paged_attention[_splitfuse]|16|C18, C19|—|
|E09|进入实际 impl.forward_impl 内的 Consumption|16|C18, C19|—|
|E10|Consumption.__torch_dispatch__|14|C02|—|
|E11|DeviceOperator.fused_gdn_gating → Triton reader|14|C03|—|
|E12|consumer_aliases.copy_edges|14|C02|—|
|E13|module.register_forward_hook → Runtime.replace|14|C01|—|
|E14|tuple result[0] 或 Tensor 返回|14|C01|—|
|E15|真实 module 输出|14|C01|—|
|E16|私有 key/value 参数替换 → 实际 cache writer|14|C16|—|
|E17|实际 writer 输入|12|C16|—|
|E18|PreparedInputLedger；实际浮点 producer 保留|10|C06|—|
|E19|schema.arguments 按名绑定|10|C04, C05|—|
|E20|QuantMode: suffix npu_dynamic_quant(x) → npu_quant_matmul(x1,x2,scale,pertoken_scale,bias,output_dtype)|9|C05|—|
|E21|scheme.apply(layer,x,bias,tp_rank)|9|C04|—|
|E22|Consumption: *_quant_matmul / aten::linear / aten::mm / aten::addmm|8|C02|—|
|E23|SemanticTargets.resolve(decoder.dynamic_quant_projection)|8|C04, C05|R02|
|E24|module.weight / shard_indices / weight_scale|8|C32, C33|—|
|E25|weights.activate → Tensor.copy_|8|C32, C33|—|
|E26|原 DynamicQuant/QMM 完成|8|C05|—|
|E27|SemanticTargets.resolve(attention.output_projection)|7|C32, C33|R03|
|E28|SemanticTargets.resolve(decoder.generic_activation)|7|C01|R04|
|E29|Consumption 追踪替换结果到真实数值consumer；logits在sample_tokens内开启|6|C02|—|
|E30|Runtime.clean → Snapshot.restore → aclrtMemcpy(H2D)|6|C34|—|
|E31|SemanticTargets.resolve(vision.patch_conv3d)|5|C01, C10|R05|
|E32|RopeMode(identity cos_sin 只读重算 pre-RoPE 参考)|4|C15|—|
|E33|VisionMode: conv_arguments → 原真实卷积，仅私有input/weight/bias替换|4|C10|—|
|E34|schema.arguments 按名读取；不从模块属性臆测实际调用|4|C10|—|
|E35|真实卷积消费改后参数；Consumption 追踪返回结果的下游|4|C02, C10|—|
|E36|SemanticTargets.resolve(attention.full_attention_backend)|3|C11, C12, C29|R06|
|E37|SemanticTargets.resolve(decoder.input_and_post_attention_norm)|3|C01|R07|
|E38|SemanticTargets.resolve(decoder.logits)|3|C09|R08|
|E39|model.compute_logits返回gathered logits → generic.logits_transform|3|C09|—|
|E40|实际division/collective消费|3|C22, C24, C25|—|
|E41|Runtime.clean → DenseRegionSnapshot.restore|2|C35|—|
|E42|SemanticTargets.resolve(attention.rope)|2|C13, C14|R09|
|E43|SemanticTargets.resolve(decoder.lm_head)|2|C08, C33|R10|
|E44|attention.parent.forward → vllm::triton_split_qkv_rmsnorm_mrope(cos_sin=替换)；MLA见专用适配|2|C13, C14|—|
|E45|get_tp_group / GroupCoordinator|2|C23|—|
|E46|kv_misdirect.call:写完成后源槽保留旧字节、目的槽接收新K/V|2|C21|—|
|E47|signature/kwargs + schema.arguments；原cache按positions复核|2|C13, C14|—|
|E48|原 DynamicQuant/QMM 完成；输出 replacement 后等待实际下游读取|2|C02, C07|—|
|E49|真实 fused rotary 执行；不将cos查表当消费|2|C13, C14|—|
|E50|AscendSampler模块random_sample → aten::div_.Tensor(self=probs,other=q)|1|C22|—|
|E51|Attention.forward内aten::empty天然base → impl.forward(output=private_view) → 返回未写base|1|C11|—|
|E52|AttentionMode: suffix npu_fused_infer_attention_score[_v2] result[0][-1]/64|1|C12|—|
|E53|FIACapture.forward_impl signature.bind → actual_tokens；schema参数与residual同ptr/shape|1|C29|—|
|E54|FIA完成后Native.restore/release；Runtime.clean审计|1|C27, C38|—|
|E55|GroupCoordinator.all_reduce(value) → NativeHCCL.run → HcclAllReduce(send,recv,count,dtype,op,comm,stream)|1|C25|—|
|E56|GroupCoordinator.all_reduce(value) → quant2(value,1)私有buffer→原all_reduce|1|C24|—|
|E57|KVTail: NativeRegions.acquire/apply(mode=5) → dcat_pw_apply|1|C26, C31|—|
|E58|ResidualMode → owned_copy(residual[:T],private_clone) → dcat_pw_copy_region_v2|1|C26, C30|—|
|E59|SemanticTargets.resolve(decoder.final_mlp_output_projection.last_valid_token)|1|C01|R11|
|E60|SemanticTargets.resolve(decoder.local_column_projection)|1|C07|R12|
|E61|SemanticTargets.resolve(decoder.mlp_output)|1|C01|R13|
|E62|SemanticTargets.resolve(decoder.native_residual_projection)|1|C28|R14|
|E63|SemanticTargets.resolve(decoder.swiglu_output)|1|C01|R15|
|E64|SemanticTargets.resolve(sampler.exponential_noise)|1|C22|R16|
|E65|complete_copy → NativeRegions.consumed/restore → dcat_pw_restore/release|1|C27|—|
|E66|complete_copy → restore/release；int16逐位比对|1|C27|—|
|E67|model.compute_logits → HeadMode: aten::linear(input,weight,bias) / mm(self,mat2) / addmm(self,mat1,mat2,alpha,beta)|1|C08|—|
|E68|owned_copy(self.source,residual) → dcat_pw_copy_region_v2|1|C26, C28|—|
|E69|scheme.apply(layer,x,...): x/256 后传入原方法|1|C04|—|
|E70|writer notice → native_kv_writes；FIA schema|1|C17, C31|—|
|E71|原 add-rms-norm 完成 → NativeRegions.consumed/event.synchronize|1|C27, C30|—|
|E72|真实 paged FIA(value_cache) → consumed/event.synchronize|1|C18, C27|—|
|E73|释放私有operand；Native disarm finally|1|C25|—|
|E74|释放私有operand；原调用方buffer未改|1|C24|—|

## 配方只引用 ID

GDN、Prepared、Qwen/MLA、FIA/PA 按 **实际观测且受审定的分支** 决定依赖；不是为了通过而任选其一。范围内可能运行的所有分支必须有证明。分支规则、每个阶段原句 ID 和显式/隐含来源保存在 JSON。

|内部 ID|公开名|角色 ID|契约 ID（含条件分支）|
|---|---|---|---|
|I01|weight.requant_bias|R03|C02, C23, C32, C34, C36, C37, C38|
|I02|weight.sign_corruption|R03|C02, C23, C32, C34, C36, C37, C38|
|I03|activation.swiglu_precision|R15|C01, C02, C03, C23, C36, C37, C38|
|I04|rope.position_clip|R09|C13, C14, C23, C36, C37, C38|
|I05|projection.input_attenuation|R02|C04, C05, C06, C23, C36, C37, C38|
|I06|mlp.contribution_loss|R13|C01, C02, C03, C23, C36, C37, C38|
|I07|quant.saturation|R02|C04, C05, C06, C23, C36, C37, C38|
|I08|quant.batch_scale_crowding|R02|C04, C05, C06, C23, C36, C37, C38|
|I09|quant.scale_overestimate|R02|C04, C05, C06, C23, C36, C37, C38|
|I10|quant.activation_requant|R02|C04, C05, C06, C23, C36, C37, C38|
|I11|lm_head.vocabulary_collapse|R10|C02, C23, C33, C35, C36, C37, C38|
|I12|kv.key_quant.int4.token_post|R01|C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I13|kv.key_quant.int4.head_post|R01|C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I14|kv.key_quant.fp8_coarse.token_post|R01|C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I15|kv.key_quant.fp8_coarse.head_post|R01|C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I16|kv.key_quant.int4.token_pre|R01|C15, C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I17|kv.key_quant.int4.head_pre|R01|C15, C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I18|kv.key_quant.fp8_coarse.token_pre|R01|C15, C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I19|kv.key_quant.fp8_coarse.head_pre|R01|C15, C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I20|attention.alias_write_loss|R06|C02, C11, C23, C36, C37, C38|
|I21|vision.compute_precision|R05|C02, C10, C23, C36, C37, C38|
|I22|vision.spatial_padding|R05|C02, C10, C23, C36, C37, C38|
|I23|vision.output_gain|R05|C01, C02, C03, C23, C36, C37, C38|
|I24|norm.output_gain|R07|C01, C02, C03, C23, C36, C37, C38|
|I25|lm_head.accumulation_precision|R10|C02, C08, C23, C36, C37, C38|
|I26|projection.input_buffer_swap|R14|C04, C05, C06, C23, C26, C27, C28, C36, C37, C38|
|I27|vision.operand_quant|R05|C02, C10, C23, C36, C37, C38|
|I28|weight.scale_corruption|R03|C02, C23, C33, C35, C36, C37, C38|
|I29|rope.position_row_swap|R09|C13, C14, C23, C36, C37, C38|
|I30|projection.nonfinite|R11|C01, C02, C03, C23, C36, C37, C38|
|I31|sampling.noise_bias|R16|C22, C23, C36, C37, C38|
|I32|attention.destination_misdirect|R06|C23, C26, C27, C29, C30, C36, C37, C38|
|I33|attention.denominator_proxy|R06|C02, C12, C23, C36, C37, C38|
|I34|norm.variance_over|R07|C01, C02, C03, C23, C36, C37, C38|
|I35|norm.variance_under|R07|C01, C02, C03, C23, C36, C37, C38|
|I36|quant.scale_transfer_corruption|R02|C04, C05, C06, C23, C36, C37, C38|
|I37|quant.requant_path|R02|C02, C04, C05, C06, C07, C23, C36, C37, C38|
|I38|vision.input_quant|R05|C02, C10, C23, C36, C37, C38|
|I39|vision.compute_precision|R05|C02, C10, C23, C36, C37, C38|
|I40|quant.rounding_bias|R02|C04, C05, C06, C23, C36, C37, C38|
|I41|comm.allreduce_quant.entry||C23, C24, C36, C37, C38|
|I42|comm.allreduce_quant.native||C23, C25, C36, C37, C38|
|I43|matmul.accumulation_range|R12|C02, C04, C05, C06, C07, C23, C36, C37, C38|
|I44|kv.misdirect.in_block|R01|C16, C17, C18, C19, C20, C21, C23, C36, C37, C38|
|I45|kv.misdirect.cross_block|R01|C16, C17, C18, C19, C20, C21, C23, C36, C37, C38|
|I46|kv.tail_corruption|R01|C17, C18, C23, C26, C27, C31, C36, C37, C38|
|I47|vision.compute_precision|R05|C02, C10, C23, C36, C37, C38|
|I48|weight.bitflip_sign|R03|C02, C23, C32, C34, C36, C37, C38|
|I49|weight.zero|R03|C02, C23, C32, C34, C36, C37, C38|
|I50|weight.random|R03|C02, C23, C32, C34, C36, C37, C38|
|I51|weight.precision|R03|C02, C23, C32, C34, C36, C37, C38|
|I52|activation.bitflip_sign|R04|C01, C02, C03, C23, C36, C37, C38|
|I53|activation.bitflip_exponent|R04|C01, C02, C03, C23, C36, C37, C38|
|I54|activation.zero|R04|C01, C02, C03, C23, C36, C37, C38|
|I55|activation.nan|R04|C01, C02, C03, C23, C36, C37, C38|
|I56|activation.inf|R04|C01, C02, C03, C23, C36, C37, C38|
|I57|activation.random|R04|C01, C02, C03, C23, C36, C37, C38|
|I58|activation.precision|R04|C01, C02, C03, C23, C36, C37, C38|
|I59|kv.bitflip_sign|R01|C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I60|kv.bitflip_exponent|R01|C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I61|kv.zero|R01|C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I62|kv.nan|R01|C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I63|kv.random|R01|C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I64|kv.precision|R01|C16, C17, C18, C19, C20, C23, C36, C37, C38|
|I65|logits.nan|R08|C02, C09, C23, C36, C37, C38|
|I66|logits.inf|R08|C02, C09, C23, C36, C37, C38|
|I67|logits.random|R08|C02, C09, C23, C36, C37, C38|
