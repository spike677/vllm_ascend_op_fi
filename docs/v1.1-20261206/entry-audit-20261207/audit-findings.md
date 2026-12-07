# V01 入口审计结论（待负责人确认）

本轮完成 67 个内部配方、65 个公开名、335 个环节的静态审计。审计基准为 M05 产品提交 `eaaafee5922206f94418ab5d9e92cbba49f1943a`，审计开始时分支 HEAD `085fe653`。这不是 rc1 重新验收：rc1 不改，rc1.1 已取消，本轮不占卡、不安装、不注入、不改产品。

可以按“配方 + 部署绑定”继续设计，但不能由“不需要自建库”推出通用性。优先复用现有 M1–M4，补遗漏的入口契约和证据，暂不删除 postwrite。

## 交付导航

- **2026-12-07 设计修订 v2**：按附件367e09b0，第一批提案以[共享契约设计](deployment-binding-design.md)和[A/B/C确认单](first-batch-approval.md)为准。74条原始入口描述规范化为38个协议契约，原审计不改写为新部署通过结果。
- [契约与原句/配方映射](entry-contract-catalog.md)、[.87工作量估算](onsite87-contract-work.md)、[四种报告口径](reporting-units.md)。全部为文档提案，未实施。
- [逐项表](entry-inventory.md)：67 行 × 五环节，以及逐配方替代方案。
- [机器清单](entry-inventory.json)：每环节的层、入口、参数、守卫、六类环境依赖、0.30 推断及源码引用。
- [Native 替代评估](native-alternatives.md)：20、26、41 的三种替代方案和等价条件。
- [部署绑定设计](deployment-binding-design.md)、[档案样例](deployment-profile.example.json)：第一批、后续批次及验收条件。
- [已确认兼容性说明](compatibility-confirmed.md)：供说明书引用，不改变已冻结说明书。
- [清单核验](inventory-validation.json)：数量、覆盖和源码引用校验。

资料 03 和用户本轮附件的 SHA 分别为 `eb5fcffe163187efefe24f662153f19f67ca84450f5a63ae4a0450bf37bd2c69`、`466897b15003f8bb8607816d589663ef639108fbc280fea5b661a7a757800145`。按资料 03 分别审计位置发现、参数、实际执行、下游读取、恢复；没有用 handler 数量代替逐配方分析。

## 影响计划的六个发现

1. **“只有四项依赖原生库”必须限定为四项依赖自建故障库。** `projection.input_buffer_swap`、`attention.destination_misdirect`、`kv.tail_corruption` 依赖 postwrite；`comm.allreduce_quant.native` 依赖 HCCL 拦截库。此外，两个库配方的 INT8 权重项和四个 generic.weight 项，NPU 恢复使用 `Snapshot → PhysicalStorageWitness → libascendcl.so/aclrtMemcpy`，包含 NZ padding。它们不需要编译自己的 `.so`，仍有直接 CANN ABI 依赖。[fault_injection/b3/storage.py:169](../../../fault_injection/b3/storage.py#L169)；[src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/physical_storage_witness.py:10](../../../src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/physical_storage_witness.py#L10)

2. **20 项通用能力不只依赖角色发现。** 权重还依赖实际 INT8 布局和物理恢复；激活依赖返回结构、真实下游以及 GDN 等不透明消费者；KV 依赖新写槽、页归属、真实读取和 free 前恢复；logits 依赖 gathered 词表、实际请求行和采样消费。当前 MLA 准入仅允许 row18/22/39 三项，generic20 在 MLA 上全部被明确排除，V4 也不能凭角色近似直接进入。[fault_injection/b3/weights.py:60](../../../fault_injection/b3/weights.py#L60)；[fault_injection/b3/opaque_consumers.py:28](../../../fault_injection/b3/opaque_consumers.py#L28)；[fault_injection/b3/runtime.py:723](../../../fault_injection/b3/runtime.py#L723)；[src/demoncat/runtime/vllm_ascend/worker_extension/b3_engine.py:6](../../../src/demoncat/runtime/vllm_ascend/worker_extension/b3_engine.py#L6)；[fault_injection/b3/runtime.py:369](../../../fault_injection/b3/runtime.py#L369)；[fault_injection/b3/mla_admission.py:14](../../../fault_injection/b3/mla_admission.py#L14)

3. **集中管理的 11 个 SHA 不是全部守卫。** row12 还直接精确校验 vLLM vocab、Ascend vocab、vLLM layers/utils 三个文件；KVReleaseBarrier 直接精确校验 EngineCore、Scheduler、KVCacheManager 三个文件。六项都没有接 StackAdapter 的结构回退，在公开 0.30 上全部不匹配。必须纳入 V01，不能只扩充那 11 个条目。[src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py:21](../../../src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py#L21)；[src/demoncat/runtime/vllm_ascend/worker_extension/persistent_kv_release.py:21](../../../src/demoncat/runtime/vllm_ascend/worker_extension/persistent_kv_release.py#L21)

4. **现有 M05 已有契约回退，不是“源码一变就拒绝”。** StackAdapter 先比已知 SHA，再比审定入口、局部依赖和模块上下文的规范 AST。它能接受无语义变化的注释差异，但不是仅凭同名同签名放行未知实现。M05 已有 Prepared、norm、decoder、RoPE、attention 的 0.30 审定分支。设计应在此上补入口与现场证明，不另造自动信任任意新源码的入口。[fault_injection/b3/stack.py:54](../../../fault_injection/b3/stack.py#L54)；[fault_injection/b3/source_contracts.py:101](../../../fault_injection/b3/source_contracts.py#L101)

5. **“本次 inject 命中”与“本部署已验证”当前未闭环为同一状态。** M2 已有有界内部请求和真实帧/消费证明，失败走 clean；`environment.assess` 支持带环境身份的 validated 回执，但当前 `environment_runtime.evaluate` 没有传入持久验证档案。成功 inject 会保持开启，不等于已经完成恢复验证，也不会自动登记 L3。新设计要把 clean 后的恢复结果合入档案，才形成部署验证记录。[fault_injection/b3/environment_runtime.py:88](../../../fault_injection/b3/environment_runtime.py#L88)；[fault_injection/b3/environment.py:15](../../../fault_injection/b3/environment.py#L15)

6. **声明的语义必须与实施位置分开。** row28 是 FIA 最后行输出/64，未动分母；row30/18 是 norm 返回值增益，未动 variance；row39 是最后行前 K/64 积和的替换，未动真实累加器；row19 是实际操作数的低精度分段重算。视觉 compute_precision 改真实卷积操作数的精度，不是证明硬件内部累加方式改变。逐项表已列明，不提升历史资格。[fault_injection/b3/attention.py:24](../../../fault_injection/b3/attention.py#L24)；[fault_injection/b3/runtime.py:579](../../../fault_injection/b3/runtime.py#L579)；[fault_injection/b3/matmul.py:22](../../../fault_injection/b3/matmul.py#L22)；[fault_injection/b3/matmul.py:7](../../../fault_injection/b3/matmul.py#L7)；[fault_injection/b3/vision.py:38](../../../fault_injection/b3/vision.py#L38)

## 0.30 静态对比：具体变化及处理

重新计算了公开原件 3193 个 Python 文件 SHA：vLLM 2479 个、vLLM-Ascend 714 个，全部符合存档。固定提交分别是 `ced6857afa0ea7b2e3f0846a62e1394e90f15607`、`c09d3e20b9c45c80b34ae3781440d90904a44023`。黄区此前确认公共文件一致；这里不扩大为私有插件、torch_npu 二进制、CANN、启动配置也相同。

|入口|公开 0.30 事实|四类适配推断与当前状态|
|---|---|---|
|模型模块/返回值|Qwen3.5 decoder 有 full/linear 分支，norm 返回 `(hidden,residual)`；SP 有 gather/scatter。[vllm_ascend/patch/worker/patch_qwen3_5.py:135](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/patch/worker/patch_qwen3_5.py#L135)|重新发现目标；实际参数/有效行需重核。输出 hook 在非融合等价返回处可以保留；融合隐藏时才更换执行位置。|
|动态量化|prepare 先产生 `PreparedLinearInput`，apply 可能没有 DQ；scale 二维分支 squeeze 后再 unsqueeze 输出。[vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py:94](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L94)；[vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py:104](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L104)|调整参数读取。M05 已接 7 个 quant handler；input_gain、native_input、row39 的 Prepared 分支未接，应回到真正浮点 producer，不能由 INT8 逆推。|
|norm 与 row26|新 norm 调 `_C_ascend::npu_add_rms_norm_bias(x1,x2,gamma,beta,epsilon)`。[vllm_ascend/ops/layernorm.py:81](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/layernorm.py#L81)|调整参数/alias 识别，M05 已接非 SP 分支；SP 的 FIA 全行与 residual 本地行不等价，保持 unknown。|
|RoPE|Qwen 多模态分支扩展位置、转换 cache 的 device/dtype；另有非多模态路径。[vllm_ascend/patch/worker/patch_qwen3_5.py:52](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/patch/worker/patch_qwen3_5.py#L52)|调整参数读取；M05 只接审定多模态分支。pre-RoPE 四档还依赖只读 kernel 参考重算，不是仅模块参数。|
|KV writer/reader|canonical writer 仍在；PCP 在内部 gather K/V，临时换 slot_mapping 和 num_actual_tokens；reader 可选 paged attention。[vllm_ascend/attention/attention_v1.py:1170](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1170)；[vllm_ascend/attention/attention_v1.py:1209](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1209)；[vllm_ascend/attention/attention_v1.py:1248](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1248)|调整行/页参数和恢复绑定；PCP 未接。row41 若实际走 PA，须更换/补充执行入口，不能把 writer 成功当 FIA 读取。|
|KV 释放|EngineCore.step、Scheduler._free_request_blocks、KVCacheManager.free 的公共文件均改变。[vllm/v1/engine/core.py:589](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/engine/core.py#L589)；[vllm/v1/core/sched/scheduler.py:2610](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/sched/scheduler.py#L2610)；[vllm/v1/core/kv_cache_manager.py:603](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/core/kv_cache_manager.py#L603)|调整控制边界参数/行为契约；当前三份硬 SHA 拒绝。还需验证 sync engine、独占页、非 prefix cache 等限制，不能直接换 SHA。|
|GDN 消费|BaseDeviceAdaptor 的 gating 仍调同一 Triton 函数，但 DeviceOperator 现由 hardware profile 选择。[vllm_ascend/device/device_op.py:941](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/device/device_op.py#L941)|重新发现真实 reader、复审绑定及模块上下文。kernel 守卫可过，device 守卫不通过；当前额外按 kind 检查会阻塞多个本不一定实际读 GDN 的项。|
|随机采样|noise 在 global_stream 生成，当前流等待后 division。[vllm_ascend/sample/sampler.py:18](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/sample/sampler.py#L18)|调整参数/流契约审查；`div_(q)` 仍在，但源码契约目前拒绝。贪心请求没有该消费点。|
|LM-head|UnquantizedEmbeddingMethod.apply 仍为真实 linear。[vllm/model_executor/layers/vocab_parallel_embedding.py:72](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/vocab_parallel_embedding.py#L72)|重新发现词表 shard、核对 untied/ND/derived；补三份源码契约。不能把非目标 rank 合法零写入算失败，也不能把任意零写入算通过。|
|视觉 Conv3d|Ascend `forward_oot → _forward_conv → F.conv3d`；基类另有 linear 备选。[vllm_ascend/ops/conv.py:24](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/conv.py#L24)；[vllm/model_executor/layers/conv.py:182](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/conv.py#L182)；[vllm/model_executor/layers/conv.py:167](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/model_executor/layers/conv.py#L167)|重新发现真实视觉塔和函数对象；实际卷积路径可保留，若走 linear 则更换入口/另行证明，不能只查类名。|
|TP/HCCL|GroupCoordinator 可走 custom-op；底层 base communicator 调 dist.all_reduce。[vllm/distributed/parallel_state.py:721](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/distributed/parallel_state.py#L721)；[vllm/distributed/device_communicators/base_device_communicator.py:231](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/distributed/device_communicators/base_device_communicator.py#L231)|重新发现实际组/路由，复审参数与源码；Native 的 HcclAllReduce 拦截还须现场命中。仅 ABI/架构/符号不适配时重新编译。|
|MLA RoPE|两个 preprocess 新增 `written_kv=None`，非空时可绕过本次 K writer。[vllm_ascend/attention/mla_v1.py:3254](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/mla_v1.py#L3254)；[vllm_ascend/attention/mla_v1.py:3294](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/mla_v1.py#L3294)|调整签名和 Q/K 消费次序；若 K 已提前写，需要更换 K 端执行位置。当前四参数/固定 Q→KV 顺序拒绝是合理的，不能略过新参数。|

当前代码的静态源码检查结果：主路径 18 个守卫中 8 项可通过、10 项拒绝；另检查 MLA 3 项均拒绝。它们不是 18/21 个能力的数量，也不是“8 项已在 0.30 实测”。逐守卫结果在 JSON；每个配方列出自己实际依赖的拒绝项。

### 必须保留的限制

- row26 目前固定 `[T,3072] → [T,5120]`，单请求且最多 3276 行。改变 TP、模型维度不能只更新部署名字；`.87 V4 TP8+EP` 不满足本绑定的推定前提。[fault_injection/b3/row26.py:17](../../../fault_injection/b3/row26.py#L17)
- `inf_last` 当前实际用返回 Tensor 的最后一行；这不自动证明有 padding 时还是最后有效 token。参数边界档案必须补有效行证明。[fault_injection/b3/runtime.py:579](../../../fault_injection/b3/runtime.py#L579)
- Dispatch 中多个 NPU 算子按 schema 的尾名匹配，不都检查完整 namespace/overload；清单如实记为 selector。新契约应保存现场完整 schema、写 alias 和返回别名，不能从 Python API 名字臆测二进制签名。
- KV dispatcher 当前从 row14.token_post 的目标集建立，控制面页屏障还有进程级初始化。逐能力列表可用不代表所有服务启动开关已经跨版本适配。[fault_injection/b3/runtime.py:723](../../../fault_injection/b3/runtime.py#L723)；[src/demoncat/runtime/vllm_ascend/worker_extension/b3_engine.py:6](../../../src/demoncat/runtime/vllm_ascend/worker_extension/b3_engine.py#L6)
- 稳定入口优先不等于把全部能力搬到模块输出。alias 丢写、KV 错位、噪声偏置和发送端量化搬到输出后会改变机理。

## 本轮完成与待确认

清单数量、65/67 映射、五环节覆盖、125 个源码位置及公共文件 manifest 均已核对（含两处 C++ norm schema/返回值固定来源）。本轮没有运行模型、GPU/NPU、资格登记或故障测试。

修订后的第一批按共享契约 A（底座5项）→ B（计算/存储19项）→ C（KV/attention/Native14项）提请确认，不再按generic名字数量安排适配。执行层固定；本表“更换执行位置”仅允许同层重新发现，跨层必须新配方版本、人工批准并标效果模拟。Native去依赖不在本批；第39行数学、Y1待定规则和rc1不在本轮修改范围。确认前仅修改设计文档。
