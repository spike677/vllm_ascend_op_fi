# 20 / 26 / 41：能否移除 postwrite

结论：**三个项的故障数值可以用框架可见张量表达，但目前不能认定已有等价的完整恢复协议。** 可以在获批后验证同 storage 的张量写入方案；本轮只交设计，不删库，不改故障数学。私有参数替换与模块输出模拟是另外两种语义，不能拿它们的效果图证明原生写入等价。

## 现有合同与三种候选

现有 `NativeRegions` 把 Tensor/Storage 强引用、区间、owner/代际、线程、当前 NPU stream、版本、写提交/完成、读完成事件、restore/release 绑定起来。一个 region 最大 1 MiB；`owned_copy` 一对源/目标各占一份 lease，总量预算同时检查。restore 在真实 reader 完成、事件同步后执行，`clean` 拒绝非零 region，不用旧快照覆盖合法新写入。[fault_injection/engines/native_regions.py:14](../../../fault_injection/engines/native_regions.py#L14)；[fault_injection/b3/native.py:40](../../../fault_injection/b3/native.py#L40)；[fault_injection/b3/native.py:59](../../../fault_injection/b3/native.py#L59)；[fault_injection/b3/runtime.py:875](../../../fault_injection/b3/runtime.py#L875)

|方案|能保持什么|不能直接声称什么|
|---|---|---|
|A：原对象同 storage 的 copy_/index_copy_，保存原字节，真正 reader 后恢复|目标对象/指针不换；给同一个算子读到相同值；有机会等价逻辑故障|Python copy 会改变有版本计数的 Tensor；inference Tensor 的 `_version` 也可能不可用。不能照搬 Native 的版本检查；仍需流/事件、合法后写、异常恢复账本。|
|B：给原算子传一个私有参数副本|只读且不观察指针/别名的算子，在布局/dtype/shape相同下有机会算出相同结果；原对象不需恢复|不再发生原目标 buffer 的写入；其他别名读取者看不到故障；不等价于写错目标/地址语义。必须另命名或明确为参数代理。|
|C：在模块返回值上造异常|最容易隔离，通常不需恢复持久字节|只能证明结果异常；不能证明量化输入、residual 或真实 KV buffer 被指定 reader 消费。|

`_disable_current_modes` 只避免自递归观测，**不提供跨流互斥、reader 完成或合法写入保护**。参数等价还要覆盖 alias annotations、actual returned storage，以及异步算子执行期，不能只看 `func()` 已返回。

## 第20行 projection.input_buffer_swap

现状：模块层取同一 decoder 的真实 norm residual；在目标 scheme.apply 的 `npu_dynamic_quant(x)` 内，将同形 BF16 residual 原生复制到原输入 `x` 的整块 storage。原 DQ 执行后完成事件、恢复 `x`；QMM 再消费这次产生的 q/scale。单请求、同形、连续、不共享 storage、目标本地宽度=残差宽度。[fault_injection/b3/quant.py:53](../../../fault_injection/b3/quant.py#L53)；[fault_injection/b3/native.py:125](../../../fault_injection/b3/native.py#L125)；[fault_injection/b3/model_roles.py:3](../../../fault_injection/b3/model_roles.py#L3)

- **方案 A 可作为首个去 Native 试验。** `saved=x.clone(); x.copy_(residual); real_DQ(x); reader_event; x.copy_(saved)` 的数值目的相同，但必须先确认实际 DQ 参数就是 x、没有输入写 alias、没有其他并发别名 reader。新账本单独区分本工具 copy 的版本变化和外部合法写入，不能修改版本计数来“过守卫”。保留整个操作前的预算检查和一半写入失败路径。
- **方案 B 只具参数替换语义。** `real_DQ(residual_private)` 可在纯读取/同布局下得到相同 q/scale；原 x 地址从未被改，不能继续按“原输入 buffer 写错来源”登记。
- **模块输出不能等价替代。** QMM 后乘值既不复现饱和也不证明 DQ 读了被改输入。
- **0.30 差异**：Prepared 输入时 apply 内不做 DQ，M05 明确拒绝这个 handler。需要在 prepare 的浮点输入端重选执行位置，并关联其后 QMM；不能把 prepared INT8 改动叫作当前原机理。[vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py:94](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L94)；[vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py:104](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py#L104)；[fault_injection/b3/prepared_runtime.py:63](../../../fault_injection/b3/prepared_runtime.py#L63)

## 第26行 attention.destination_misdirect

现状：`FIACapture` 取同一层/步骤/请求的实际 FIA 全部有效行；residual 克隆整块，再把前3072列换成 FIA，后2048列不变；原生整块写回 residual[:T]，执行一次真实 post-attention add-rms-norm，恢复旧输入 residual。若 consumer 可能合法原位写或返回旧 residual 的 storage 别名，拒绝旧快照恢复。[fault_injection/b3/row26.py:41](../../../fault_injection/b3/row26.py#L41)；[fault_injection/b3/row26.py:17](../../../fault_injection/b3/row26.py#L17)；[fault_injection/b3/row26.py:72](../../../fault_injection/b3/row26.py#L72)

公开 0.30 norm 的 schema 是 `npu_add_rms_norm_bias(Tensor x1, Tensor x2, Tensor gamma, Tensor? beta=None, float epsilon=1e-6) -> (Tensor y, Tensor rstd, Tensor x)`；无输入写 alias，C++ 用三个 `at::empty` 建返回值。这支持“可评估只读参数替代”，但还要核对现场加载的二进制和 storage。

- [固定源码 schema，torch_binding.cpp:3071](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/csrc/torch_binding.cpp#L3071)。本地摘录 SHA `a6d15a3ea389c8b99a9920f3bd69c320fb7b4ff87ebfe16122c9f7bdd8009b66`。
- C++ 返回值分配：[csrc/moe/add_rms_norm_bias/add_rms_norm_bias_torch_adpt.h:46](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/csrc/moe/add_rms_norm_bias/add_rms_norm_bias_torch_adpt.h#L46)。文件已固定保存，SHA `2c7d886260aa8dc037dcdfc139c41901f53e99b3ffaac54d4da5e39e12d39c9a`；主调用是 `aclnnAddRmsNormBias`。

**方案 A：有条件可等价，不能省去恢复账本。** 仍写同 storage 的完整 residual[:T]，reader 读取相同完整矩阵；保存/恢复采用 int16 或 uint8 字节校验，包括 NaN payload 和负零。SP 下本地 residual 与 FIA 行数不一致，不能用截断、补齐或重复行来凑。新实现不能顺便扩大固定的3072/5120范围。

**方案 B：数值可比，写错目标机理不等价。** 给 norm 的 x2 传 private residual，可让该次 norm 算到同值；原 residual 的所有别名没有被改。需要作为单独参数代理，不冒用 Native 写入/恢复证据。**方案 C** 在 norm 返回后乘值与跨来源写入无关。

当前最大行数按两份完整 BF16 region 计：

`min(64 MiB / 2, (256 leases / 2) × 1 MiB) / (5120 × 2 bytes) = floor(32 MiB / 10240) = 3276`。

不是每行2个lease；实现是完整缓冲区按≤1MiB分块。3277行整次拒绝；就算新方案取消 Native 资源限制，扩大范围也属于另外的配方/部署变更。[fault_injection/b3/row26.py:13](../../../fault_injection/b3/row26.py#L13)；[fault_injection/b3/native.py:40](../../../fault_injection/b3/native.py#L40)

## 第41行 kv.tail_corruption

现状是 **V**，不是 K：真实 writer 已完成新 token 的 V 写入，decode 且 count=1/token_start>0；证明新 V 与缓存槽一致后，在真实 paged FIA 前将该槽每 head 最后32列置零。FIA读取完成、事件同步后恢复到 **writer 已完成之后的新 V**，并归零 lease。[fault_injection/b3/runtime.py:723](../../../fault_injection/b3/runtime.py#L723)；[fault_injection/b3/native.py:83](../../../fault_injection/b3/native.py#L83)

- **方案 A 在ND BF16已审定布局中有条件可等价。** 缓存实际槽 `region` 仍是同 storage；先保留已写的新 V，局部置零，真实 reader 后恢复。这不同于 row14 的“请求结束前恢复新槽旧字节”。如移到统一 SlotLedger，必须增加短租约语义，不能复用错了时间点。
- **方案 B 代价大且语义不同。** FIA接收整个value_cache及block_table，不能只替换一小片参数就声称等价。克隆完整cache会改变storage/性能/预算；改metadata也改变故障定义。
- **方案 C 不等价**：attention输出变化不能证明新V尾列损坏。
- **0.30** 既可能走FIA，也可能走PA。通用KV reader清单认识PA，但当前KVTail只拦FIA；新入口须单独证明同槽真实读取。PCP/cache共享/压缩格式继续不适用。[vllm_ascend/attention/attention_v1.py:1248](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L1248)；[vllm_ascend/attention/attention_v1.py:875](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/attention/attention_v1.py#L875)

## 去 Native 的最小验收（实施前确认）

先做 A2 同一冻结数学/输入对照，逐项验证 A 与原 Native 的实际消费参数、故障输出、clean 后完整输出相同；不要用仅CPU张量相等代替上卡。顺序建议20→26→41，每项独立绑定和回退。

1. CPU：同storage/shape/stride、非alias返回、外部合法写入、源目标重叠、预算整体拒绝、写前/写中/读后/恢复失败、单rank失败一致性。
2. A2：双rank至少两个owner；真正reader事件；完整输入区域恢复（NaN payload/负零）；故障与Native输出对照；恢复后新请求；资源和帧账本归零。
3. 异步/并发：实际同stream顺序和跨流依赖；业务进入控制边界先排空；不能证明恢复即隔离，不用finally强写旧值。
4. .87：先无写观测schema、调用分支、storage、stream、有效行；再按该部署单独测试。A2通过不替代A3/0.30。

HCCL Native 保留真实HcclAllReduce入口。已有 `comm.allreduce_quant.entry` 可选，但前端入口证明不替代Native证明。构建/无设备工具已存在，见设计稿，不能把“重新编译”当作所有版本变化的固定动作。
