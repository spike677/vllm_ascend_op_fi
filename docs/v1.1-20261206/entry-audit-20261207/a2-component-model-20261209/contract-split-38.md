# 38个契约：接口与实现拆分（设计）

原契约的数学、消费和恢复条件全部保留；通用接口不是放宽现有实现准入。

| 契约 | 组件 | 通用要求 | 当前实现/绑定 |
|---|---|---|---|
| C01 | Topology | Replace a real module return with matching structure and valid rows | 真实模块返回替换；roles, replace, hooks, p_decoder |
| C02 | Operator | Prove a numerical consumer reads the replacement, tracking aliases and copies | 结果到数值消费者的关联；consume, copies |
| C03 | Operator | Prove an opaque recurrent operator reads its designated numerical input | 不透明 GDN 数值读取；opaque, opaque_install, p_gdn, p_gdn_kernel |
| C04 | Quantization | Identify actual linear operands, scale roles and quantization method | 量化线性调用及输入角色；quant_install, quant_guard, p_quant |
| C05 | Quantization | Join a dynamic quant producer and the actual matrix-multiply consumer | 真实 DynamicQuant→QMM 配对；quant, quant_pair, quant_guard, p_quant, p_prepared |
| C06 | Quantization | Join prepared floating producer to exactly one consumer in the same frame | Prepared 浮点生产与一次消费；prepared, prepared_producer, prepared_ledger, p_quant_prepare |
| C07 | Quantization | Replace a real matrix-multiply result after its calculation | 真实 QMM 返回的替换；quant, range_math, p_quant |
| C08 | Quantization | Identify the actual LM-head matrix multiply and owning vocabulary partition | LM-head 实际矩阵乘边界；head, head_math, lm_audit, p_head, p_lm.ascend_vocab, p_lm.utils |
| C09 | Runner | Associate gathered vocabulary rows with the real sampler and request frame | 汇总 logits 到实际采样；generic_logits, steps, p_logits, p_sample |
| C10 | Topology | Identify a real visual convolution, its parameters and numerical consumer | 真实视觉 Conv3d 参数与消费；vision, vision_guard, vision_install, conv_schema, p_conv, p_conv_base, p_conv_linear |
| C11 | AttentionCache | Prove natural base/view alias semantics at the attention destination | 天然 attention base/view 丢写边界；alias, p_backend |
| C12 | AttentionCache | Identify a real attention result and its downstream numerical read | 实际 FIA 返回边界；attention, attention_guard, p_fia |
| C13 | AttentionCache | Identify fused rotary operands, positions and actual consumption | 融合 QKV RoPE 的参数消费；rope, rope_guard, rope_install, p_rope, p_rope_kernel |
| C14 | AttentionCache | Identify rotary operands inside compressed attention preprocessing | MLA 预处理内 Q/K rotary 消费；mla, mla_rope, p_mla_prefill, p_mla_decode, p_mla_rotary, p_mla_model |
| C15 | AttentionCache | Identify immutable pre-rotary source for the approved reference calculation | pre-RoPE 量化参考的只读重算；key_quant, rope, p_rope_kernel |
| C16 | AttentionCache | Identify new key/value writer, valid rows and post-write bytes | 实际新 K/V 写入边界；kv_activate, kv_writer, p_writer, p_writer2, p_pcp |
| C17 | AttentionCache | Join request generation, token row, state owner, slot and page generation | 调度请求到 token/slot/page 的拥有者关联；steps, frame, page_notice, barrier_lifecycle, p_engine |
| C18 | AttentionCache | Prove the full attention reader consumes the owned cache bytes | FIA 对真实 KV 的读取；consume, tail, p_fia, p_backend_impl |
| C19 | AttentionCache | Prove the paged reader consumes the owned cache bytes | paged-attention 对真实 KV 的读取；consume, p_backend_impl |
| C20 | AttentionCache | Drain readers, restore and verify bytes before legal page release | 页释放前 drain/restore/free 协议；barrier, barrier_guard, barrier_lifecycle, slot_ledger, slot_release, p_engine, p_free_request, p_free |
| C21 | AttentionCache | Identify a permitted same-request destination slot after the writer | writer 完成后的同请求错槽写；misdirect, destination, slot_ledger |
| C22 | Runner | Identify actual random noise and the probability division consuming it | 真实随机噪声 division 边界；sampling, sampling_install, p_sampling |
| C23 | SharedControl | Prove actual TP membership and all-rank admission/rejection protocol | 实际 TP 组与全 rank 元数据协议；group, frame, comm_guard, p_tp, p_tp_base |
| C24 | Operator | Identify the actual collective send buffer and group | TP all_reduce 真实发送入口；comm, comm_install, p_tp, p_tp_base |
| C25 | Native | Arm, observe real collective ABI call and disarm the owned region | Native HcclAllReduce arm→call→disarm；hccl, hccl_cpp, native_build |
| C26 | Native | Acquire and submit an owned region under the declared ABI limits | 有主区域 acquire/submit ABI；native_regions, native_factory, native_config, postwrite_cpp |
| C27 | Native | Prove consumption, restore and release under the declared ABI | consumed→restore→release ABI；native_complete, native_regions, postwrite_cpp |
| C28 | Native | Overwrite the approved input region in the same storage for one real consumer | row20 同 storage 临时输入覆盖；native, native_guard, native_norm, quant_pair |
| C29 | AttentionCache | Capture all valid token rows of the real attention output | FIA 全部有效行捕获；row26_capture, p_fia, p_backend_impl |
| C30 | Native | Temporarily overwrite the approved residual subregion and restore after consumption | row26 residual 整块临时覆盖；row26, row26_prepare, row26_limit, p_norm, p_norm_cpp_schema, p_norm_cpp_return |
| C31 | Native | Lease the approved value-cache tail after its real writer until its consumer | row41 post-writer V 尾部短租约；tail, kv_writer, native_regions |
| C32 | Storage | Write an owned physical weight region without confusing packed/logical elements | INT8 实权重的物理区域写入；weights, snapshot, physical, p_weight_load |
| C33 | Storage | Write the approved scale/vocabulary subregion with real shard ownership | ND scale/词表分片写入；weights, vocab, scales, lm_audit, p_head, p_lm.ascend_vocab, p_lm.utils |
| C34 | Storage | Snapshot physical storage, restore exact bytes and verify completion | 物理存储快照及 ACL 恢复；snapshot, physical |
| C35 | Storage | Snapshot and restore a dense logical subregion with exact bounds | ND 子区域快照与恢复；dense_snapshot, vocab, scales |
| C36 | Runner | Join real model steps, prepared rows, sampling and request frame lifecycle | 真实执行步/采样/请求帧；steps, frame, p_execute, p_sample, p_logits |
| C37 | SharedControl | Prove host entry, function identity and exclusive binding ownership | 宿主入口与全局绑定所有权；pin, binding, stack, source_contract, env |
| C38 | SharedControl | Drain, fence, clean and audit all ranks without claiming uncertain recovery | clean/fence/audit 的统一关闭协议；clean, audit, env, states |
