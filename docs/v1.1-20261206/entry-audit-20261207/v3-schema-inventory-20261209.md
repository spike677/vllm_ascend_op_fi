# V2 + w02 全量 schema 对账（仅设计资料）

逐页核对原件 SHA、cursor 与 total_events。没有修改算子名单或发布新候选。表中是拟议日常策略，不是实际准入结果。

| 完整 schema | 现有审查范围 | 写入参数 / 返回别名 | 拟议处理 |
|---|---|---|---|
| `_C_ascend::npu_gemma_rms_norm(Tensor x, Tensor gamma, float epsilon=9.9999999999999995e-07) -> (Tensor y, Tensor rstd)` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `_C_ascend::npu_generic_block_sparse_attention_metadata(Tensor sparse_block_idx, Tensor sparse_block_count, int num_heads_q, int num_heads_kv, int head_dim, int[] block_shape, *, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_kv=None, Tensor? seqused_q=None, Tensor? seqused_kv=None, int max_seqlen_q=-1, int max_seqlen_kv=-1, str layout_q="TND", str layout_kv="PA_BBND", int layout_sparse_pattern=4, int mask_mode=1, int quant_mode=0, int softmax_precision=1, int win_left=-1, int win_right=-1, int residual_block_mode=0, bool is_consistent_topk=False) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::__and__.Tensor(Tensor self, Tensor other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::__iand__.Tensor(Tensor(a!) self, Tensor other) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['self'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::__ior__.Tensor(Tensor(a!) self, Tensor other) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['self'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::_local_scalar_dense(Tensor self) -> Scalar` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor` | module:numeric, quant:numeric, parameter:numeric, logits:numeric, vision:numeric | [] / [] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `aten::add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['out'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::alias(Tensor(a) self) -> Tensor(a)` | logits:alias | [] / [0] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `aten::all(Tensor self) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::any(Tensor self) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::arange(Scalar end, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::bitwise_not(Tensor self) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::cat(Tensor[] tensors, int dim=0) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::clamp(Tensor self, Scalar? min=None, Scalar? max=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::clamp_max(Tensor self, Scalar max) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::clamp_min(Tensor self, Scalar min) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::clamp_min_(Tensor(a!) self, Scalar min) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['self'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::copy_(Tensor(a!) self, Tensor src, bool non_blocking=False) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['self'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::cumsum(Tensor self, int dim, *, ScalarType? dtype=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::cumsum.out(Tensor self, int dim, *, ScalarType? dtype=None, Tensor(a!) out) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['out'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::detach(Tensor(a) self) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::detach_(Tensor(a!) self) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['self'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::diff(Tensor self, int n=1, int dim=-1, Tensor? prepend=None, Tensor? append=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::div.Tensor_mode(Tensor self, Tensor other, *, str? rounding_mode) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::embedding(Tensor weight, Tensor indices, SymInt padding_idx=-1, bool scale_grad_by_freq=False, bool sparse=False) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::empty.memory_format(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::empty_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::eq.Scalar(Tensor self, Scalar other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::expand(Tensor(a) self, SymInt[] size, *, bool implicit=False) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::fill_.Scalar(Tensor(a!) self, Scalar value) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['self'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::floor_divide(Tensor self, Tensor other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::ge.Scalar(Tensor self, Scalar other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::ge.Tensor(Tensor self, Tensor other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::gt.Scalar(Tensor self, Scalar other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::gt.Tensor(Tensor self, Tensor other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::index.Tensor(Tensor self, Tensor?[] indices) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::index_select(Tensor self, int dim, Tensor index) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::is_nonzero(Tensor self) -> bool` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::is_pinned(Tensor self, Device? device=None) -> bool` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::item(Tensor self) -> Scalar` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::lift_fresh(Tensor(a) self) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor` | parameter:numeric | [] / [] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `aten::lt.Scalar(Tensor self, Scalar other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::lt.Tensor(Tensor self, Tensor other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::masked_fill_.Scalar(Tensor(a!) self, Tensor mask, Scalar value) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['self'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::max(Tensor self) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::minimum(Tensor self, Tensor other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::mul.Tensor(Tensor self, Tensor other) -> Tensor` | module:numeric, quant:numeric, parameter:numeric, logits:numeric, vision:numeric | [] / [] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `aten::new_empty(Tensor self, SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::new_full(Tensor self, SymInt[] size, Scalar fill_value, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::new_ones(Tensor self, SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::record_stream(Tensor(a!) self, Stream s) -> ()` | 未在这些 Dataflow 规则中审查 | ['self'] / [] | LIFETIME_ONLY_NO_CONSUMPTION_REVIEW_PROPOSED |
| `aten::remainder.Scalar(Tensor self, Scalar other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::repeat(Tensor self, SymInt[] repeats) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::reshape(Tensor(a) self, SymInt[] shape) -> Tensor(a)` | vision:alias | [] / [0] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `aten::resize_(Tensor(a!) self, SymInt[] size, *, MemoryFormat? memory_format=None) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['self'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::resolve_conj(Tensor(a) self) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::resolve_neg(Tensor(a) self) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::scalar_tensor(Scalar s, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::searchsorted.Tensor(Tensor sorted_sequence, Tensor self, *, bool out_int32=False, bool right=False, str? side=None, Tensor? sorter=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::select.int(Tensor(a) self, int dim, SymInt index) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::set_.source_Storage(Tensor(a!) self, Storage source) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['self'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::sigmoid(Tensor self) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::slice.Tensor(Tensor(a) self, int dim=0, SymInt? start=None, SymInt? end=None, SymInt step=1) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::split_with_sizes(Tensor(a -> *) self, SymInt[] split_sizes, int dim=0) -> Tensor(a)[]` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::squeeze.dim(Tensor(a) self, int dim) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::stack(Tensor[] tensors, int dim=0) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::sub.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::sub.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)` | 未在这些 Dataflow 规则中审查 | ['out'] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::to.device(Tensor(a) self, Device device, ScalarType dtype, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::to.dtype(Tensor(a) self, ScalarType dtype, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)` | logits:copy | [] / [0] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `aten::to.dtype_layout(Tensor(a) self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::unbind.int(Tensor(a -> *) self, int dim=0) -> Tensor(a)[]` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::unflatten.int(Tensor(a) self, int dim, SymInt[] sizes) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::unsqueeze(Tensor(a) self, int dim) -> Tensor(a)` | 未在这些 Dataflow 规则中审查 | [] / [0] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `aten::view(Tensor(a) self, SymInt[] size) -> Tensor(a)` | module:alias, quant:alias, parameter:alias, logits:alias, vision:alias | [] / [0] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `aten::where.ScalarOther(Tensor condition, Tensor self, Scalar other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::where.self(Tensor condition, Tensor self, Tensor other) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `aten::zeros(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `c10d::allgather_(Tensor[][] output_tensors, Tensor[] input_tensors, __torch__.torch.classes.c10d.ProcessGroup process_group, bool async_op=True, int timeout=-1) -> (Tensor[][], __torch__.torch.classes.c10d.Work)` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `cann_ops_transformer::lightning_indexer_metadata(int num_heads_q, int num_heads_k, int head_dim, int topk, *, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, Tensor? seqused_k=None, Tensor? cmp_residual_k=None, int? batch_size=None, int? max_seqlen_q=None, int? max_seqlen_k=None, str? layout_q=None, str? layout_k=None, int? mask_mode=None, int? cmp_ratio=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `cann_ops_transformer::text_gated_residual(Tensor x, Tensor w_down, Tensor w_up, *, Tensor? w_gate=None, int channels=4, Tensor? gamma=None, float eps=9.9999999999999995e-07, bool need_backward=False) -> (Tensor, Tensor, Tensor, Tensor, Tensor)` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `npu::npu_add_rms_norm(Tensor x1, Tensor x2, Tensor gamma, float epsilon=9.9999999999999995e-07) -> (Tensor, Tensor, Tensor)` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `npu::npu_dynamic_quant(Tensor input, *, Tensor? smooth_scales=None, Tensor? group_index=None, int? dst_type=None, str quant_mode="pertoken", float dst_type_max=0.) -> (Tensor, Tensor)` | module:numeric, quant:numeric, parameter:numeric, logits:numeric, vision:numeric | [] / [] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `npu::npu_quant_matmul(Tensor x1, Tensor x2, Tensor scale, *, Tensor? offset=None, Tensor? pertoken_scale=None, Tensor? bias=None, int? output_dtype=None, int? x1_dtype=None, int? x2_dtype=None, int? pertoken_scale_dtype=None, int? scale_dtype=None, int[]? group_sizes=None, Tensor? y_scale=None) -> Tensor` | parameter:numeric | [] / [] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `npu::npu_swiglu(Tensor input, int dim=-1) -> Tensor` | quant:numeric | [] / [] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `vllm::all_gather(Tensor tensor, SymInt dim, SymInt world_size, str group_name) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `vllm::all_reduce(Tensor tensor, str group_name) -> Tensor` | quant:numeric | [] / [] | SCOPED_EXISTING_RULE_NOT_GLOBAL_ADMISSION |
| `vllm::ascend_qsa_shared_dynamic_quant(Tensor hidden_states, Tensor positions, Tensor(a2!) output, Tensor(a3!) gate, str layer_name) -> ()` | 未在这些 Dataflow 规则中审查 | ['output', 'gate'] / [] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `vllm::maybe_all_reduce_shared_expert(Tensor shared_output, str layer_name) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `vllm::maybe_all_reduce_tensor_model_parallel(Tensor states, str layer_name) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `vllm::moe_forward_shared(Tensor hidden_states, Tensor router_logits, Tensor? shared_experts_input, Tensor? input_ids, str layer_name, SymInt hidden_dim_unpadded) -> (Tensor, Tensor)` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `vllm::qwen4_exp_amd_ple_ngram_embedding(Tensor ngram_ids, Tensor(a1!) output, str layer_name) -> ()` | 未在这些 Dataflow 规则中审查 | ['output'] / [] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `vllm::qwen4_exp_amd_ple_ngram_ids(Tensor input_ids, Tensor query_start_loc, Tensor ngram_context, Tensor(a3!) output, str layer_name) -> ()` | 未在这些 Dataflow 规则中审查 | ['output'] / [] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `vllm::qwen4_exp_ascend_hc_combine_final(Tensor residual, Tensor block_output, Tensor? injection, SymInt hc_count) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `vllm::qwen4_exp_ple_gate(Tensor key, Tensor value, Tensor hidden, Tensor norm_key_w, Tensor norm_query_w, Tensor norm_conv_w, float eps) -> (Tensor, Tensor)` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `vllm::qwen4_exp_ple_short_conv(Tensor inputs, Tensor(a1!) residual, Tensor? outer_residual, str layer_name) -> ()` | 未在这些 Dataflow 规则中审查 | ['residual'] / [] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `vllm::qwen_gdn_packed_attention_core_norm_with_output(Tensor mixed_qkvz, Tensor mixed_ba, Tensor(a2!) core_attn_out, str layer_name, bool is_prefill) -> ()` | 未在这些 Dataflow 规则中审查 | ['core_attn_out'] / [] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `vllm::triton_split_qkv_rmsnorm_mrope(Tensor qkv, Tensor q_weight, Tensor k_weight, Tensor cos_sin, SymInt num_q_heads, SymInt num_kv_heads, SymInt head_size, float eps, SymInt[] mrope_section, bool is_interleaved, SymInt? rope_dim=None, Tensor? q_bias=None, Tensor? k_bias=None, bool has_gate=False, Tensor? positions=None, float weight_offset=0.) -> (Tensor, Tensor, Tensor, Tensor)` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |
| `vllm::unified_attention_with_output(Tensor query, Tensor key, Tensor value, Tensor(a3!) output, str layer_name, Tensor? output_scale=None, Tensor(a6!)? output_block_scale=None, Tensor? kv_cache_dummy_dep=None) -> ()` | 未在这些 Dataflow 规则中审查 | ['output', 'output_block_scale'] / [] | UNKNOWN_WRITE_OR_ALIAS_REQUIRE_PRIVATE_OWNERSHIP |
| `vllm::unquantized_gemm(Tensor x, Tensor weight, Tensor? bias=None) -> Tensor` | 未在这些 Dataflow 规则中审查 | [] / [] | UNKNOWN_RECORD_ONLY_NEVER_COUNT_CONSUMPTION |

当前 w02 首次拒绝为 record_stream；在撤回的本地草案中，仅排除这一生命周期操作后，离线重放还发现 npu_add_rms_norm 的完整 schema 缺口。没有继续逐项补名单。新设计将区别未知算子、明确数值读取者和私有存储安全，批准前不启动 w03。

量化路径的 DQ/QMM 同时有专门 join/实参检查，完整 schema 在本表中列出；Tensor/Prepared 两条路径仍须分别证明。本表不能单独证明注入后的新路径、跨流完成或恢复。
