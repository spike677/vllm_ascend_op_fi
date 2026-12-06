# 0.26 rc1 → 0.30 源码入口审查

2026-12-06；只读档案，不添加运行准入。0.26以c22固定SHA及a04实际容器为准；0.30固定公开commit。

|入口|文件结果|0.26 SHA|0.30 SHA|
|---|---|---|---|
|attention.backend|DRIFT|4ba903ee8afb23012e78870034b1280039ccf81edb41b8e16f00e6e5bbc4c076|bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba|
|rope.attention|DRIFT|cf7ec7aae45bc83c5a08020210c22b698e8f8cd2629179a85ac7d3e1d1419127|d03acb92eb9f42070bb3097d4ec5536fdaa12e8fb7ab19932b83bda12bd45737|
|rope.kernel|MATCH|ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d|ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d|
|quant.dynamic|DRIFT|ac9bd6ec05356b639665ec05ae21b19e1d0f0dc6723f7568b2f0ab70821285de|a67601ee596d9aa4ae72ea3638f67ff7236cd8df884564bcd19f33653a1e0910|
|native.decoder|DRIFT|b642c10eb68978ca0df25f92ea866add08b31e654d99e78eaac0195d8bc6c74b|4fa5112ac2bf7886d41d9e1f6c3da8793620d1ec49c961b31e9609459a6a7f7a|
|native.norm|DRIFT|b173bf93aa86da125c02b8e2e3b3711ae8128742b7b0a4ffb2a7232433ed6755|1770057c3cd170a7433910fc02db2a36bf0443eb218215a243db31761b95e4a6|
|sampling.exponential|DRIFT|59c614b5a2264c3762bb32529e0da5a4c40fab045ad2680dfb7e7be114c0e38d|867f1770614bb594baf5ecfb858aa4a20dc413cbfbe4f94e06b3786900b581ee|
|gdn.device|DRIFT|9b78eaa5232b6aba526d1ab23e04955b4b932e1cef4ef8d392891b00badec827|f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9|
|gdn.kernel|MATCH|5587bf3440e64eda125899f5de2d1ab609061e2b5336f847af101ada51d81058|5587bf3440e64eda125899f5de2d1ab609061e2b5336f847af101ada51d81058|
|tp.parallel_state|DRIFT|ecfa5eeda697e9982591c93eca835fcc53463267c1c22110700819efcecee74f|d9b10ad56833ebc08a753e1a050ef0989c30d4134021b7b7b00150b7bd01adc6|
|tp.communicator|DRIFT|c4fafc71bbb3a7652ecdf425bf116e3a9ad203ba44baf005cbab5db88a8b8221|4a7670f12ed7c7621b25d476e2687c24ca01f3be183fff4a6a25337596fe506b|
|runner.actual_binding|DRIFT|4699af75ac8b4b55283d55190365e93d13820a05888bfa65aea8746deabc4d3a|7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e|
|sampler.actual_binding|DRIFT|315af950ef4c35fced53dc3a5df49a80af20b47e417e8f12bf315f535769bab2|f95805b2c6d06218c724826aa5f881a606e8d0a534a566aee7c85948520dd216|
|gdn.actual_binding|DRIFT|4e0663d014503b49ce68e36b95a4dd728e33671983d4d8788db0dbfb9cea64f6|5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed|

11个固定SHA：2相同、9漂移、0文件缺失。另审实际runner/sampler/GDN绑定3项。函数签名及AST比较如下；AST相同不等于依赖闭包或运行分支已通过。

## attention.backend

- `AscendAttentionBackendImpl.forward`：DRIFT；0.26 `self, layer: AttentionLayer, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kv_cache: tuple[torch.Tensor], attn_metadata: AscendMetadata, output: torch.Tensor | None=None, output_scale: torch.Tensor | None=None, output_block_scale: torch.Tensor | None=None` → 0.30 `self, layer: AttentionLayer, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kv_cache: tuple[torch.Tensor], attn_metadata: AscendMetadata, output: torch.Tensor | None=None, output_scale: torch.Tensor | None=None, output_block_scale: torch.Tensor | None=None`。
  新增调用：self._reshape_and_cache_pcp；移除调用：。
- `AscendAttentionBackendImpl.forward_impl`：DRIFT；0.26 `self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kv_cache: tuple[torch.Tensor], attn_metadata: AscendMetadata, output: torch.Tensor` → 0.30 `self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kv_cache: tuple[torch.Tensor], attn_metadata: AscendMetadata, output: torch.Tensor`。
  新增调用：attention_transfer_window；移除调用：record_attention_compute_start。

## rope.attention

- `AscendQwen3NextAttention.forward`：DRIFT；0.26 `self, positions: torch.Tensor, hidden_states: torch.Tensor, output: torch.Tensor=None` → 0.30 `self, positions: torch.Tensor, hidden_states: torch.Tensor, output: torch.Tensor=None`。
  新增调用：_uses_multimodal_rope, positions.unsqueeze, positions.unsqueeze(0).expand；移除调用：。

## rope.kernel

- `triton_split_qkv_rmsnorm_mrope`：MATCH；0.26 `qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, cos_sin: torch.Tensor, num_q_heads: int, num_kv_heads: int, head_size: int, eps: float, mrope_section: list[int], is_interleaved: bool, rope_dim: int | None=None, q_bias: torch.Tensor | None=None, k_bias: torch.Tensor | None=None, has_gate: bool=False` → 0.30 `qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, cos_sin: torch.Tensor, num_q_heads: int, num_kv_heads: int, head_size: int, eps: float, mrope_section: list[int], is_interleaved: bool, rope_dim: int | None=None, q_bias: torch.Tensor | None=None, k_bias: torch.Tensor | None=None, has_gate: bool=False`。

## quant.dynamic

- `AscendW8A8DynamicLinearMethod.apply`：DRIFT；0.26 `self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None=None, tp_rank: int | None=0` → 0.30 `self, layer: torch.nn.Module, x: torch.Tensor | PreparedLinearInput, bias: torch.Tensor | None=None, tp_rank: int | None=0`。
  新增调用：；移除调用：getattr, torch.cat。
- `AscendW8A8DynamicLinearMethod.process_weights_after_loading`：DRIFT；0.26 `self, layer` → 0.30 `self, layer`。
  新增调用：；移除调用：enable_dsa_cp, getattr, layer.weight.data[:, :chunk_size].contiguous, layer.weight.data[:, chunk_size:].contiguous, layer.weight_1_scale.to, layer.weight_2_scale.to, layer.weight_offset.data[:chunk_size].flatten, layer.weight_offset.data[:chunk_size].flatten().contiguous, layer.weight_offset.data[chunk_size:].flatten, layer.weight_offset.data[chunk_size:].flatten().contiguous, layer.weight_scale.data[:chunk_size].flatten, layer.weight_scale.data[:chunk_size].flatten().contiguous, layer.weight_scale.data[chunk_size:].flatten, layer.weight_scale.data[chunk_size:].flatten().contiguous。

## native.decoder

- `Qwen3NextDecoderLayer.forward`：DRIFT；0.26 `self, hidden_states: torch.Tensor, residual: torch.Tensor | None, positions: torch.Tensor=None, **kwargs: object` → 0.30 `self, hidden_states: torch.Tensor, residual: torch.Tensor | None, positions: torch.Tensor, **kwargs: object`。
  新增调用：；移除调用：sequence_parallel_chunk。

## native.norm

- `AscendRMSNorm.forward_oot`：DRIFT；0.26 `self, x: torch.Tensor, residual: torch.Tensor | None=None` → 0.30 `self, x: torch.Tensor, residual: torch.Tensor | None=None`。
  新增调用：；移除调用：torch.ops.vllm.maybe_chunk_residual, torch_npu.npu_add_rms_norm。
- `AscendGemmaRMSNorm.forward_oot`：DRIFT；0.26 `self, x: torch.Tensor, residual: torch.Tensor | None=None` → 0.30 `self, x: torch.Tensor, residual: torch.Tensor | None=None`。
  新增调用：；移除调用：torch.ops.vllm.maybe_chunk_residual。

## sampling.exponential

- `random_sample`：MATCH；0.26 `probs: torch.Tensor, generators: dict[int, torch.Generator]` → 0.30 `probs: torch.Tensor, generators: dict[int, torch.Generator]`。

## gdn.device

- `DeviceOperator.fused_gdn_gating`：MATCH；0.26 `A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor` → 0.30 `A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor`。

## gdn.kernel

- `fused_gdn_gating_patch`：MATCH；0.26 `A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor, beta: float=1.0, threshold: float=20.0` → 0.30 `A_log: torch.Tensor, a: torch.Tensor, b: torch.Tensor, dt_bias: torch.Tensor, beta: float=1.0, threshold: float=20.0`。

## tp.parallel_state

- `GroupCoordinator.all_reduce`：MATCH；0.26 `self, input_: torch.Tensor` → 0.30 `self, input_: torch.Tensor`。
- `get_tp_group`：MATCH；0.26 `` → 0.30 ``。

## tp.communicator

- `DeviceCommunicatorBase.all_reduce`：MATCH；0.26 `self, input_: torch.Tensor` → 0.30 `self, input_: torch.Tensor`。

## runner.actual_binding

- `NPUModelRunner.execute_model`：DRIFT；0.26 `self, scheduler_output: 'SchedulerOutput', intermediate_tensors: IntermediateTensors | None=None` → 0.30 `self, scheduler_output: 'SchedulerOutput', intermediate_tensors: IntermediateTensors | None=None`。
  新增调用：_finish_profiling_chunk_timing, _start_profiling_chunk_timing, active_device_metadata_executor.release, bool, callable, mamba_copy_connector.finish_mamba_state_copy, np.any, prepare_mamba_state_copy, self._get_ascend_mamba_state_copy_funcs, self._prepare_device_metadata_for_forward, self._restore_c8_mxfp_loaded_v_scales, self.kvpp.complete_forward, self.kvpp.prepare_forward；移除调用：deepcopy, self._sync_device, self.model.get_mamba_state_copy_func, self.routed_experts_capturer.clear_buffer, time.perf_counter。
- `NPUModelRunner.sample_tokens`：DRIFT；0.26 `self, grammar_output: 'GrammarOutput | None'` → 0.30 `self, grammar_output: 'GrammarOutput | None'`。
  新增调用：self._input_fits_in_drafter, self._skip_drafting；移除调用：RoutedExpertsLists, RoutedExpertsTensors, buf[:total].clone, hasattr, self._sync_device, self.routed_experts_capturer.get_device_buffer, self.routed_experts_cpu[:total].numpy, self.routed_experts_slot_mapping_cpu[:total].numpy, self.routed_experts_slot_mapping_device[:total].clone, time.perf_counter。
- `NPUModelRunner._model_forward`：DRIFT；0.26 `self, num_tokens_padded: int, input_ids: torch.Tensor | None=None, positions: torch.Tensor | None=None, intermediate_tensors: IntermediateTensors | None=None, inputs_embeds: torch.Tensor | None=None, **model_kwargs: dict[str, Any]` → 0.30 `self, num_tokens_padded: int, input_ids: torch.Tensor | None=None, positions: torch.Tensor | None=None, intermediate_tensors: IntermediateTensors | None=None, inputs_embeds: torch.Tensor | None=None, **model_kwargs: dict[str, Any]`。
  新增调用：executor.release, getattr, hasattr, model_inputs.update, model_kwargs.get, prepare_engram, self._get_engram_device_inputs, self.model.prepare_engram_graph_inputs, self.model.set_attn_backend, torch.npu.is_current_stream_capturing；移除调用：isinstance, self._all_gather_hidden_states_and_aux。

## sampler.actual_binding

- `Sampler.forward`：MATCH；0.26 `self, logits: torch.Tensor, sampling_metadata: SamplingMetadata, predict_bonus_token: bool=False, logprobs_mode_override: LogprobsMode | None=None` → 0.30 `self, logits: torch.Tensor, sampling_metadata: SamplingMetadata, predict_bonus_token: bool=False, logprobs_mode_override: LogprobsMode | None=None`。
- `Sampler.sample`：MATCH；0.26 `self, logits: torch.Tensor, sampling_metadata: SamplingMetadata, logprobs_mode_override: LogprobsMode | None=None` → 0.30 `self, logits: torch.Tensor, sampling_metadata: SamplingMetadata, logprobs_mode_override: LogprobsMode | None=None`。

## gdn.actual_binding

- `AscendGatedDeltaNetAttention.forward`：MATCH；0.26 `self, hidden_states: torch.Tensor, output: torch.Tensor=None` → 0.30 `self, hidden_states: torch.Tensor, output: torch.Tensor=None`。

## 行为审查结论

- runner的三个签名相同，执行体变化：增加device metadata准备/释放、KV pool前后处理、Mamba复制与Engram输入；不能仅换SHA后声称第38行已兼容。T3的旧拒绝为正确的未审查源码拒绝。
- attention的forward增加PCP cache路径，forward_impl改用attention_transfer_window上下文。KV读写、页释放、同步和PCP分支须按实际路径回归。
- RoPE父入口增加一维positions扩展与多模态判断；split_qkv_rmsnorm_mrope kernel逐字节不变。保留真实父调用位置，不能只核kernel。
- Dynamic W8A8迁至methods/w8a8/w8a8_dynamic.py；apply接受Tensor或PreparedLinearInput，后者直接使用已有quantized/scale，可能绕过npu_dynamic_quant。旧切块权重分支不再在该方法内；每类配方分别证明真实DynamicQuant/QMM消费。
- AscendGemmaRMSNorm.forward_oot仍使用1+weight，仍返回归一化值或(值,residual)，但移除了maybe_chunk_residual；普通AscendRMSNorm的融合残差路径也有变化。第18/30行必须核对实际forward_oot对象、返回值槽位和消费者，不能把所有norm都按一种算子入口处理。
- Ascend random_sample函数、upstream Sampler.forward/sample AST不变，文件有其他改动；需保留实际绑定与概率/噪声消费者检查。
- GDN的DeviceOperator是get_device_adaptor()返回的类别名。0.30 STANDARD候选BaseDeviceAdaptor.fused_gdn_gating与旧函数AST相同，FP8_OPTIMIZED有独立方法；kernel字节不变。现场必须核实际adaptor、staticmethod签名与函数对象，不能把别名无class语法误写成符号缺失。
- GroupCoordinator.all_reduce/get_tp_group及DeviceCommunicatorBase.all_reduce AST相同，所属文件漂移；TP2结果不外推TP4/EP。

## Qwen量化差异的判断边界

T2确认in_proj_ba、linear_attn.out_proj、conv1d实际为AscendUnquantizedLinearMethod，B.3必须排除这些对象的W8A8配方。0.30 modelslim_config.py:get_quant_type_for_layer根据量化描述、packed映射和prefix mapper决定类型；FLOAT/非packed缺键返回None，get_quant_method选不量化实现。method_adapters.py:AscendLinearMethod.quant_method确为内层scheme。未发现能据此断言“所有Qwen这些层在0.30必定不量化”的依据。

目前不能在“制品不同”和“解析变化”之间定性。T9到达后，先对config/量化描述/权重索引SHA与蓝区比对，再对相同描述逐键回放两版prefix/packed映射；对照实际内层scheme。档案记录outer+inner+apply绑定，不用模型名或INT8 dtype代替方案身份。

来源：[vLLM固定提交](https://github.com/vllm-project/vllm/tree/ced6857afa0ea7b2e3f0846a62e1394e90f15607)、[vllm-ascend固定提交](https://github.com/vllm-project/vllm-ascend/tree/c09d3e20b9c45c80b34ae3781440d90904a44023)。逐文件/逐函数机器记录见public-stack-review.json；47个现场重点SHA全部一致，但总目录差异仍等待T8。
