# B.3 逐项任务表

更新：2026-12-06T01:30:34+08:00。窗口：`/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/windows/w12`；状态：VLLM_STARTING。
下一步：w12 真实 Worker 导入和模型加载通过后，从第26行接续；每项完成更新任务表。

47项库配方、20项通用能力、9项框架任务。状态直接来自 pilot-state.json；开发试点通过不等于最终身份登记。
今晚不自动冻结、不打标签、不切LATEST。截图需要正式入口和演示资料就绪；当前 screenshot_ready 逐项记录。

| 编号 | 新名 / B.2旧名 | 组 | 截图需要 | 状态 / 实现范围 | 实测结果 | 阻塞原因 | 证据 |
|---|---|---|---|---|---|---|---|
| F01 | b3.row2.weight_requant<br>external.row2_faulty_requant | 文本 | 是 | 代表项实测通过；试点开发身份，非正式产品/登记 | 短回答异常；八请求恢复逐位一致；审计零；inject=1.860；clean=0.738；故障token/s=2.264 | — | [first-window-review.json](first-window-review.json)<br>[range-comparison.json](range-comparison.json)<br>[pilot-originals.json](pilot-originals.json)<br>[pilot-nll-review.json](pilot-nll-review.json)<br>[windows-w05-w09-originals.json](windows-w05-w09-originals.json) |
| F02 | b3.row2.weight_bit_corruption<br>external.row2_param_perturb | 文本 | 是 | 已实现；INT8整矩阵符号位原语与快照接线；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F03 | b3.row3.activation_precision<br>3.act_fn_output_mantissa3_round | 文本 | 是 | 代表项实测通过；c01 完整候选日常模式，经 dcat-b3 候选 CLI；尚未验证 CFE 前端链，未取得验收资格 | 短回答变化或非有限值；全请求完整logits精确恢复；两rank消费通过、审计零；inject=0.226；clean=0.229；基线token/s=3.596；故障token/s=2.066 | — | [second-window-review.json](second-window-review.json)<br>[short-answer-search-review.json](short-answer-search-review.json)<br>[pilot-nll-review.json](pilot-nll-review.json)<br>[windows-w05-w09-originals.json](windows-w05-w09-originals.json)<br>[a2-w11-progress.json](a2-w11-progress.json) |
| F04 | b3.row6.position_clip<br>external.row6_rope_clip4096 | 8K | 是 | 已实现；真实fused输入私有替换；4096阈值CPU；8K实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F05 | b3.row7.projection_input_loss<br>external.module_input_gain | 文本 | 是 | 已实现；量化scheme输入/256；CPU消费路径；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F06 | b3.row7.mlp_contribution_loss<br>external.mlp_output_rows | 文本 | 是 | 已实现；全部MLP输出私有置零；已接线；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F07 | b3.row9.quant_saturation<br>external.quant_result_saturation | 文本 | 是 | 代表项实测通过；c01 完整候选日常模式，经 dcat-b3 候选 CLI；尚未验证 CFE 前端链，未取得验收资格 | 短回答变化或非有限值；全请求完整logits精确恢复；两rank消费通过、审计零；inject=0.235；clean=0.250；基线token/s=3.581；故障token/s=1.686 | — | [full-cpu-progress.json](full-cpu-progress.json)<br>[a2-w11-progress.json](a2-w11-progress.json) |
| F08 | b3.row10.batch_scale_crowding<br>quant.batch_shared_scale | B8 | 是 | 已实现；真实量化pair共享scale；B1跳过CPU；B8实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F09 | b3.row10.scale_overestimate<br>10.qmm_pertoken_scale_gain | 文本 | 是 | 已实现；实际QMM pertoken_scale×64；CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F10 | b3.row11.activation_requant<br>11.faulty_requant_half | 文本 | 是 | 已实现；真实动态量化输入×256；CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F11 | b3.row12.vocabulary_collapse<br>external.row12_lm_head_weight | 文本 | 是 | 已实现；10/11/12所属词表行置零、异rank零写入、双owner恢复CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F12 | b3.row14.key_integer_quant.token_post<br>external.row14_int8_token_post | 文本 | 是 | 代表项实测通过；c01 完整候选日常模式，经 dcat-b3 候选 CLI；尚未验证 CFE 前端链，未取得验收资格 | 短回答变化或非有限值；全请求完整logits精确恢复；两rank消费通过、审计零；inject=0.613；clean=0.940；基线token/s=3.578；故障token/s=1.927 | — | [second-window-review.json](second-window-review.json)<br>[short-answer-search-review.json](short-answer-search-review.json)<br>[pilot-nll-review.json](pilot-nll-review.json)<br>[windows-w05-w09-originals.json](windows-w05-w09-originals.json)<br>[a2-w11-progress.json](a2-w11-progress.json) |
| F13 | b3.row14.key_integer_quant.head_post<br>external.row14_int8_head_post | 文本 | 是 | 已实现；token/head与INT4/FP8设备数学CPU；pre档私有恒等旋转参考CPU；完整A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F14 | b3.row14.key_floating_quant.token_post<br>external.row14_fp8_token_post | 文本 | 是 | 已实现；token/head与INT4/FP8设备数学CPU；pre档私有恒等旋转参考CPU；完整A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F15 | b3.row14.key_floating_quant.head_post<br>external.row14_fp8_head_post | 文本 | 是 | 已实现；token/head与INT4/FP8设备数学CPU；pre档私有恒等旋转参考CPU；完整A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F16 | b3.row14.key_integer_quant.token_pre<br>external.row14_int8_token_pre_saturating | 文本 | 是 | 已实现；token/head与INT4/FP8设备数学CPU；pre档私有恒等旋转参考CPU；完整A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F17 | b3.row14.key_integer_quant.head_pre<br>external.row14_int8_head_pre_saturating | 文本 | 是 | 已实现；token/head与INT4/FP8设备数学CPU；pre档私有恒等旋转参考CPU；完整A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F18 | b3.row14.key_floating_quant.token_pre<br>external.row14_fp8_token_pre_saturating | 文本 | 是 | 已实现；token/head与INT4/FP8设备数学CPU；pre档私有恒等旋转参考CPU；完整A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F19 | b3.row14.key_floating_quant.head_pre<br>external.row14_fp8_head_pre_saturating | 文本 | 是 | 已实现；token/head与INT4/FP8设备数学CPU；pre档私有恒等旋转参考CPU；完整A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F20 | b3.row15.alias_write_loss<br>15.alias_detach | 文本 | 是 | 已实现；真实base/view/writer链私有detach、原base未写入、OFF恢复CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F21 | b3.row16.visual_compute_precision<br>external.conv3d_compute_downcast | 视觉 | 是 | 已实现；真实Conv3d私有操作数/输出接线，几何及参数字节CPU；A2视觉实例待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F22 | b3.row17.spatial_padding<br>17.spatial_padding | 视觉 | 是 | 阻塞；真实Conv3d CPU确认参数/网格冲突；configure写前拒绝 | 未取得 | padding15导致2×2，批准范围要求1×1；待负责人决定，不自行裁剪或改参数 | [full-cpu-progress.json](full-cpu-progress.json)<br>[test_vision.py](../../experiments/b3_full_20261205/test_vision.py) |
| F23 | b3.row17.visual_output_gain<br>external.conv3d_output_gain | 视觉 | 是 | 已实现；真实Conv3d私有操作数/输出接线，几何及参数字节CPU；A2视觉实例待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F24 | b3.row18.norm_output<br>18.api_half | 文本 | 是 | 代表项实测通过；试点开发身份，非正式产品/登记 | 短回答异常；八请求恢复逐位一致；审计零；inject=0.063；clean=0.058；故障token/s=2.090 | — | [first-window-review.json](first-window-review.json)<br>[range-comparison.json](range-comparison.json)<br>[pilot-originals.json](pilot-originals.json)<br>[pilot-nll-review.json](pilot-nll-review.json)<br>[windows-w05-w09-originals.json](windows-w05-w09-originals.json) |
| F25 | b3.row19.accumulation_precision<br>external.row19_bf16_reverse_splitk | 文本 | 是 | 已实现；32段逆序、0尾数、末token全本地词表列、bias一次CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F26 | b3.row20.input_buffer_swap<br>20.buffer_substitute | 文本 | 是 | 已实现；现有Native ABI整区域copy与真实DynamicQuant→QMM协议CPU；合法全形状映射待A2核对 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F27 | b3.row20.visual_operand_quant<br>20.operator_input_precision_transform<br>20.operator_input_precision_transform.bits4<br>20.operator_input_precision_transform.bits2 | 视觉 | 是 | 已实现；真实Conv3d私有操作数/输出接线，几何及参数字节CPU；A2视觉实例待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F28 | b3.row21.weight_scale_corruption<br>external.row21_param_perturb | 文本 | 是 | 已实现；全部o_proj启动absmax×64、主/派生scale恢复CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F29 | b3.row22.position_row_swap<br>22.wrong_row | 文本 | 是 | 代表项实测通过；c01 完整候选日常模式，经 dcat-b3 候选 CLI；尚未验证 CFE 前端链，未取得验收资格 | 短回答变化或非有限值；全请求完整logits精确恢复；两rank消费通过、审计零；inject=0.222；clean=0.221；基线token/s=3.595；故障token/s=2.157 | — | [full-cpu-progress.json](full-cpu-progress.json)<br>[a2-w11-progress.json](a2-w11-progress.json) |
| F30 | b3.row23.nonfinite_projection<br>39.output_proxy | 文本 | 是 | 代表项实测通过；c01 完整候选日常模式，经 dcat-b3 候选 CLI；尚未验证 CFE 前端链，未取得验收资格 | 短回答变化或非有限值；全请求完整logits精确恢复；两rank消费通过、审计零；inject=0.220；clean=0.218；基线token/s=3.333 | — | [second-window-review.json](second-window-review.json)<br>[short-answer-search-review.json](short-answer-search-review.json)<br>[pilot-nll-review.json](pilot-nll-review.json)<br>[windows-w05-w09-originals.json](windows-w05-w09-originals.json)<br>[a2-w11-progress.json](a2-w11-progress.json) |
| F31 | b3.row24.sampling_noise_bias<br>external.row24_exponential_noise | 文本 | 是 | 已实现；真实probs.div_(q)私有奇数列q×65536；不改采样RNG，CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F32 | b3.row26.attention_destination<br>26.fia_destination | 文本 | 是 | 已实现；现有Native ABI、FIA→末行residual真消费者协议CPU；整行形状待A2核对 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F33 | b3.row28.attention_denominator_proxy<br>28.fia.query_partition_proxy | 文本 | 是 | 已实现；真实FIA末prefill行/64效果代理、copy到消费者CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F34 | b3.row30.norm_variance_over<br>18.variance_over4 | 文本 | 是 | 已实现；预装Norm输出×1/8接线；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F35 | b3.row30.norm_variance_under<br>18.variance_under4 | 文本 | 是 | 已实现；预装Norm输出×8接线；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F36 | b3.row31.scale_transfer_corruption<br>31.scale_transfer_break | 文本 | 是 | 已实现；实际QMM pertoken_scale/256；CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F37 | b3.row31.requant_path<br>31.dequant_requant_path | 文本 | 是 | 已实现；实际QMM输出以真实scale/256重量化；CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F38 | b3.row32.visual_input_quant<br>32.conv3d_input_e4m3range_fakequant | 视觉 | 是 | 已实现；真实Conv3d私有操作数/输出接线，几何及参数字节CPU；A2视觉实例待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F39 | b3.row32.visual_compute_precision<br>external.conv3d_internal_recompute | 视觉 | 是 | 已实现；真实Conv3d私有操作数/输出接线，几何及参数字节CPU；A2视觉实例待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F40 | b3.row37.rounding_bias<br>external.row37_rounding_trunc | 文本 | 是 | 已实现；真实scale×64、floor量化；CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F41 | b3.row38.communication_quant.entry<br>external.row38_entry_int8 | 通信 | 是 | 已实现；真实TP组入口私有INT2、缺rank写前拒绝CPU；A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F42 | b3.row38.communication_quant.native<br>external.row38_hccl_int8 | 通信 | 是 | 已实现；独立B3 HCCL C++ INT2源码与路由；未编译/未实机 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F43 | b3.row39.accumulation_range<br>39.matmul_range | 文本 | 是 | 已实现；仅已审本地列分片QMM，末行全部列、K/64、整数参考CPU；实机待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F44 | b3.row40.kv_misdirect.in_block<br>external.row40_in_block | 文本 | 是 | 已实现；源旧字节/目的新K/V、真实writer后快照、后续合法写入优先CPU；A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F45 | b3.row40.kv_misdirect.cross_block<br>external.row40_cross_block | 文本 | 是 | 已实现；自有双页错写、source/destination恢复与范围负例CPU；A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F46 | b3.row41.kv_tail_corruption<br>41.tail_column | 文本 | 是 | 已实现；现有Native opcode5、每head尾32列真实paged消费者与恢复协议CPU；A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F47 | b3.row20.visual_operand_cast<br>20.operator_input_precision_transform.to_fp16 | 视觉 | 是 | 已实现；真实Conv3d私有操作数/输出接线，几何及参数字节CPU；A2视觉实例待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F48 | generic.weight.bitflip_sign<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F49 | generic.weight.zero<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F50 | generic.weight.random<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F51 | generic.weight.precision<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F52 | generic.activation.bitflip_sign<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F53 | generic.activation.bitflip_exponent<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F54 | generic.activation.zero<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F55 | generic.activation.nan<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F56 | generic.activation.inf<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F57 | generic.activation.random<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F58 | generic.activation.precision<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F59 | generic.kv.bitflip_sign<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F60 | generic.kv.bitflip_exponent<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F61 | generic.kv.zero<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F62 | generic.kv.nan<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F63 | generic.kv.random<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F64 | generic.kv.precision<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F65 | generic.logits.nan<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F66 | generic.logits.inf<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| F67 | generic.logits.random<br>— | 文本 | 未指定 | CPU 通过；20项数学原语CPU；activation/KV/logits有代表路由CPU，完整正式入口与20项A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| P01 | 位置表<br>— | 框架 | 否 | CPU 通过；五项试点一次语义扫描；67项完整角色表待补 | 未取得 | — | [b3-plan.md](b3-plan.md) |
| P02 | 分发点<br>— | 框架 | 否 | CPU 通过；试点预装193个瞬态、48个KV分发点；全量待补 | 未取得 | — | [b3-plan.md](b3-plan.md) |
| P03 | 批量配置<br>— | 框架 | 否 | 代表项实测通过；单RPC配置6个试点配方；67项未测 | 未取得 | — | [b3-plan.md](b3-plan.md) |
| P04 | 能力缓存<br>— | 框架 | 否 | CPU 通过；完整候选控制入口：单次缓存、启动模式、并发入口/取消排空、部分rank拒绝与暂停归属CPU；A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| P05 | 两种模式<br>— | 框架 | 否 | CPU 通过；完整候选控制入口：单次缓存、启动模式、并发入口/取消排空、部分rank拒绝与暂停归属CPU；A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| P06 | 非有限值结构化返回<br>— | 框架 | 否 | 代表项实测通过；23试点全部8请求结构化非有限返回、服务存活、恢复精确；完整候选待测 | 未取得 | — | [second-window-review.json](second-window-review.json)<br>[pilot-nll-review.json](pilot-nll-review.json) |
| P07 | TP通用<br>— | 框架 | 否 | CPU 通过；实际成员集合、非连续rank、4rank模拟、缺rank拒绝；TP2新候选待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| P08 | 并发<br>— | 框架 | 否 | CPU 通过；完整候选控制入口：单次缓存、启动模式、并发入口/取消排空、部分rank拒绝与暂停归属CPU；A2待测 | 未取得 | — | [full-cpu-progress.json](full-cpu-progress.json) |
| P09 | 卡死处理<br>— | 框架 | 否 | 已实现；服务器断点执行；诊断/暂停策略CPU通过，完整监控执行器待接入 | 未取得 | — | [b3-plan.md](b3-plan.md) |

晨报按 screenshot_ready、实测状态及 blocked_reason 汇总“可以截图 / 还不能截 / 阻塞”，不从计划倒推已完成。
