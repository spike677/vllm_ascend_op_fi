# 67 项公开名称确认稿

状态：待负责人确认；尚未修改产品注册、CFE 或显示。47 个配方＋20 项通用能力，一对一、无重名。

规则：版本、库行和 B.2 旧名移到 show 元数据；公开名统一为对象.机制[.变体]。运行时内部身份及配方 SHA 保留，以显式注册表翻译公开名；不做前缀猜测。list 拟支持 `dcat "list fault(class) values (row14)"`（复用现有前端 class 语法；registry 将 row14 显式解释为库行筛选）；具名操作格式不变。

两处按真实代码定名：第14行整数档实际为[-7,7]，所以用 int4，不能照例子写成 int8；浮点档含额外尾数粗化，用 fp8_coarse。第16/32行与第20行cast目前执行相同变换，名称保留来源区分，详情如实说明。

| 编号 | 库行/类别 | 当前名 | 建议公开名 | 说明 |
|---|---|---|---|---|
| F01 | 2 | `b3.row2.weight_requant` | `weight.requant_bias` |  |
| F02 | 2 | `b3.row2.weight_bit_corruption` | `weight.sign_corruption` | 整矩阵符号改写；与通用少量选点weight.bitflip_sign区分 |
| F03 | 3 | `b3.row3.activation_precision` | `activation.swiglu_precision` |  |
| F04 | 6 | `b3.row6.position_clip` | `rope.position_clip` |  |
| F05 | 7 | `b3.row7.projection_input_loss` | `projection.input_attenuation` |  |
| F06 | 7 | `b3.row7.mlp_contribution_loss` | `mlp.contribution_loss` |  |
| F07 | 9 | `b3.row9.quant_saturation` | `quant.saturation` |  |
| F08 | 10 | `b3.row10.batch_scale_crowding` | `quant.batch_scale_crowding` |  |
| F09 | 10 | `b3.row10.scale_overestimate` | `quant.scale_overestimate` |  |
| F10 | 11 | `b3.row11.activation_requant` | `quant.activation_requant` |  |
| F11 | 12 | `b3.row12.vocabulary_collapse` | `lm_head.vocabulary_collapse` |  |
| F12 | 14 | `b3.row14.key_integer_quant.token_post` | `kv.key_quant.int4.token_post` | 当前整数范围[-7,7]；不是INT8 |
| F13 | 14 | `b3.row14.key_integer_quant.head_post` | `kv.key_quant.int4.head_post` | 当前整数范围[-7,7]；不是INT8 |
| F14 | 14 | `b3.row14.key_floating_quant.token_post` | `kv.key_quant.fp8_coarse.token_post` | E4M3有限格点再截尾数，保持当前粗化实现 |
| F15 | 14 | `b3.row14.key_floating_quant.head_post` | `kv.key_quant.fp8_coarse.head_post` | E4M3有限格点再截尾数，保持当前粗化实现 |
| F16 | 14 | `b3.row14.key_integer_quant.token_pre` | `kv.key_quant.int4.token_pre` | 当前整数范围[-7,7]；不是INT8 |
| F17 | 14 | `b3.row14.key_integer_quant.head_pre` | `kv.key_quant.int4.head_pre` | 当前整数范围[-7,7]；不是INT8 |
| F18 | 14 | `b3.row14.key_floating_quant.token_pre` | `kv.key_quant.fp8_coarse.token_pre` | E4M3有限格点再截尾数，保持当前粗化实现 |
| F19 | 14 | `b3.row14.key_floating_quant.head_pre` | `kv.key_quant.fp8_coarse.head_pre` | E4M3有限格点再截尾数，保持当前粗化实现 |
| F20 | 15 | `b3.row15.alias_write_loss` | `attention.alias_write_loss` |  |
| F21 | 16 | `b3.row16.visual_compute_precision` | `vision.compute_precision` | 三条沿用当前相同FP16＋0位尾数变换；区分来源，不声称新增算法 |
| F22 | 17 | `b3.row17.spatial_padding` | `vision.spatial_padding` |  |
| F23 | 17 | `b3.row17.visual_output_gain` | `vision.output_gain` |  |
| F24 | 18 | `b3.row18.norm_output` | `norm.output_gain` |  |
| F25 | 19 | `b3.row19.accumulation_precision` | `lm_head.accumulation_precision` |  |
| F26 | 20 | `b3.row20.input_buffer_swap` | `projection.input_buffer_swap` |  |
| F27 | 20 | `b3.row20.visual_operand_quant` | `vision.operand_quant` |  |
| F28 | 21 | `b3.row21.weight_scale_corruption` | `weight.scale_corruption` |  |
| F29 | 22 | `b3.row22.position_row_swap` | `rope.position_row_swap` |  |
| F30 | 23 | `b3.row23.nonfinite_projection` | `projection.nonfinite` |  |
| F31 | 24 | `b3.row24.sampling_noise_bias` | `sampling.noise_bias` |  |
| F32 | 26 | `b3.row26.attention_destination` | `attention.destination_misdirect` | 不纳入rc1可截图项；后续完成已批准最大合法子区 |
| F33 | 28 | `b3.row28.attention_denominator_proxy` | `attention.denominator_proxy` | 保留效果代理标识，未实现denominator replay |
| F34 | 30 | `b3.row30.norm_variance_over` | `norm.variance_over` |  |
| F35 | 30 | `b3.row30.norm_variance_under` | `norm.variance_under` |  |
| F36 | 31 | `b3.row31.scale_transfer_corruption` | `quant.scale_transfer_corruption` |  |
| F37 | 31 | `b3.row31.requant_path` | `quant.requant_path` |  |
| F38 | 32 | `b3.row32.visual_input_quant` | `vision.input_quant` |  |
| F39 | 32 | `b3.row32.visual_compute_precision` | `vision.compute_precision.format_proxy` | 三条沿用当前相同FP16＋0位尾数变换；区分来源，不声称新增算法 |
| F40 | 37 | `b3.row37.rounding_bias` | `quant.rounding_bias` |  |
| F41 | 38 | `b3.row38.communication_quant.entry` | `comm.allreduce_quant.entry` |  |
| F42 | 38 | `b3.row38.communication_quant.native` | `comm.allreduce_quant.native` |  |
| F43 | 39 | `b3.row39.accumulation_range` | `matmul.accumulation_range` |  |
| F44 | 40 | `b3.row40.kv_misdirect.in_block` | `kv.misdirect.in_block` |  |
| F45 | 40 | `b3.row40.kv_misdirect.cross_block` | `kv.misdirect.cross_block` |  |
| F46 | 41 | `b3.row41.kv_tail_corruption` | `kv.tail_corruption` |  |
| F47 | 20 | `b3.row20.visual_operand_cast` | `vision.operand_cast` | 三条沿用当前相同FP16＋0位尾数变换；区分来源，不声称新增算法 |
| F48 | 通用 | `generic.weight.bitflip_sign` | `weight.bitflip_sign` |  |
| F49 | 通用 | `generic.weight.zero` | `weight.zero` |  |
| F50 | 通用 | `generic.weight.random` | `weight.random` |  |
| F51 | 通用 | `generic.weight.precision` | `weight.precision` |  |
| F52 | 通用 | `generic.activation.bitflip_sign` | `activation.bitflip_sign` |  |
| F53 | 通用 | `generic.activation.bitflip_exponent` | `activation.bitflip_exponent` |  |
| F54 | 通用 | `generic.activation.zero` | `activation.zero` |  |
| F55 | 通用 | `generic.activation.nan` | `activation.nan` |  |
| F56 | 通用 | `generic.activation.inf` | `activation.inf` |  |
| F57 | 通用 | `generic.activation.random` | `activation.random` |  |
| F58 | 通用 | `generic.activation.precision` | `activation.precision` |  |
| F59 | 通用 | `generic.kv.bitflip_sign` | `kv.bitflip_sign` |  |
| F60 | 通用 | `generic.kv.bitflip_exponent` | `kv.bitflip_exponent` |  |
| F61 | 通用 | `generic.kv.zero` | `kv.zero` |  |
| F62 | 通用 | `generic.kv.nan` | `kv.nan` |  |
| F63 | 通用 | `generic.kv.random` | `kv.random` |  |
| F64 | 通用 | `generic.kv.precision` | `kv.precision` |  |
| F65 | 通用 | `generic.logits.nan` | `logits.nan` |  |
| F66 | 通用 | `generic.logits.inf` | `logits.inf` |  |
| F67 | 通用 | `generic.logits.random` | `logits.random` |  |

B.2 旧名的完整关联同时收录在 public-name-proposal-67.json。名称确认不等于能力验收；各项测试状态继续看 b3-tasks.md。

候选编号：c20 已保留给 aten::to 消费关联修复（151项CPU通过，A2待验证）；改名候选使用后续编号。必须分别给出 c19→修复候选、修复候选→改名候选的字节对比；不能把修复声称为只改名，也不能沿用 c19 未通过的 logits 结论。
