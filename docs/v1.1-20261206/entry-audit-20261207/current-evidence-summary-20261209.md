# 当前证据对账（自动生成）

## 当前只读窗口

Qwen4 三通道：STARTING；开始于 2026-12-10T05:37:27.839524+00:00。
不安装注入产品，不计入可开启项；独立复核和真实缺口表在归档后生成。

## 当前 P1–P4

P1：DEVICE_WINDOW_CLOSED；固定候选 p3-components-r3-20261210。
CPU：812 项，失败 0，错误 0，跳过 4（服务依赖需镜像内补验）。
P2：REVIEW_WINDOW；P3 核心已接入独立开发候选并通过 CPU/双镜像无设备检查，NPU 待验证。
下一步：Monitor P2 and review originals; continue the authorized sequence

下文 V3/V0 数字保留为历史计划和原件记录，当前执行已由 P1–P4 替代。

生成器：`tools/generate_current_evidence_state.py`。输入SHA见 `current-evidence-index.json`。

这是已归档证据的汇总，不替代原件复审；状态时点：2026-12-10T13:39:36.150148+08:00

| 口径 | 数量 | 判据 |
|---|---:|---|
| 历史功能 | 64/65 | c23-r2日常功能复核，统计时点 2026-12-07T00:58:34.351672+00:00 |
| 历史契约累计 | 61/65 | 各候选逐项独立复核 |
| ca63单包历史回归 | 61/61 | 同一包的完整循环及c22逐位对照 |
| 旧 V0/V3 计划 | 已由 P1–P4 替代 | 无定时任务，历史61项清单保留 |
| 当前部署可开启 | 0/65 | 最新窗口已关闭时为0；按上列时点 |

功能通过但契约累计未通过：attention.alias_write_loss, kv.misdirect.cross_block, kv.misdirect.in_block

历史功能依据为已存档复核汇总；其中引用的两个原始review文件本次尚未重新取得，不能宣称本次重新复核了原始数值。

## Qwen4公共组件（重叠集合，不相加）

### C36（58项）

`activation.bitflip_exponent`, `activation.bitflip_sign`, `activation.inf`, `activation.nan`, `activation.precision`, `activation.random`, `activation.swiglu_precision`, `activation.zero`, `attention.alias_write_loss`, `attention.denominator_proxy`, `comm.allreduce_quant.entry`, `comm.allreduce_quant.native`, `kv.bitflip_exponent`, `kv.bitflip_sign`, `kv.key_quant.fp8_coarse.head_post`, `kv.key_quant.fp8_coarse.head_pre`, `kv.key_quant.fp8_coarse.token_post`, `kv.key_quant.fp8_coarse.token_pre`, `kv.key_quant.int4.head_post`, `kv.key_quant.int4.head_pre`, `kv.key_quant.int4.token_post`, `kv.key_quant.int4.token_pre`, `kv.misdirect.cross_block`, `kv.misdirect.in_block`, `kv.nan`, `kv.precision`, `kv.random`, `kv.tail_corruption`, `kv.zero`, `lm_head.accumulation_precision`, `lm_head.vocabulary_collapse`, `logits.inf`, `logits.nan`, `logits.random`, `matmul.accumulation_range`, `mlp.contribution_loss`, `norm.output_gain`, `norm.variance_over`, `norm.variance_under`, `projection.input_attenuation`, `projection.input_buffer_swap`, `projection.nonfinite`, `quant.activation_requant`, `quant.requant_path`, `quant.rounding_bias`, `quant.saturation`, `quant.scale_overestimate`, `quant.scale_transfer_corruption`, `rope.position_clip`, `rope.position_row_swap`, `sampling.noise_bias`, `weight.bitflip_sign`, `weight.precision`, `weight.random`, `weight.requant_bias`, `weight.scale_corruption`, `weight.sign_corruption`, `weight.zero`

### C37（58项）

`activation.bitflip_exponent`, `activation.bitflip_sign`, `activation.inf`, `activation.nan`, `activation.precision`, `activation.random`, `activation.swiglu_precision`, `activation.zero`, `attention.alias_write_loss`, `attention.denominator_proxy`, `comm.allreduce_quant.entry`, `comm.allreduce_quant.native`, `kv.bitflip_exponent`, `kv.bitflip_sign`, `kv.key_quant.fp8_coarse.head_post`, `kv.key_quant.fp8_coarse.head_pre`, `kv.key_quant.fp8_coarse.token_post`, `kv.key_quant.fp8_coarse.token_pre`, `kv.key_quant.int4.head_post`, `kv.key_quant.int4.head_pre`, `kv.key_quant.int4.token_post`, `kv.key_quant.int4.token_pre`, `kv.misdirect.cross_block`, `kv.misdirect.in_block`, `kv.nan`, `kv.precision`, `kv.random`, `kv.tail_corruption`, `kv.zero`, `lm_head.accumulation_precision`, `lm_head.vocabulary_collapse`, `logits.inf`, `logits.nan`, `logits.random`, `matmul.accumulation_range`, `mlp.contribution_loss`, `norm.output_gain`, `norm.variance_over`, `norm.variance_under`, `projection.input_attenuation`, `projection.input_buffer_swap`, `projection.nonfinite`, `quant.activation_requant`, `quant.requant_path`, `quant.rounding_bias`, `quant.saturation`, `quant.scale_overestimate`, `quant.scale_transfer_corruption`, `rope.position_clip`, `rope.position_row_swap`, `sampling.noise_bias`, `weight.bitflip_sign`, `weight.precision`, `weight.random`, `weight.requant_bias`, `weight.scale_corruption`, `weight.sign_corruption`, `weight.zero`

### role_mapping（63项）

`activation.bitflip_exponent`, `activation.bitflip_sign`, `activation.inf`, `activation.nan`, `activation.precision`, `activation.random`, `activation.swiglu_precision`, `activation.zero`, `attention.alias_write_loss`, `attention.denominator_proxy`, `attention.destination_misdirect`, `kv.bitflip_exponent`, `kv.bitflip_sign`, `kv.key_quant.fp8_coarse.head_post`, `kv.key_quant.fp8_coarse.head_pre`, `kv.key_quant.fp8_coarse.token_post`, `kv.key_quant.fp8_coarse.token_pre`, `kv.key_quant.int4.head_post`, `kv.key_quant.int4.head_pre`, `kv.key_quant.int4.token_post`, `kv.key_quant.int4.token_pre`, `kv.misdirect.cross_block`, `kv.misdirect.in_block`, `kv.nan`, `kv.precision`, `kv.random`, `kv.tail_corruption`, `kv.zero`, `lm_head.accumulation_precision`, `lm_head.vocabulary_collapse`, `logits.inf`, `logits.nan`, `logits.random`, `matmul.accumulation_range`, `mlp.contribution_loss`, `norm.output_gain`, `norm.variance_over`, `norm.variance_under`, `projection.input_attenuation`, `projection.input_buffer_swap`, `projection.nonfinite`, `quant.activation_requant`, `quant.batch_scale_crowding`, `quant.requant_path`, `quant.rounding_bias`, `quant.saturation`, `quant.scale_overestimate`, `quant.scale_transfer_corruption`, `rope.position_clip`, `rope.position_row_swap`, `sampling.noise_bias`, `vision.compute_precision`, `vision.input_quant`, `vision.operand_quant`, `vision.output_gain`, `vision.spatial_padding`, `weight.bitflip_sign`, `weight.precision`, `weight.random`, `weight.requant_bias`, `weight.scale_corruption`, `weight.sign_corruption`, `weight.zero`

### new_mechanisms（27项）

`attention.alias_write_loss`, `attention.denominator_proxy`, `kv.bitflip_exponent`, `kv.bitflip_sign`, `kv.key_quant.fp8_coarse.head_post`, `kv.key_quant.fp8_coarse.head_pre`, `kv.key_quant.fp8_coarse.token_post`, `kv.key_quant.fp8_coarse.token_pre`, `kv.key_quant.int4.head_post`, `kv.key_quant.int4.head_pre`, `kv.key_quant.int4.token_post`, `kv.key_quant.int4.token_pre`, `kv.misdirect.cross_block`, `kv.misdirect.in_block`, `kv.nan`, `kv.precision`, `kv.random`, `kv.zero`, `rope.position_clip`, `rope.position_row_swap`, `weight.bitflip_sign`, `weight.precision`, `weight.random`, `weight.requant_bias`, `weight.scale_corruption`, `weight.sign_corruption`, `weight.zero`

### Native（4项）

`attention.destination_misdirect`, `comm.allreduce_quant.native`, `kv.tail_corruption`, `projection.input_buffer_swap`

### model_prerequisites（7项）

`attention.destination_misdirect`, `quant.batch_scale_crowding`, `vision.compute_precision`, `vision.input_quant`, `vision.operand_quant`, `vision.output_gain`, `vision.spatial_padding`

C36/C37是共同待证明项；C23/C38只拟复用，仍须现场验证。角色、新机制、Native是后续审查范围，不能解释为已经观察到额外拒绝。

## 逐项集合

| 名字 | 历史功能 | 契约累计 | ca63 |
|---|---|---|---|
| quant.batch_scale_crowding | 通过 | 通过 | 通过 |
| quant.scale_overestimate | 通过 | 通过 | 通过 |
| quant.activation_requant | 通过 | 通过 | 通过 |
| lm_head.vocabulary_collapse | 通过 | 通过 | 通过 |
| kv.key_quant.fp8_coarse.head_post | 通过 | 通过 | 通过 |
| kv.key_quant.fp8_coarse.head_pre | 通过 | 通过 | 通过 |
| kv.key_quant.fp8_coarse.token_post | 通过 | 通过 | 通过 |
| kv.key_quant.fp8_coarse.token_pre | 通过 | 通过 | 通过 |
| kv.key_quant.int4.head_post | 通过 | 通过 | 通过 |
| kv.key_quant.int4.head_pre | 通过 | 通过 | 通过 |
| kv.key_quant.int4.token_post | 通过 | 通过 | 通过 |
| kv.key_quant.int4.token_pre | 通过 | 通过 | 通过 |
| attention.alias_write_loss | 通过 | 未通过 | 不在61项通过集合 |
| vision.compute_precision | 通过 | 通过 | 通过 |
| vision.spatial_padding | 通过 | 通过 | 通过 |
| vision.output_gain | 通过 | 通过 | 通过 |
| norm.output_gain | 通过 | 通过 | 通过 |
| lm_head.accumulation_precision | 通过 | 通过 | 通过 |
| weight.sign_corruption | 通过 | 通过 | 通过 |
| weight.requant_bias | 通过 | 通过 | 通过 |
| projection.input_buffer_swap | 通过 | 通过 | 通过 |
| vision.operand_quant | 通过 | 通过 | 通过 |
| weight.scale_corruption | 通过 | 通过 | 通过 |
| rope.position_row_swap | 通过 | 通过 | 通过 |
| projection.nonfinite | 通过 | 通过 | 通过 |
| sampling.noise_bias | 通过 | 通过 | 通过 |
| attention.destination_misdirect | 通过 | 通过 | 通过 |
| attention.denominator_proxy | 通过 | 通过 | 通过 |
| activation.swiglu_precision | 通过 | 通过 | 通过 |
| norm.variance_over | 通过 | 通过 | 通过 |
| norm.variance_under | 通过 | 通过 | 通过 |
| quant.requant_path | 通过 | 通过 | 通过 |
| quant.scale_transfer_corruption | 通过 | 通过 | 通过 |
| vision.input_quant | 通过 | 通过 | 通过 |
| quant.rounding_bias | 通过 | 通过 | 通过 |
| comm.allreduce_quant.entry | 通过 | 通过 | 通过 |
| comm.allreduce_quant.native | 通过 | 通过 | 通过 |
| matmul.accumulation_range | 未通过 | 未通过 | 不在61项通过集合 |
| kv.misdirect.cross_block | 通过 | 未通过 | 不在61项通过集合 |
| kv.misdirect.in_block | 通过 | 未通过 | 不在61项通过集合 |
| kv.tail_corruption | 通过 | 通过 | 通过 |
| rope.position_clip | 通过 | 通过 | 通过 |
| mlp.contribution_loss | 通过 | 通过 | 通过 |
| projection.input_attenuation | 通过 | 通过 | 通过 |
| quant.saturation | 通过 | 通过 | 通过 |
| activation.bitflip_exponent | 通过 | 通过 | 通过 |
| activation.bitflip_sign | 通过 | 通过 | 通过 |
| activation.inf | 通过 | 通过 | 通过 |
| activation.nan | 通过 | 通过 | 通过 |
| activation.precision | 通过 | 通过 | 通过 |
| activation.random | 通过 | 通过 | 通过 |
| activation.zero | 通过 | 通过 | 通过 |
| kv.bitflip_exponent | 通过 | 通过 | 通过 |
| kv.bitflip_sign | 通过 | 通过 | 通过 |
| kv.nan | 通过 | 通过 | 通过 |
| kv.precision | 通过 | 通过 | 通过 |
| kv.random | 通过 | 通过 | 通过 |
| kv.zero | 通过 | 通过 | 通过 |
| logits.inf | 通过 | 通过 | 通过 |
| logits.nan | 通过 | 通过 | 通过 |
| logits.random | 通过 | 通过 | 通过 |
| weight.bitflip_sign | 通过 | 通过 | 通过 |
| weight.precision | 通过 | 通过 | 通过 |
| weight.random | 通过 | 通过 | 通过 |
| weight.zero | 通过 | 通过 | 通过 |
