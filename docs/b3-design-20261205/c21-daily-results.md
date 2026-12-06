# c21 55项日常入口结果

55/55通过，服务器队列实耗1030.9秒。开始2026-12-06T03:18:07.472237+00:00，结束2026-12-06T03:35:18.383720+00:00（UTC）。

使用固定c21源码清单 `14ac3379f74ec1cc617a55a3171d456abd396107cecc2794f1fa95ce8e7d5d4d`，经dcat/CFE新名入口；完整logits采集关闭。每项使用一条已记录触发题，按4→8 token顺序执行基线、基线重复、故障和恢复四轮。历史原件只用于选择题目，本表全部为c21新实测。

所有项：基线重复一致；出现回答变化或可归因非有限值；各rank真实消费计数通过；clean后回答恢复，资源审计归零。本表不替代完整logits恢复或资格登记。

inject墙钟：0.298–2.006 秒，中位数 0.323 秒；clean墙钟：0.296–0.980 秒，中位数 0.335 秒。

| 新名 | 回答变化/2 | 非有限/2 | inject秒 | clean秒 | 故障token/s |
|---|---:|---:|---:|---:|---:|
| activation.bitflip_exponent | 0 | 2 | 0.321 | 0.350 | 非有限响应无token计数 |
| activation.bitflip_sign | 1 | 0 | 0.323 | 0.335 | 1.630 |
| activation.inf | 0 | 2 | 0.322 | 0.334 | 非有限响应无token计数 |
| activation.nan | 0 | 2 | 0.321 | 0.329 | 非有限响应无token计数 |
| activation.precision | 2 | 0 | 0.331 | 0.331 | 1.528 |
| activation.random | 2 | 0 | 0.322 | 0.332 | 1.558 |
| activation.swiglu_precision | 1 | 0 | 0.308 | 0.309 | 2.017 |
| activation.zero | 2 | 0 | 0.323 | 0.338 | 1.787 |
| attention.alias_write_loss | 2 | 0 | 0.300 | 0.298 | 2.141 |
| attention.denominator_proxy | 2 | 0 | 0.301 | 0.303 | 2.120 |
| kv.bitflip_exponent | 0 | 2 | 0.648 | 0.712 | 非有限响应无token计数 |
| kv.bitflip_sign | 2 | 0 | 0.638 | 0.713 | 1.899 |
| kv.key_quant.fp8_coarse.head_post | 1 | 0 | 0.637 | 0.696 | 1.972 |
| kv.key_quant.fp8_coarse.head_pre | 1 | 0 | 0.646 | 0.695 | 1.917 |
| kv.key_quant.fp8_coarse.token_post | 1 | 0 | 0.637 | 0.690 | 1.949 |
| kv.key_quant.fp8_coarse.token_pre | 1 | 0 | 0.640 | 0.699 | 1.930 |
| kv.key_quant.int4.head_post | 1 | 0 | 0.638 | 0.704 | 2.007 |
| kv.key_quant.int4.head_pre | 1 | 0 | 0.636 | 0.693 | 1.954 |
| kv.key_quant.int4.token_post | 1 | 0 | 0.639 | 0.690 | 1.985 |
| kv.key_quant.int4.token_pre | 1 | 0 | 0.636 | 0.692 | 1.938 |
| kv.misdirect.cross_block | 0 | 2 | 0.636 | 0.720 | 非有限响应无token计数 |
| kv.misdirect.in_block | 0 | 2 | 0.649 | 0.724 | 非有限响应无token计数 |
| kv.nan | 0 | 2 | 0.643 | 0.714 | 非有限响应无token计数 |
| kv.precision | 2 | 0 | 0.647 | 0.711 | 1.903 |
| kv.random | 2 | 0 | 0.639 | 0.714 | 1.941 |
| kv.tail_corruption | 2 | 0 | 0.306 | 0.298 | 2.029 |
| kv.zero | 1 | 0 | 0.644 | 0.721 | 1.966 |
| lm_head.accumulation_precision | 2 | 0 | 0.298 | 0.301 | 1.941 |
| lm_head.vocabulary_collapse | 2 | 0 | 0.636 | 0.653 | 1.935 |
| logits.inf | 0 | 2 | 0.309 | 0.302 | 非有限响应无token计数 |
| logits.nan | 0 | 2 | 0.304 | 0.296 | 非有限响应无token计数 |
| logits.random | 2 | 0 | 0.299 | 0.298 | 2.173 |
| matmul.accumulation_range | 2 | 0 | 0.331 | 0.320 | 1.573 |
| mlp.contribution_loss | 2 | 0 | 0.304 | 0.307 | 2.133 |
| norm.output_gain | 2 | 0 | 0.312 | 0.324 | 2.053 |
| norm.variance_over | 2 | 0 | 0.321 | 0.315 | 2.055 |
| norm.variance_under | 2 | 0 | 0.311 | 0.318 | 1.995 |
| projection.input_attenuation | 2 | 0 | 0.314 | 0.336 | 1.937 |
| projection.input_buffer_swap | 2 | 0 | 0.325 | 0.327 | 1.062 |
| projection.nonfinite | 0 | 2 | 0.298 | 0.299 | 非有限响应无token计数 |
| quant.activation_requant | 2 | 0 | 0.315 | 0.324 | 1.701 |
| quant.requant_path | 2 | 0 | 0.315 | 0.330 | 1.700 |
| quant.rounding_bias | 2 | 0 | 0.315 | 0.327 | 1.703 |
| quant.saturation | 2 | 0 | 0.316 | 0.328 | 1.662 |
| quant.scale_overestimate | 2 | 0 | 0.316 | 0.327 | 1.851 |
| quant.scale_transfer_corruption | 2 | 0 | 0.319 | 0.325 | 1.844 |
| rope.position_row_swap | 2 | 0 | 0.301 | 0.302 | 2.091 |
| sampling.noise_bias | 2 | 0 | 0.302 | 0.301 | 2.122 |
| weight.bitflip_sign | 1 | 0 | 1.307 | 0.976 | 2.176 |
| weight.precision | 1 | 0 | 1.414 | 0.980 | 2.197 |
| weight.random | 2 | 0 | 1.521 | 0.976 | 2.183 |
| weight.requant_bias | 2 | 0 | 2.006 | 0.975 | 2.203 |
| weight.scale_corruption | 2 | 0 | 0.656 | 0.667 | 2.174 |
| weight.sign_corruption | 2 | 0 | 1.461 | 0.974 | 2.184 |
| weight.zero | 2 | 0 | 1.108 | 0.971 | 2.192 |

逐项原件路径和SHA见a2-w20-daily-progress.json，关闭后归档见w20-closed-archive.json。第26行及c22补跑结果单独审查。
