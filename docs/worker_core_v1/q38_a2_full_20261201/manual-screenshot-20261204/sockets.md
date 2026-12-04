# 文本服务的实际机制与 socket

以下映射在预检实例实际读取，session01 的前缀按相同启动器确定；每行 source 对应 env 后自动选择，不手工借用其他行的 socket。

| 机制 | session01 socket |
|---|---|
| external.row2_faulty_requant | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-0.sock |
| 3.act_fn_output_mantissa3_round | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-1.sock |
| external.module_input_gain | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-7.sock |
| external.quant_result_saturation | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-3.sock |
| 11.faulty_requant_half | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-4.sock |
| external.row12_lm_head_weight | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-5.sock |
| external.row14_int8_token_post | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-14.sock |
| 15.alias_detach | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-7.sock |
| 18.variance_under4 | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-18-under4.sock |
| external.row19_bf16_reverse_splitk | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-9.sock |
| 20.buffer_substitute | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-10.sock |
| external.row21_param_perturb | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-11.sock |
| 22.wrong_row | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-12.sock |
| 39.output_proxy | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-13.sock |
| external.row24_exponential_noise | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-14.sock |
| 26.fia_destination | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-15.sock |
| 28.fia.query_partition_proxy | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-16.sock |
| 18.variance_over4 | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-17.sock |
| 31.scale_transfer_break | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-18.sock |
| external.row37_rounding_trunc | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-19.sock |
| 39.matmul_range | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-20.sock |
| external.row40_in_block | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-21.sock |
| 41.tail_column | /run/dcatpfi-b1/manual-text-20261204-session01/normal/product-growth-22.sock |
