# c20 八项 A2 回归结果

w19，源码清单82b86d89…；11:02完成8/8。完整logits采集开启；原8题×4/8 token。所有项完整logits恢复、真实消费、双rank审计通过；不是验收登记。

| 项 | 回答变化 | 非有限请求 | inject墙钟秒 | clean墙钟秒 |
|---|---:|---:|---:|---:|
| b3_row12_vocabulary_collapse | 3 | 0 | 0.737 | 0.732 |
| b3_row19_accumulation_precision | 16 | 0 | 0.39 | 0.387 |
| b3_row20_input_buffer_swap | 14 | 2 | 0.44 | 0.409 |
| b3_row22_position_row_swap | 2 | 0 | 0.384 | 0.396 |
| b3_row39_accumulation_range | 16 | 0 | 0.409 | 0.407 |
| generic_logits_inf | 0 | 16 | 0.384 | 0.387 |
| generic_logits_nan | 0 | 16 | 0.387 | 0.385 |
| generic_logits_random | 16 | 0 | 0.385 | 0.385 |

原件路径、SHA、rank计数与吞吐见a2-w19-progress.json。c21仍重跑logits三项和20/12，之后以新名进行55项日常检查。
