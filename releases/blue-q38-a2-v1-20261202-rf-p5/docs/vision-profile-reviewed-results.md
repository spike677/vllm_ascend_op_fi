# 视觉九项：R6 验收部分结果

蓝区 A2 Ascend910B4 / CANN 9.1.0 / vLLM 0.26 / Qwen3.8 W8A8 / TP2 / eager，安装R6三个wheel。9项三循环、逐项收尾、第6项检查点和全服务收尾均独立通过；尚待RF新进程证明和L3。

| 机制/变体 | 同前缀 ΔNLL | PPL比 | 首token分歧位置 | 文本变化 |
|---|---:|---:|---:|---|
| external.conv3d_compute_downcast | 0.005535 | 1.005551 | 2 | True |
| 17.spatial_padding | 0.287562 | 1.333173 | 2 | True |
| external.conv3d_output_gain | 0.081227 | 1.084617 | 2 | True |
| 20.operator_input_precision_transform | 0.105935 | 1.11175 | 2 | True |
| 32.conv3d_input_e4m3range_fakequant | 0.029617 | 1.03006 | None | False |
| external.conv3d_internal_recompute | 0.005535 | 1.005551 | 2 | True |
| 20.operator_input_precision_transform.bits4 | 0.121562 | 1.129259 | 3 | True |
| 20.operator_input_precision_transform.bits2 | 0.046315 | 1.047404 | None | False |
| 20.operator_input_precision_transform.to_fp16 | 0.005535 | 1.005551 | 2 | True |

每项实际命中一个Conv3d站点。两rank每个首循环eligible/applied/changed/consumed/restored均16，后两循环均8，failed全0；prefill存在真实调用才注入，decode不人为增加调用。两owner、同owner重开、命中/hidden/logits完整指纹、恢复三项、负例原件均保留。

输入为固定确定性64×64图和8道题，每题4个生成token。全部输出有限；第32行与2-bit的文本不变，但logits存在实测变化。全部回答均截断，不能据此给出回答正确率或E1–E4等级。

视觉API prompt NLL未采；原件沿用工具通用提示文字，不把该文字误读为Conv3d只在decode执行。实际故障站点在prefill；同前缀真实decode评分和完整生成位置logits均已采集。

逐项SHA、完整指标与实际部署见R6-vision-effects-census.json。全窗口1763.725秒，477安装源码核对通过，控制器exit0并撤销隔离。
