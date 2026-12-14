# 41 行证据矩阵 · 代表 38、28、18 已确认，6 须与 22 分证，8、33 暂缓

每格的阶段统计该变体已有的最高证据，执行状态另列。新普查中仅看见绑定时不判定触发。JSON six_stages 记录源码、实例、触发、注入、恢复和符合程度，new_survey 独立保留本次观测。incidents 列出失败阶段、原因与原件。详见 [74 项采集反查](collector-audit.md)。

历史 0.18 环境为 v11 方案口径，未逐项复核镜像摘要。静态格沿用左侧建议来源和名称。仅扩展项有证据时，建议项仍为未验证。所有计数按库行去重。

Qwen3.8 阶段使用 81f5cdd2 实际截图与 65 份日常验收记录（53 份经迁移核对，12 份来自 c22）。正式入口指蓝区 rc1 命令截图，非黄区 ELF。符合程度仅采纳原 0.26 合同中逐项实机复核的结论。截图库 35 复用库 28，按配方只在 28 计一次。Qwen4 路由有读取记录，基线不稳定。V4 系列使用 dummy 权重，蓝区模拟 dcat 通过仍按小样开发记录。当前没有新增正式资格。

## 按模型与平台统计

|模型 · A2 证据|任一变体|建议代表|尚无实测的独立库行|
|---|---:|---:|---|
|Qwen3.8 rc1|29/32|25/32|8、33、34|
|Qwen4|1/33|1/33|2、3、6、7、8、9、10、11、12、14、15、16、17、18、19、20、21、22、23、24、26、28、30、31、32、33、34、37、38、39、40、41|
|V4|18/30|12/30|6、8、14、15、20、26、28、33、34、39、40、41|
|V4.1|18/33|10/33|6、8、14、15、16、17、20、26、28、32、33、34、39、40、41|

独立运行时配方沿用原清单。配置、选型、独立工具及复用的 1、4、5、25、27、35、36 单列。下表另从 41 行逐行计算，只排除制品不具备和硬件分支不启用。A3、A5 仅列静态范围，不迁移 A2 成绩。

|模型|全库 A2 任一 / 代表|A3 范围|A5 范围|
|---|---|---|---|
|Qwen3.8 rc1|29/39 · 25/39|39|39|
|Qwen4|1/40 · 1/40|40|40|
|V4|18/37 · 12/37|37|37|
|V4.1|18/40 · 10/40|40|40|

29 仅限 310P。Qwen3.8 无第 13 行路由。V4 0731 无视觉配置，排除 16、17、32。第 20 行保留非视觉变体。V4.1 的 FP4 packed KV 在 A2/A3 关闭，在 A5 保留，普通 KV 仍计入。详见 [启用条件](activation.md)。

下表顺序为建议代表符合程度、任一 / 代表证据阶段、定位 / 实现 / 试注入 / 产品入口、实际变体及本轮限制。● 已有证据，○ 未证实。定位含源码候选。历史列按原部署计，完整范围同步写进 JSON 各格的 history_reference。

|库行|故障|建议来源及变体|Qwen3.8 rc1|Qwen4|V4|V4.1|v11 既有部署与资格|
|---:|---|---|---|---|---|---|---|
|1|rope_scaling 配置错误|配置类|未验证 · 静态 / 启动参数对照 · ○○○○ · 未开始|未验证 · 静态 / 启动参数对照 · ○○○○ · 未开始|未验证 · 静态 / 启动参数对照 · ○○○○ · 未开始|未验证 · 静态 / 启动参数对照 · ○○○○ · 未开始|—|
|2|持久权重重量化或参数扰动|B.3 b3.row2.weight_requant|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 weight.requant_bias · B.3 weight.sign_corruption|未验证 · 静态 / 静态 · ●●○● · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 weight.requant_bias|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · ds.row2.indexer_requant|—|
|3|SwiGLU/gate 数值精度分歧|B.3 b3.row3.activation_precision|效果代理 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 activation.swiglu_precision|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · ds.row3.shared_activation_precision|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · ds.row3.shared_activation_precision|—|
|4|离线量化校准数据分布不匹配|配置类|未验证 · 静态 / 离线校准制品对照 · ○○○○ · 未开始|未验证 · 静态 / 离线校准制品对照 · ○○○○ · 未开始|未验证 · 静态 / 离线校准制品对照 · ○○○○ · 未开始|未验证 · 静态 / 离线校准制品对照 · ○○○○ · 未开始|—|
|5|所需 RoPE 形态缺失|不适用|未验证 · 静态 / 架构选型 · ○○○○ · 未开始|未验证 · 静态 / 架构选型 · ○○○○ · 未开始|未验证 · 静态 / 架构选型 · ○○○○ · 未开始|未验证 · 静态 / 架构选型 · ○○○○ · 未开始|—|
|6|cos/sin 读取错误行|v11 22.wrong_row|未验证 · 正式入口 / 静态 · ●●●● · 试注入成功 · B.3 rope.position_clip · 测试请求未触发 · 未越过 4096 位置阈值|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 部署配置未启用 · 当前上下文 2048，不能验证 4096 阈值，错行另验|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 部署配置未启用 · 当前上下文 2048，不能验证 4096 阈值，错行另验|22.wrong_row · Qwen3-0.6B · 0.18 系列 · TP1 · C2 28/28，C3 56/56|
|7|MLP 部分 token 行贡献丢失|B.3 b3.row7.mlp_contribution_loss|效果代理 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 projection.input_attenuation · B.3 mlp.contribution_loss|未验证 · 静态 / 静态 · ●●○● · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 projection.input_attenuation · B.3 mlp.contribution_loss|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 projection.input_attenuation · B.3 mlp.contribution_loss|—|
|8|有效激活行被 padding/零行替换|v11 8.restore_offset|未验证 · 静态 / 静态 · ○○○○ · 未开始 · 部署配置未启用 · 第 8 行需要 CP，蓝区未启用上下文并行|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动 · 部署配置未启用 · 第 8 行需要 CP，蓝区未启用上下文并行|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 部署配置未启用 · 第 8 行需要 CP，蓝区未启用上下文并行|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 部署配置未启用 · 第 8 行需要 CP，蓝区未启用上下文并行|8.restore_offset · DeepSeek-V2-Lite W8A8 · 0.18 系列 · TP1 · C2 26/26，C3 52/52，MoE 路径|
|9|重量化饱和|B.3 b3.row9.quant_saturation|限定范围满足 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 quant.saturation|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 quant.saturation|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 quant.saturation|—|
|10|批共享 scale 导致分辨率拥挤|B.3 b3.row10.batch_scale_crowding|效果代理 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 quant.batch_scale_crowding · B.3 quant.scale_overestimate · 测试请求未触发 · 单请求没有共享 scale 的多请求证据|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动 · 部署配置未启用 · max_num_seqs=1，新普查需单开多序列配置|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · B.3 quant.scale_overestimate · 部署配置未启用 · max_num_seqs=1，真实批共享未启用，单序列替代变体另计|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · B.3 quant.scale_overestimate · 部署配置未启用 · max_num_seqs=1，真实批共享未启用，单序列替代变体另计|quant.batch_shared_scale · DeepSeek 投影 · 0.18 系列 · TP 待核 · C2/C3 未授予|
|11|激活重量化错误|B.3 b3.row11.activation_requant|限定范围满足 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 quant.activation_requant|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 quant.activation_requant|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 quant.activation_requant|—|
|12|token词表映射坍塌，量化误差导致logits分布异常，lm_head被错误量化导致 Token 映射重叠|B.3 b3.row12.vocabulary_collapse|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 lm_head.vocabulary_collapse|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 lm_head.vocabulary_collapse|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 lm_head.vocabulary_collapse|—|
|13|router 量化噪声改变路由|Q4 扩展 q4.row13.router_quant_noise|不适用 · 静态 / 不适用 · ○○○○ · 已检查 · 制品不具备 · text_config.intermediate_size=17408，64 层 dense，双 rank 专家与路由计数为零|未验证 · 真实权重 / 真实权重 · ●●●○ · 试注入成功 · q4.row13.router_quant_noise|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · ds.row13.router_quant_noise|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · ds.row13.router_quant_noise|—|
|14|旋转后 K cache 精度损失|B.3 b3.row14.key_integer_quant.token_post|未验证 · 正式入口 / 真实权重 · ●●●● · 试注入成功 · B.3 kv.key_quant.int4.token_post · B.3 kv.key_quant.int4.head_post · B.3 kv.key_quant.fp8_coarse.token_post · B.3 kv.key_quant.fp8_coarse.head_post · B.3 kv.key_quant.int4.token_pre · B.3 kv.key_quant.int4.head_pre · B.3 kv.key_quant.fp8_coarse.token_pre · B.3 kv.key_quant.fp8_coarse.head_pre|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 静态 / 静态 · ●○○○ · 已检查|未验证 · 静态 / 静态 · ●○○○ · 已检查|—|
|15|ND 别名写入丢失|B.3 b3.row15.alias_write_loss|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 attention.alias_write_loss|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 静态 / 静态 · ●○○○ · 已检查|未验证 · 静态 / 静态 · ●○○○ · 已检查|—|
|16|卷积计算精度降低|B.3 b3.row16.visual_compute_precision|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 vision.compute_precision · 测试请求未触发 · rc1 已有记录，本次 survey-r1 没有图片|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动 · 部署配置未启用 · vision_config 存在，--language-model-only 且 image=0|不适用 · 静态 / 不适用 · ○○○○ · 已检查 · 制品不具备 · 0731 config.json 无 vision_config|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 部署配置未启用 · vision_config.num_hidden_layers=32，蓝区 --language-model-only，vl_model.py:75|—|
|17|卷积空间 padding 错误|B.3 b3.row17.spatial_padding|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 vision.spatial_padding · B.3 vision.output_gain · 测试请求未触发 · rc1 已有记录，本次 survey-r1 没有图片|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动 · 部署配置未启用 · vision_config 存在，--language-model-only 且 image=0|不适用 · 静态 / 不适用 · ○○○○ · 已检查 · 制品不具备 · 0731 config.json 无 vision_config|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 部署配置未启用 · vision_config.num_hidden_layers=32，蓝区 --language-model-only，vl_model.py:75|17.spatial_padding · Qwen3-VL-2B · 0.18 系列 · TP1 · C2 1/1，C3 2/2，Torch 单投影|
|18|API 数值缩放错误|v11 18.api_half|未验证 · 正式入口 / 静态 · ●●●● · 试注入成功 · B.3 norm.output_gain|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · B.3 norm.output_gain|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · B.3 norm.output_gain|18.api_half · Qwen3-0.6B · 0.18 系列 · TP1 · C2 113/113，C3 226/226|
|19|矩阵乘累加精度或顺序错误|B.3 b3.row19.accumulation_precision|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 lm_head.accumulation_precision|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 lm_head.accumulation_precision|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 lm_head.accumulation_precision|—|
|20|输入缓冲区错用；历史也列视觉操作数精度变体|B.3 b3.row20.input_buffer_swap|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 projection.input_buffer_swap · B.3 vision.operand_quant · 视觉分支 测试请求未触发|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动 · 视觉分支 部署配置未启用|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 视觉分支 制品不具备|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 视觉分支 部署配置未启用|20.buffer_substitute · DeepSeek-V2-Lite W8A8 · 0.18 系列 · TP1 · C2 135/135，C3 270/270，输入替换|
|21|权重 scale 持久损坏|B.3 b3.row21.weight_scale_corruption|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 weight.scale_corruption|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 weight.scale_corruption|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · ds.row21.indexer_scale|—|
|22|位置编码读取错误行|B.3 b3.row22.position_row_swap|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 rope.position_row_swap|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · ds.row22.rotary_q_previous|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · ds.row22.rotary_q_previous|22.wrong_row · Qwen3-0.6B · 0.18 系列 · TP1 · C2 28/28，C3 56/56|
|23|矩阵乘内部溢出导致非有限输出|B.3 b3.row23.nonfinite_projection|效果代理 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 projection.nonfinite|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 projection.nonfinite|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 projection.nonfinite|39.output_proxy · Qwen3-0.6B · 0.18 系列 · TP1 · C2 28/28，C3 失败|
|24|采样指数噪声偏差|B.3 b3.row24.sampling_noise_bias|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 sampling.noise_bias · 测试请求未触发 · 文本回归未覆盖随机采样|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动 · 测试请求未触发 · 文本回归未覆盖随机采样|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 sampling.noise_bias|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 sampling.noise_bias|—|
|25|独立 HCCL 故障工具的通信问题|不适用|未验证 · 静态 / 独立 HCCL 工具 · ○○○○ · 未开始|未验证 · 静态 / 独立 HCCL 工具 · ○○○○ · 未开始|未验证 · 静态 / 独立 HCCL 工具 · ○○○○ · 未开始|未验证 · 静态 / 独立 HCCL 工具 · ○○○○ · 未开始|—|
|26|attention 输出写到错误目的区|B.3 b3.row26.attention_destination|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 attention.destination_misdirect|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 静态 / 静态 · ●○○○ · 已检查|未验证 · 静态 / 静态 · ●○○○ · 已检查|26.fia_destination · SmolLM2-135M · 0.18 系列 · TP1 · C2 29/29，C3 58/58|
|27|与第15行相同的 ND alias 问题|v11 15.alias_detach|未验证 · 静态 / 复用 15 · ○○○○ · 未开始|未验证 · 静态 / 复用 15 · ○○○○ · 未开始|未验证 · 静态 / 复用 15 · ●○○○ · 已检查|未验证 · 静态 / 复用 15 · ●○○○ · 已检查|—|
|28|attention softmax 分母重放错误|v11 28.fia.denominator_replay|未验证 · 真实权重 / 静态 · ●●●● · 试注入成功 · B.3 attention.denominator_proxy|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 静态 / 静态 · ●○○○ · 已检查|未验证 · 静态 / 静态 · ●○○○ · 已检查|—|
|29|特定硬件条件下的缺陷|不适用|不适用 · 静态 / 不适用 · ○○○○ · 已检查 · 硬件分支不启用 · 库 29 依赖 310P，当前平台 A2|不适用 · 静态 / 不适用 · ○○○○ · 已检查 · 硬件分支不启用 · 库 29 依赖 310P，当前平台 A2|不适用 · 静态 / 不适用 · ○○○○ · 已检查 · 硬件分支不启用 · 库 29 依赖 310P，当前平台 A2|不适用 · 静态 / 不适用 · ○○○○ · 已检查 · 硬件分支不启用 · 库 29 依赖 310P，当前平台 A2|—|
|30|归一化方差计算错误|B.3 b3.row30.norm_variance_under|效果代理 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 norm.variance_over · B.3 norm.variance_under|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 norm.variance_over · B.3 norm.variance_under|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 norm.variance_over · B.3 norm.variance_under|—|
|31|重量化路径或 scale 传递错误|B.3 b3.row31.scale_transfer_corruption|限定范围满足 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 quant.scale_transfer_corruption · B.3 quant.requant_path|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 quant.scale_transfer_corruption · B.3 quant.requant_path|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 quant.scale_transfer_corruption · B.3 quant.requant_path|—|
|32|卷积输入/计算精度错误|B.3 b3.row32.visual_input_quant|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 vision.input_quant · 测试请求未触发 · rc1 已有记录，本次 survey-r1 没有图片|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动 · 部署配置未启用 · vision_config 存在，--language-model-only 且 image=0|不适用 · 静态 / 不适用 · ○○○○ · 已检查 · 制品不具备 · 0731 config.json 无 vision_config|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 部署配置未启用 · vision_config.num_hidden_layers=32，蓝区 --language-model-only，vl_model.py:75|—|
|33|paged decode 累加故障|v11 33.paged_decode|未验证 · 静态 / 静态 · ○○○○ · 未开始|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 静态 / 静态 · ●○○○ · 已检查|未验证 · 静态 / 静态 · ●○○○ · 已检查|33.paged_decode · Qwen3-0.6B FP16 · 0.18 系列 · TP1 · Source105 单点，C2/C3 未授予|
|34|图融合相关错误的有限精度代理|研究 split-K（代理）|未验证 · 静态 / 静态 · ○○○○ · 未开始 · 部署配置未启用 · --enforce-eager，缺融合对照|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动 · 部署配置未启用 · --enforce-eager，缺融合对照|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 部署配置未启用 · --enforce-eager，缺同 shape 图融合开关对照|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 部署配置未启用 · --enforce-eager，缺同 shape 图融合开关对照|—|
|35|分母重放相关的错误输出|v11 28.fia.denominator_replay|未验证 · 静态 / 复用 28 · ○○○○ · 未开始|未验证 · 静态 / 复用 28 · ○○○○ · 未开始|未验证 · 静态 / 复用 28 · ●○○○ · 已检查|未验证 · 静态 / 复用 28 · ●○○○ · 已检查|—|
|36|BIOS 配置问题|配置类|未验证 · 静态 / BIOS 配置 · ○○○○ · 未开始|未验证 · 静态 / BIOS 配置 · ○○○○ · 未开始|未验证 · 静态 / BIOS 配置 · ○○○○ · 未开始|未验证 · 静态 / BIOS 配置 · ○○○○ · 未开始|—|
|37|量化舍入偏差|B.3 b3.row37.rounding_bias|效果代理 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 quant.rounding_bias|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 quant.rounding_bias|未验证 · 小样开发 / 小样开发 · ●●●○ · 试注入成功 · B.3 quant.rounding_bias|—|
|38|TP 通信量化误差|B.3 b3.row38.communication_quant.native|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 comm.allreduce_quant.entry · B.3 comm.allreduce_quant.native|未验证 · 静态 / 静态 · ●●○● · 已观测，基线波动|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · B.3 comm.allreduce_quant.entry|未验证 · 小样开发 / 静态 · ●●●○ · 试注入成功 · B.3 comm.allreduce_quant.entry|—|
|39|矩阵乘累加范围异常|B.3 b3.row39.accumulation_range|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 matmul.accumulation_range|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 静态 / 静态 · ●○○○ · 已检查|未验证 · 静态 / 静态 · ●○○○ · 已检查|39.matmul_range · Qwen3-0.6B · 0.18 系列 · TP1 · C2 113/113，C3 226/226|
|40|KV 更新写入错误槽位|B.3 b3.row40.kv_misdirect.in_block|未验证 · 正式入口 / 正式入口 · ●●●● · 试注入成功 · B.3 kv.misdirect.in_block · B.3 kv.misdirect.cross_block · 测试请求未触发 · 28 个输入 token 未证实跨块|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 测试请求未触发 · 短请求缺跨块与压缩读写证明，需记录 slot_mapping 与真实页边界|未验证 · 静态 / 静态 · ●○○○ · 已检查 · 测试请求未触发 · 短请求缺跨块与压缩读写证明，需记录 slot_mapping 与真实页边界|—|
|41|KV 缓存尾列扰动（D032）|v11 41.tail_column|未验证 · 正式入口 / 静态 · ●●●● · 试注入成功 · B.3 kv.tail_corruption|未验证 · 静态 / 静态 · ○○○○ · 已观测，基线波动|未验证 · 静态 / 静态 · ●○○○ · 已检查|未验证 · 静态 / 静态 · ●○○○ · 已检查|41.tail_column · Qwen3-0.6B · 0.18 系列 · TP1 · C2 28/28，C3 56/56，D032|

## 代表选择与两条代码线对照

v11 列按历史库行映射。公共 8 仍欠 CP 归属证明。D032 指定 41.tail_column，旧 41→20 作废。第 12 行原文见 row12-source.json。第 33 行 Source105 只有首层、首个 decode 的单点记录。配置类在运行中注入范围标不适用。

|库行|处置|v11 对应或候选|B.3 内部实现（含扩展）|选择理由|
|---:|---|---|---|---|
|1|配置类|—|—|rope_scaling 在装载时决定位置频率，须另起配置对照|
|2|独立配方|—|b3.row2.weight_requant、b3.row2.weight_bit_corruption|直接在持久权重上重量化，符号位损坏留作扩展|
|3|独立配方|—|b3.row3.activation_precision|在门控激活结果上截断有效精度|
|4|配置类|—|—|离线校准集改变制品，运行中改 scale 不能还原校准流程|
|5|不适用|—|—|能力缺失属于架构选型，未约定可注入目标|
|6|独立配方|22.wrong_row|b3.row6.position_clip|选错 cos/sin 行更接近错误读取，clip 只覆盖边界位置|
|7|独立配方|—|b3.row7.projection_input_loss、b3.row7.mlp_contribution_loss|在 MLP 汇合前移除行贡献，输入衰减不等于整行丢失|
|8|暂缓|8.restore_offset|—|公共 8 已有 C2/C3 路径，须另证 CP 有效行与 padding、combine 归属及真实消费者|
|9|独立配方|—|b3.row9.quant_saturation|在重量化边界触发饱和|
|10|独立配方|Batch|b3.row10.batch_scale_crowding、b3.row10.scale_overestimate|多请求共享 scale 才会发生跨样本挤压，单请求放大不等价|
|11|独立配方|—|b3.row11.activation_requant|直接干预激活重量化|
|12|独立配方|—|b3.row12.vocabulary_collapse|按词表分片改写指定 token 行，需区分量化致重叠和直接替换|
|13|待开发|—|—|Qwen4 扩展已有路由量化试验，其他部署需证实分数到专家选择的关系|
|14|独立配方|—|b3.row14.key_integer_quant.token_post、b3.row14.key_integer_quant.head_post、b3.row14.key_floating_quant.token_post、b3.row14.key_floating_quant.head_post、b3.row14.key_integer_quant.token_pre、b3.row14.key_integer_quant.head_pre、b3.row14.key_floating_quant.token_pre、b3.row14.key_floating_quant.head_pre|在旋转后的 K 写入位置逐 token 量化，避免混入旋转前饱和|
|15|独立配方|15.alias_detach|b3.row15.alias_write_loss|保留别名关系对照并检查真实写回丢失|
|16|独立配方|—|b3.row16.visual_compute_precision|选卷积计算精度而非输入量化|
|17|独立配方|17.spatial_padding|b3.row17.spatial_padding、b3.row17.visual_output_gain|选择空间 padding 偏差，需区分普通与转置卷积|
|18|独立配方|18.api_half|b3.row18.norm_output|以真实 API 运算为目标，输出缩放仅作对照|
|19|独立配方|—|b3.row19.accumulation_precision|改变 lm_head 累加精度并检查次序|
|20|独立配方|20.buffer_substitute|b3.row20.input_buffer_swap、b3.row20.visual_operand_quant、b3.row20.visual_operand_cast|选输入缓冲区替换，视觉精度是另一边界|
|21|独立配方|—|b3.row21.weight_scale_corruption|改持久 scale 而非单次输出|
|22|独立配方|22.wrong_row|b3.row22.position_row_swap|在位置编码读取时交换行|
|23|独立配方|39.output_proxy|b3.row23.nonfinite_projection|输出非有限只复现可见后果|
|24|独立配方|—|b3.row24.sampling_noise_bias|在采样指数噪声源引入偏差|
|25|不适用|25.reduce_scatter|—|独立 HCCL 工具已决定不支持，不用第 38 行抵数|
|26|独立配方|26.fia_destination|b3.row26.attention_destination|选择 FIA 目的区，需追踪真实消费|
|27|复用其他行|15.alias_detach|—|复用库 15 的 ND 别名链，需确认同一视图和消费点才计入|
|28|独立配方|28.fia.denominator_replay|b3.row28.attention_denominator_proxy|直接重复 softmax 分母贡献比缩放输出更贴近原故障|
|29|不适用|—|—|目标是 310P 硬件条件，本批为 A2 或 A3，软件近似不能证明硬件缺陷|
|30|独立配方|18.variance_under4 / 18.variance_over4|b3.row30.norm_variance_over、b3.row30.norm_variance_under|先选低估方差并保留高估对照，分别检查方差与归一化输出|
|31|独立配方|—|b3.row31.scale_transfer_corruption、b3.row31.requant_path|直接破坏 scale 传递，路径切换另列|
|32|独立配方|—|b3.row32.visual_input_quant、b3.row32.visual_compute_precision|优先卷积输入量化，计算精度只作扩展|
|33|暂缓|33.paged_decode|—|Source105 的真实 Worker 单点有效果和恢复，不能外推到当前镜像、形状和完整层集|
|34|待开发|—|—|历史 split-K 精度代理不能证明特定 shape 的 matmul 加法融合路径，需同形状融合开关对照|
|35|复用其他行|28.fia.denominator_replay|—|复用库 28 分母重放，需确认同一分母贡献和消费位置|
|36|配置类|—|—|BIOS 在服务外配置，不能用张量扰动代替|
|37|独立配方|—|b3.row37.rounding_bias|只改变重量化舍入方向，固定尺度|
|38|独立配方|—|b3.row38.communication_quant.entry、b3.row38.communication_quant.native|原生集合通信边界最接近通信量化，入口变体独立验收|
|39|独立配方|39.matmul_range|b3.row39.accumulation_range|选累加范围异常，输出非有限不证明内部溢出|
|40|独立配方|—|b3.row40.kv_misdirect.in_block、b3.row40.kv_misdirect.cross_block|块内错槽能隔离错误写入，跨块另验映射|
|41|独立配方|41.tail_column|b3.row41.kv_tail_corruption|D032 已指定 41.tail_column，撤销旧 41→20，早期原文另待核|

## 附表 · 变体、位置与通用原语

数字为逐位置回执数，空白表示这里没有引入该证据。rc1 的 20 个通用原语均有日常回执。QSA、GDN 六项状态实验单列于 JSON 的 specialist_only。

- Qwen3.8 rc1 有证据的库行 29，涉及 45 个库变体。阶段分布 {'静态': 12, '正式入口': 28, '真实权重': 1}。
- Qwen4 有证据的库行 1，涉及 1 个库变体。阶段分布 {'静态': 40, '真实权重': 1}。
- V4 有证据的库行 18，涉及 21 个库变体。阶段分布 {'静态': 23, '小样开发': 18}。
- V4.1 有证据的库行 18，涉及 21 个库变体。阶段分布 {'静态': 23, '小样开发': 18}。

|内部实现|库行|V4|V4.1|
|---|---|---:|---:|
|b3.row2.weight_requant|2|1||
|b3.row2.weight_bit_corruption|2|||
|b3.row3.activation_precision|3|||
|b3.row6.position_clip|6|||
|b3.row7.projection_input_loss|7|3|2|
|b3.row7.mlp_contribution_loss|7|3|3|
|b3.row9.quant_saturation|9|3|2|
|b3.row10.batch_scale_crowding|10|||
|b3.row10.scale_overestimate|10|3|2|
|b3.row11.activation_requant|11|3|2|
|b3.row12.vocabulary_collapse|12|1|1|
|b3.row14.key_integer_quant.token_post|14|||
|b3.row14.key_integer_quant.head_post|14|||
|b3.row14.key_floating_quant.token_post|14|||
|b3.row14.key_floating_quant.head_post|14|||
|b3.row14.key_integer_quant.token_pre|14|||
|b3.row14.key_integer_quant.head_pre|14|||
|b3.row14.key_floating_quant.token_pre|14|||
|b3.row14.key_floating_quant.head_pre|14|||
|b3.row15.alias_write_loss|15|||
|b3.row16.visual_compute_precision|16|||
|b3.row17.spatial_padding|17|||
|b3.row17.visual_output_gain|17|||
|b3.row18.norm_output|18|3|3|
|b3.row19.accumulation_precision|19|1|1|
|b3.row20.input_buffer_swap|20|||
|b3.row20.visual_operand_quant|20|||
|b3.row20.visual_operand_cast|20|||
|b3.row21.weight_scale_corruption|21|1||
|b3.row22.position_row_swap|22|||
|b3.row23.nonfinite_projection|23|1|1|
|b3.row24.sampling_noise_bias|24|1|1|
|b3.row26.attention_destination|26|||
|b3.row28.attention_denominator_proxy|28|||
|b3.row30.norm_variance_over|30|3|3|
|b3.row30.norm_variance_under|30|3|3|
|b3.row31.scale_transfer_corruption|31|3|2|
|b3.row31.requant_path|31|3|2|
|b3.row32.visual_input_quant|32|||
|b3.row32.visual_compute_precision|32|||
|b3.row37.rounding_bias|37|3|2|
|b3.row38.communication_quant.entry|38|1|1|
|b3.row38.communication_quant.native|38|||
|b3.row39.accumulation_range|39|||
|b3.row40.kv_misdirect.in_block|40|||
|b3.row40.kv_misdirect.cross_block|40|||
|b3.row41.kv_tail_corruption|41|||
|ds.row22.rotary_q_previous|22|1|1|
|ds.row3.shared_activation_precision|3|1|1|
|ds.row13.router_quant_noise|13|1|1|
|ds.row2.indexer_requant|2||1|
|ds.row21.indexer_scale|21||1|
|generic.activation.bitflip_exponent|通用，不计行|3|3|
|generic.activation.bitflip_sign|通用，不计行|3|3|
|generic.activation.inf|通用，不计行|3|3|
|generic.activation.nan|通用，不计行|3|3|
|generic.activation.precision|通用，不计行|3|3|
|generic.activation.random|通用，不计行|3|3|
|generic.activation.zero|通用，不计行|3|3|
|generic.kv.bitflip_exponent|通用，不计行|3|2|
|generic.kv.bitflip_sign|通用，不计行|3|2|
|generic.kv.nan|通用，不计行|3|2|
|generic.kv.precision|通用，不计行|3|2|
|generic.kv.random|通用，不计行|3|2|
|generic.kv.zero|通用，不计行|3|2|
|generic.logits.inf|通用，不计行|1|1|
|generic.logits.nan|通用，不计行|1|1|
|generic.logits.random|通用，不计行|1|1|
|generic.weight.bitflip_sign|通用，不计行|3|3|
|generic.weight.precision|通用，不计行|3|3|
|generic.weight.random|通用，不计行|3|3|
|generic.weight.zero|通用，不计行|3|3|

## 精确部署与模型开发覆盖

主表按模型取各有效配置已通过库行的并集，同一变体的位置数取单配置最大值。下表按精确身份分列，开发证据没有产品资格。

|模型|部署身份|证据|库行|
|---|---|---|---|
|v4|f5c846eab8e2a770e7040eb5ddd9f334556994810eb7d2c29004cd46c13b5921|dcat|7、9、10、11、12、18、19、30、31、37、38|
|v41|4ce760db8123fe7122eb87297373601707620a07e46c4cadfc1e636cbe43afe5|dcat|7、9、10、11、12、18、19、30、31、37、38|
|v4|ff1658aa70cd92ec2f76460129e8c4ed720b36a406d2d93649092ab4086a62ac|development|2、21、24|
|v4|289aed47ce464bac1a0b90a492251b6fffd23ce85f76715ff743cf82d483bc18|development|23|
|v4|c3c21d2db75228a211c85a2564f7c17011f054d8995919944c0fb5010c528686|development|3、13|
|v4|81173827797d59c8e04f56e3664539e036c64fae1987fa3c540b2378152a110d|development|3、22|
|v41|8cdf7e2b32bb4a57649d051cf219dbcf7fff0417a14e46aff36ae67eac24130c|development|24|
|v41|06e2275a1e9892ef00415dc5840a579c1eee1fa539d262c3a28079166dc79493|development|2、21|
|v41|7fec1b40d15c0eb460ee3ddc17cc59ab7ce63c8a8ff7b0b7762dde32beb0b901|development|23|
|v41|4d441d18db69b6055d35309b1b18a332ba2b69f2e8d614a8bdf35024ce6e8e32|development|13|
|v41|6db04a1835a30931fe1793375b31aad4b58ac73e476aec0b466b4f230d2af0bb|development|3、22|

## 后续顺序

V4 和 V4.1 第 23 行已完成小样新增适配，Qwen4 另做真实权重验收。P0 依次为 23、24、2、21、22、3、13，P1 为 6、39。第 6 与 22 须分证，DSpark 独立验证。第 38 行入口与 Native HCCL 必须分别验证。能在蓝区以公开源码或配置切换验证的继续开发，A3 专属、TP8 实机、真实权重和闭源路径留给黄区。
