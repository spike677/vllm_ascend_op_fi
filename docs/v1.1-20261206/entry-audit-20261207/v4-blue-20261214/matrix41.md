# 41 行证据矩阵 · 代表方案待负责人确认

单元格依次给出建议项的符合程度、这一行的最高证据阶段、实际测过的变体。静态格沿用左侧建议来源和名称。仅扩展项有证据时，建议项仍为未验证。所有计数按库行去重。

Qwen3.8 阶段使用 81f5cdd2 实际截图与 65 份日常验收记录（53 份经迁移核对，12 份来自 c22）。正式入口指蓝区 rc1 命令截图，非黄区 ELF。符合程度仅采纳原 0.26 合同中逐项实机复核的结论。截图库 35 复用库 28，按配方只在 28 计一次。Qwen4 路由有读取记录，基线不稳定。V4 系列使用 dummy 权重，蓝区模拟 dcat 通过仍按小样开发记录。当前没有新增正式资格。

|库行|故障|建议来源及变体|Qwen3.8 rc1|Qwen4|V4|V4.1|
|---:|---|---|---|---|---|---|
|1|rope_scaling 配置错误|配置类|不适用 · 静态|不适用 · 静态|不适用 · 静态|不适用 · 静态|
|2|持久权重重量化或参数扰动|B.3 b3.row2.weight_requant|未验证 · 正式入口 · B.3 weight.requant_bias · B.3 weight.sign_corruption|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|3|SwiGLU/gate 数值精度分歧|B.3 b3.row3.activation_precision|效果代理 · 正式入口 · B.3 activation.swiglu_precision|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|4|离线量化校准数据分布不匹配|配置类|不适用 · 静态|不适用 · 静态|不适用 · 静态|不适用 · 静态|
|5|所需 RoPE 形态缺失|不适用|不适用 · 静态|不适用 · 静态|不适用 · 静态|不适用 · 静态|
|6|cos/sin 读取错误行|v11 22.wrong_row|未验证 · 正式入口 · B.3 rope.position_clip|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|7|MLP 部分 token 行贡献丢失|B.3 b3.row7.mlp_contribution_loss|效果代理 · 正式入口 · B.3 projection.input_attenuation · B.3 mlp.contribution_loss|未验证 · 静态|未验证 · 小样开发 · B.3 projection.input_attenuation · B.3 mlp.contribution_loss|未验证 · 小样开发 · B.3 projection.input_attenuation · B.3 mlp.contribution_loss|
|8|有效激活行被 padding/零行替换|v11 8.restore_offset|未验证 · 静态|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|9|重量化饱和|B.3 b3.row9.quant_saturation|限定范围满足 · 正式入口 · B.3 quant.saturation|未验证 · 静态|未验证 · 小样开发 · B.3 quant.saturation|未验证 · 小样开发 · B.3 quant.saturation|
|10|批共享 scale 导致分辨率拥挤|B.3 b3.row10.batch_scale_crowding|效果代理 · 正式入口 · B.3 quant.batch_scale_crowding · B.3 quant.scale_overestimate|未验证 · 静态|未验证 · 小样开发 · B.3 quant.scale_overestimate|未验证 · 小样开发 · B.3 quant.scale_overestimate|
|11|激活重量化错误|B.3 b3.row11.activation_requant|限定范围满足 · 正式入口 · B.3 quant.activation_requant|未验证 · 静态|未验证 · 小样开发 · B.3 quant.activation_requant|未验证 · 小样开发 · B.3 quant.activation_requant|
|12|原始描述缺失，历史仅有 logits 错误/列替换线索|B.3 b3.row12.vocabulary_collapse|未验证 · 正式入口 · B.3 lm_head.vocabulary_collapse|未验证 · 静态|未验证 · 小样开发 · B.3 lm_head.vocabulary_collapse|未验证 · 小样开发 · B.3 lm_head.vocabulary_collapse|
|13|router 量化噪声改变路由|Q4 扩展 q4.row13.router_quant_noise|未验证 · 静态|未验证 · 真实权重 · q4.row13.router_quant_noise|未验证 · 静态|未验证 · 静态|
|14|旋转后 K cache 精度损失|B.3 b3.row14.key_integer_quant.token_post|未验证 · 正式入口 · B.3 kv.key_quant.int4.token_post · B.3 kv.key_quant.int4.head_post · B.3 kv.key_quant.fp8_coarse.token_post · B.3 kv.key_quant.fp8_coarse.head_post · B.3 kv.key_quant.int4.token_pre · B.3 kv.key_quant.int4.head_pre · B.3 kv.key_quant.fp8_coarse.token_pre · B.3 kv.key_quant.fp8_coarse.head_pre|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|15|ND 别名写入丢失|B.3 b3.row15.alias_write_loss|未验证 · 正式入口 · B.3 attention.alias_write_loss|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|16|卷积计算精度降低|B.3 b3.row16.visual_compute_precision|未验证 · 正式入口 · B.3 vision.compute_precision|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|17|卷积空间 padding 错误|B.3 b3.row17.spatial_padding|未验证 · 正式入口 · B.3 vision.spatial_padding · B.3 vision.output_gain|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|18|API 数值缩放错误|v11 18.api_half|未验证 · 正式入口 · B.3 norm.output_gain|未验证 · 静态|未验证 · 小样开发 · B.3 norm.output_gain|未验证 · 小样开发 · B.3 norm.output_gain|
|19|矩阵乘累加精度或顺序错误|B.3 b3.row19.accumulation_precision|未验证 · 正式入口 · B.3 lm_head.accumulation_precision|未验证 · 静态|未验证 · 小样开发 · B.3 lm_head.accumulation_precision|未验证 · 小样开发 · B.3 lm_head.accumulation_precision|
|20|输入缓冲区错用；历史也列视觉操作数精度变体|B.3 b3.row20.input_buffer_swap|未验证 · 正式入口 · B.3 projection.input_buffer_swap · B.3 vision.operand_quant|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|21|权重 scale 持久损坏|B.3 b3.row21.weight_scale_corruption|未验证 · 正式入口 · B.3 weight.scale_corruption|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|22|位置编码读取错误行|B.3 b3.row22.position_row_swap|未验证 · 正式入口 · B.3 rope.position_row_swap|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|23|矩阵乘内部溢出导致非有限输出|B.3 b3.row23.nonfinite_projection|效果代理 · 正式入口 · B.3 projection.nonfinite|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|24|采样指数噪声偏差|B.3 b3.row24.sampling_noise_bias|未验证 · 正式入口 · B.3 sampling.noise_bias|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|25|独立 HCCL 故障工具的通信问题|不适用|不适用 · 静态|不适用 · 静态|不适用 · 静态|不适用 · 静态|
|26|attention 输出写到错误目的区|B.3 b3.row26.attention_destination|未验证 · 正式入口 · B.3 attention.destination_misdirect|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|27|与第15行相同的 ND alias 问题|v11 15.alias_detach|未验证 · 静态|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|28|attention softmax 分母重放错误|v11 28.fia.denominator_replay|未验证 · 真实权重 · B.3 attention.denominator_proxy|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|29|特定硬件条件下的缺陷|不适用|不适用 · 静态|不适用 · 静态|不适用 · 静态|不适用 · 静态|
|30|归一化方差计算错误|B.3 b3.row30.norm_variance_under|效果代理 · 正式入口 · B.3 norm.variance_over · B.3 norm.variance_under|未验证 · 静态|未验证 · 小样开发 · B.3 norm.variance_over · B.3 norm.variance_under|未验证 · 小样开发 · B.3 norm.variance_over · B.3 norm.variance_under|
|31|重量化路径或 scale 传递错误|B.3 b3.row31.scale_transfer_corruption|限定范围满足 · 正式入口 · B.3 quant.scale_transfer_corruption · B.3 quant.requant_path|未验证 · 静态|未验证 · 小样开发 · B.3 quant.scale_transfer_corruption · B.3 quant.requant_path|未验证 · 小样开发 · B.3 quant.scale_transfer_corruption · B.3 quant.requant_path|
|32|卷积输入/计算精度错误|B.3 b3.row32.visual_input_quant|未验证 · 正式入口 · B.3 vision.input_quant|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|33|paged decode 累加故障|v11 33.paged_decode|未验证 · 静态|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|34|图融合相关错误的有限精度代理|研究 split-K（代理）|未验证 · 静态|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|35|分母重放相关的错误输出|v11 28.fia.denominator_replay|未验证 · 静态|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|36|BIOS 配置问题|配置类|不适用 · 静态|不适用 · 静态|不适用 · 静态|不适用 · 静态|
|37|量化舍入偏差|B.3 b3.row37.rounding_bias|效果代理 · 正式入口 · B.3 quant.rounding_bias|未验证 · 静态|未验证 · 小样开发 · B.3 quant.rounding_bias|未验证 · 小样开发 · B.3 quant.rounding_bias|
|38|TP 通信量化误差|B.3 b3.row38.communication_quant.native|未验证 · 正式入口 · B.3 comm.allreduce_quant.entry · B.3 comm.allreduce_quant.native|未验证 · 静态|未验证 · 小样开发 · B.3 comm.allreduce_quant.entry|未验证 · 小样开发 · B.3 comm.allreduce_quant.entry|
|39|矩阵乘累加范围异常|B.3 b3.row39.accumulation_range|未验证 · 正式入口 · B.3 matmul.accumulation_range|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|40|KV 更新写入错误槽位|B.3 b3.row40.kv_misdirect.in_block|未验证 · 正式入口 · B.3 kv.misdirect.in_block · B.3 kv.misdirect.cross_block|未验证 · 静态|未验证 · 静态|未验证 · 静态|
|41|原始描述缺失；旧记录输入替换与后续 KV 尾部映射冲突|v11 20.buffer_substitute|未验证 · 正式入口 · B.3 kv.tail_corruption|未验证 · 静态|未验证 · 静态|未验证 · 静态|

## 代表选择与两条代码线对照

v11 列按历史库行映射。公共 8 仍欠 CP 归属证明。公共 41.tail_column 是后期 KV 实现，不能回填旧库 41。第 33 行 Source105 只有首层、首个 decode 的单点记录。配置类在运行中注入范围标不适用。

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
|12|独立配方|—|b3.row12.vocabulary_collapse|按词表分片改写指定 token 行，原始描述仍需核对|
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
|41|独立配方|20.buffer_substitute|b3.row41.kv_tail_corruption|历史库 41 对应公共 20，后续 B.3 的 KV 尾列对应公共 41，原文补齐前分列|

## 附表 · 变体、位置与通用原语

数字为逐位置回执数，空白表示这里没有引入该证据。rc1 的 20 个通用原语均有日常回执。QSA、GDN 六项状态实验单列于 JSON 的 specialist_only。

- Qwen3.8 rc1 有证据的库行 29，涉及 45 个库变体。阶段分布 {'静态': 12, '正式入口': 28, '真实权重': 1}。
- Qwen4 有证据的库行 1，涉及 1 个库变体。阶段分布 {'静态': 40, '真实权重': 1}。
- V4 有证据的库行 11，涉及 14 个库变体。阶段分布 {'静态': 30, '小样开发': 11}。
- V4.1 有证据的库行 11，涉及 14 个库变体。阶段分布 {'静态': 30, '小样开发': 11}。

|内部实现|库行|V4|V4.1|
|---|---|---:|---:|
|b3.row2.weight_requant|2|||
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
|b3.row21.weight_scale_corruption|21|||
|b3.row22.position_row_swap|22|||
|b3.row23.nonfinite_projection|23|||
|b3.row24.sampling_noise_bias|24|||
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

## 后续顺序

先完成 Qwen4 和开发工具 r1。此后优先没有任何变体证据的库行，按每项工作能补的独立行数排序。V4 系列 KV 先看 14、40、41，再看 Attention 及输出投影、RoPE 和 MoE。第 38 行入口与 Native HCCL 必须分别验证。小样能说明缺口时停止扩展。
