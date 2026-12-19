## 第 4.4 节 · 按版本追溯的 41 行检查

本表只追溯蓝区同模型开发证据。早期快照、当前目录、正式候选资格各自保留。

全库 41 行，34 行进入独立复核池。历史双入口至少一个变体覆盖 28 行、32 个不同公开名。统一候选尚未签核。现场实测和正式资格均未新增。

按[原始契约及语义位置](causal-inputs.json)、[已复核差异](variant-decisions.json)和[逐项制品及证据索引](variant-trace-dev160.json)查阅。行号相同、名称相同均不表示语义版本相同。任一变体的单点命中不能推出全部位置通过。第一列后面的名称数按公开名去重。 16 类计算属性可并列。原始需求与当前变体分别列示，属性不授予机理等级。 本次核对 35 个目录名及其源文件位置。

按归档与公开名去重，共 100 条双入口记录，28 行有写入、消费和状态恢复回执。原机理一致 14 行（36 条）、效果代理 2 行（11 条）、部分机理一致 16 行（53 条）。另有 0 条未单独定级。同一行可能有多个机制和版本，各等级行数不可相加。

历史观察到 token 变化的有 5 行，有文本差异记录的有 1 行。只统计观察，未归因。量化投影另核 108 个入口周期，首轮 108 个同输入选择，注入期有 10 个 token 序列不同，清理后有 0 个不同。其中 6 个首轮未命中，其变化不计入上面的行数。注入期 6 个选择无法比较文本。清理后序列差异与原值、缓存和审计证据分开判读。

当前制品的逐项实测和指定代表通过数尚未签核。下表机理列保留旧安装版本的记录，新增选点与独立复核见索引。

独立测量按 Worker、生产事件和抽样位置统计。合码指同一行原先异码的元素在改写后同码。多个读者可共用一份输入。每个记录保留自己的启动号、制品和恢复结果，不回填其他入口或改动历史机理等级。

| 库行 | 历史双入口名称 | 旧行级判定 | 当时已安装变体判定 | 复核结论或证据边界 |
|---:|---:|---|---|---|
|1|0|证据不足|—|配置项，核实际 RoPE 参数和派生缓存。 需求属性为配置和制品错误。|
|2|1 · `weight.requant_bias`|原机理一致|部分机理一致|旧开发记录混合了权重扰动与错误重量化。安装版对 INT8 码值加 96 再饱和，保留部分一致，未证明错误尺度重编码。 需求属性为数值编码与重量化。 `weight.requant_bias` → `signed_code_offset@2.0.0`。 `weight.requant_bias` 2.0.0 在 vprod90, vprod91, vprod133, vprod133s, vprod136, vprod136s 的实测范围内为部分机理一致。|
|3|1 · `activation.swiglu_precision`|证据不足|原机理一致|四层小样的共享专家实际门控在融合反量化前截位，Up 区和尺度保持。只支持该门控路径。 需求属性为操作数精度损失。 `activation.swiglu_precision` → `gate_precision@3.0.0`。|
|4|0|证据不足|—|离线校准集与转换制品对照。 需求属性为配置和制品错误。|
|5|0|证据不足|—|选型项，核实际旋转形式和结构。 需求属性为配置和制品错误。|
|6|1 · `rope.position_clip`|部分机理一致|部分机理一致|逐变体及部署查索引 需求属性为索引与映射错误。 `rope.position_clip` → `position_clip@2.0.0`。|
|7|2 · `mlp.contribution_loss`、`moe.expert_overflow`|部分机理一致|原机理一致、部分机理一致|MLP 输出按位丢失和专家超容量合并权重分列。AllGather 结果不代证跨 DP 融合路径。 需求属性为专家与路由错误。 `mlp.contribution_loss` → `mlp_rows@3.0.0`。 `moe.expert_overflow` → `expert_overflow@1.0.0`。|
|8|0|证据不足|—|0.32 V1 在 PCP 大于 1 时还有框架限制。现场 0.34 须按实际版本核。 需求属性为索引与映射错误。|
|9|1 · `quant.saturation`|原机理一致|原机理一致|逐变体及部署查索引 需求属性为数值编码与重量化。 `quant.saturation` → `activation_scale_contraction@2.0.0`（另涉尺度损坏与传递错误）。 `quant.saturation` 2.0.0 在 vprod84, vprod99, vprod101, vprod106c, vprod107, vprod109 的实测范围内为部分机理一致。 [vprod123](vprod123-numeric.json) 的 `quant.saturation` 独立测量中新增裁剪 14616 个元素。 [vprod125](vprod125-numeric.json) 的 `quant.saturation` 独立测量中新增裁剪 47754 个元素。 [vprod126](vprod126-numeric.json) 的 `quant.saturation` 独立测量中新增裁剪 45764 个元素。|
|10|2 · `quant.batch_scale_crowding`、`quant.scale_overestimate`|效果代理|原机理一致|vad7 仅单序列，拒绝共享变体。vm7 同步合批另证。逐行放大后重编码与旧仅传错尺度分开。 需求属性为数值编码与重量化。 `quant.batch_scale_crowding` → `shared_activation_scale@2.0.0`（另涉尺度损坏与传递错误）。 `quant.scale_overestimate` → `expanded_activation_scale@2.0.0`（另涉尺度损坏与传递错误）。 `quant.scale_overestimate` 2.0.0 在 vprod84, vprod99, vprod101, vprod106c, vprod107, vprod109 的实测范围内为部分机理一致。 `quant.batch_scale_crowding` 2.0.0 在 vprod106c, vprod107, vprod109 的实测范围内为部分机理一致。 [vprod123](vprod123-numeric.json) 的 `quant.batch_scale_crowding` 独立测量中12/12 份样本出现合码，其中 12 份同时有请求峰值差异。 [vprod123](vprod123-numeric.json) 的 `quant.scale_overestimate` 独立测量中12/12 份样本出现合码。 [vprod124](vprod124-numeric.json) 的 `quant.batch_scale_crowding` 独立测量中12/12 份样本出现合码，分段回放后按差异码统计，商 14、舍入 0、转码 0、多阶段 0、未解释 0。回放码和实收码共 0 个差异，其中 12 份同时有请求峰值差异。 [vprod125](vprod125-numeric.json) 的 `quant.batch_scale_crowding` 独立测量中10/10 份样本出现合码，分段回放后按差异码统计，商 0、舍入 0、转码 0、多阶段 0、未解释 0。回放码和实收码共 0 个差异，其中 10 份同时有请求峰值差异。 [vprod125](vprod125-numeric.json) 的 `quant.scale_overestimate` 独立测量中10/10 份样本出现合码。 [vprod126](vprod126-numeric.json) 的 `quant.batch_scale_crowding` 独立测量中10/10 份样本出现合码，分段回放后按差异码统计，商 0、舍入 0、转码 0、多阶段 0、未解释 0。回放码和实收码共 0 个差异，其中 10 份同时有请求峰值差异。 [vprod126](vprod126-numeric.json) 的 `quant.scale_overestimate` 独立测量中10/10 份样本出现合码。|
|11|1 · `quant.activation_requant`|原机理一致|部分机理一致|当前操作放大量化前输入后编码。缺少旧定义中错误量化参数的独立证据，保留部分一致。 需求属性为数值编码与重量化。 `quant.activation_requant` → `amplified_activation_encoding@2.0.0`。 `quant.activation_requant` 2.0.0 在 vprod84, vprod99, vprod101, vprod106c, vprod107, vprod109 的实测范围内为部分机理一致。 [vprod127](vprod127-numeric.json) 的 `quant.activation_requant` 独立测量中原码与最近舍入相符且增益后实收变化 15250 个，其中非端点 630 个，固定尺度，实收与 CPU 复算有 0 个差异。 [vprod127s](vprod127s-numeric.json) 的 `quant.activation_requant` 独立测量中原码与最近舍入相符且增益后实收变化 50524 个，其中非端点 5802 个，固定尺度，实收与 CPU 复算有 4 个差异。 [vprod127r](vprod127r-numeric.json) 的 `quant.activation_requant` 独立测量中原码与最近舍入相符且增益后实收变化 50586 个，其中非端点 4806 个，固定尺度，实收与 CPU 复算有 0 个差异。 [vprod128](vprod128-numeric.json) 的 `quant.activation_requant` 独立测量中原码与最近舍入相符且增益后实收变化 50524 个，其中非端点 5802 个，固定尺度，实收与 CPU 复算有 4 个差异，分段回放后按差异码统计，商 4、舍入 0、转码 0、多阶段 0、未解释 0。回放码和实收码共 0 个差异。|
|12|1 · `lm_head.vocabulary_collapse`|部分机理一致|原机理一致|原文明确指向词表权重。中心化 INT8 步长人为扩大 256 倍后发生碰撞，真实投影和词表汇聚已核。强度不代表自然误差。 需求属性为数值编码与重量化。 `lm_head.vocabulary_collapse` → `vocabulary_int8@3.0.0`。|
|13|1 · `moe.router_round`|原机理一致|原机理一致|区分逻辑专家换员、排序和物理副本。现场实际选择器和融合分派待核。 需求属性为专家与路由错误。 `moe.router_round` → `router_round@1.0.0`（另涉操作数精度损失）。|
|14|1 · `kv.key_quant.int4.token_post`|部分机理一致|部分机理一致|逐变体及部署查索引 需求属性为操作数精度损失。 `kv.key_quant.int4.token_post` → `key_post_int4@2.1.0`（另涉数值编码与重量化）。旋转后联合 KV 后缀，聚合值也可能改变。|
|15|1 · `attention.alias_write_loss`|原机理一致|原机理一致|逐变体及部署查索引 需求属性为存储别名错误。 `attention.alias_write_loss` → `alias_lost_update@2.0.0`。|
|16|0|证据不足|—|所审视觉塔使用 Linear。待现场 1214 实装结构、权重与调用核实。 需求属性为操作数精度损失。 `vision.compute_precision` → `patch_truncate_fp16@3.0.0`。|
|17|0|证据不足|—|所审视觉塔无转置卷积读者。保留 1214 实装差异核对。 需求属性为计算几何参数错误。 `vision.spatial_padding` → `patch_asymmetric@3.0.0`。|
|18|1 · `norm.output_gain`|部分机理一致|部分机理一致|逐变体及部署查索引 需求属性为归一化计算错误。 `norm.output_gain` → `norm_output@2.0.0`。|
|19|1 · `lm_head.accumulation_precision`|部分机理一致|原机理一致|同一组 BF16 部分积和相同精度下正逆差异支持顺序敏感，汇聚读取逆序结果。与原 GEMM 的差异另含分段影响。 需求属性为归约与分区错误。 `lm_head.accumulation_precision` → `reverse_bf16@3.0.0`（另涉中间精度与溢出）。|
|20|2 · `projection.input_buffer_swap`、`vision.image_previous`|原机理一致|原机理一致|文本与图像变体分别核实，按库行仅计一次。 需求属性为输入来源错误。 `projection.input_buffer_swap` → `adjacent_row_overwrite@2.0.0`（另涉索引与映射错误）。 `vision.image_previous` → `image_previous@1.0.0`（另涉索引与映射错误）。 `projection.input_buffer_swap` 2.0.0 在 vprod84, vprod99, vprod101, vprod106c, vprod107, vprod109, vprod107d, vprod109d 的实测范围内为原机理一致。 [`vision.image_previous` 1.0.0](vdpi58b-cycles.json) 在该选点为原机理一致，读者为 `vision.blocks.0.norm1`。|
|21|1 · `weight.scale_corruption`|原机理一致|原机理一致|逐变体及部署查索引 需求属性为尺度损坏与传递错误。 `weight.scale_corruption` → `weight_scale_peak@2.0.0`。 `weight.scale_corruption` 2.0.0 在 vprod90, vprod91, vprod133, vprod133s, vprod136, vprod136s 的实测范围内为原机理一致。|
|22|1 · `rope.position_row_swap`|原机理一致|原机理一致|逐变体及部署查索引 需求属性为索引与映射错误。 `rope.position_row_swap` → `previous_position@2.0.0`。|
|23|1 · `projection.nonfinite`|效果代理|效果代理|非有限输出传播代理，乘加内部的 FP16 溢出未证。 需求属性为中间精度与溢出。 `projection.nonfinite` → `output_inf@3.2.0`。共享专家归约结果异常传入加法，内部溢出未证。|
|24|1 · `sampling.noise_bias`|原机理一致|原机理一致|指数除数扰动与 Qwen4 计数复用分列，贪心行不计。 需求属性为采样随机性错误。 `sampling.noise_bias` → `exponential_noise@3.1.0`。改变真实概率除法的指数噪声除数。|
|25|0|证据不足|—|按决定不支持独立通信故障工具，不设替代入口。 需求属性为通信数据错误。|
|26|1 · `attention.destination_misdirect`|部分机理一致|部分机理一致|已核私有残差的实际首读，内核目的地址写错未证。 需求属性为写入目的错误。 `attention.destination_misdirect` → `attention_residual@3.0.0`。|
|27|0|证据不足|—|复用第 15 行的别名问题，按实际存储关系复核。 需求属性为存储别名错误。|
|28|1 · `attention.denominator_proxy`|部分机理一致|部分机理一致|首组键的有效质量仅额外计一次，分子不变。与重复含 sink 的状态分开。 需求属性为归约与分区错误。 `attention.denominator_proxy` → `first_key_mass@3.0.0`。|
|29|0|证据不足|—|专属 310P 条件，超出本次 A2/A3 范围。 需求属性为配置和制品错误。|
|30|2 · `norm.variance_over`、`norm.variance_under`|效果代理|部分机理一致|实测改二阶矩后保留 epsilon 并重算。早期固定增益描述不能证明同一方差根因。 需求属性为归一化计算错误。 `norm.variance_over` → `variance_over@2.0.0`。 `norm.variance_under` → `variance_under@2.0.0`。|
|31|1 · `quant.scale_transfer_corruption`|原机理一致|效果代理|只改变下游消费的激活乘数。码值未重量化，对原错误重量化要求保留效果代理。 需求属性为尺度损坏与传递错误。 `quant.scale_transfer_corruption` → `activation_multiplier@2.0.0`。 `quant.scale_transfer_corruption` 2.0.0 在 vprod84, vprod99, vprod101, vprod106c, vprod107, vprod109, vprod107d 的实测范围内为效果代理。|
|32|1 · `vision.input_quant`|证据不足|—|逐变体及部署查索引 需求属性为操作数精度损失。 `vision.input_quant` → `patch_input_e4m3fn@3.0.0`（另涉数值编码与重量化）。 [`vision.input_quant` 3.0.0](vdpi58b-cycles.json) 在该选点为原机理一致，读者为 `vision.blocks.0.norm1`。|
|33|0|证据不足|—|所审六键均为 FLASH_DECODE=0，核内分区与实际 launch 尚缺对应证据。 需求属性为归约与分区错误。|
|34|0|证据不足|—|缺少真实加数、转窄阶段与指定融合构建对照。 需求属性为中间精度与溢出。|
|35|0|证据不足|—|需同一数学输入、读者、掩码及形状对照，独立于第 28 行。 需求属性为归约与分区错误。|
|36|0|证据不足|—|BIOS 配置，保留现场信息核验。 需求属性为配置和制品错误。|
|37|1 · `quant.rounding_bias`|原机理一致|部分机理一致|安装版固定原尺度，最近舍入改 floor。负数时与 trunc 不等价，不能继承原路径全符合结论。 需求属性为数值编码与重量化。 `quant.rounding_bias` → `fixed_scale_floor@2.0.0`。 `quant.rounding_bias` 2.0.0 在 vprod84, vprod99, vprod101, vprod106c, vprod107, vprod109 的实测范围内为部分机理一致。 [vprod127](vprod127-numeric.json) 的 `quant.rounding_bias` 独立测量中两码均在内部且降低一码 7566 个，其中负值可区分向下和向零 3966 个，固定尺度，实收与 CPU 复算有 0 个差异。 [vprod127s](vprod127s-numeric.json) 的 `quant.rounding_bias` 独立测量中两码均在内部且降低一码 24068 个，其中负值可区分向下和向零 4204 个，固定尺度，实收与 CPU 复算有 0 个差异。 [vprod127r](vprod127r-numeric.json) 的 `quant.rounding_bias` 独立测量中两码均在内部且降低一码 23784 个，其中负值可区分向下和向零 4172 个，固定尺度，实收与 CPU 复算有 0 个差异。|
|38|1 · `comm.allreduce_quant.entry`|部分机理一致|—|通信入口本秩 /127 往返后由 BF16 SUM 消费。实际 Native 符号与线上传输格式另证。 需求属性为通信数据错误。 `comm.allreduce_quant.entry` → `local_int8_sum@3.0.0`（另涉数值编码与重量化、操作数精度损失）。 [`comm.allreduce_quant.entry` 3.0.0](vtp64-tp-entry.json) 在该选点为部分机理一致，读者为 `hc_post.x`。 [独立 TP2 取样](vtp66m-scale-test.json) 共 24 步，0 步可排除共用最大尺度，24 步峰值相同。[通信对照](vtp66m-hccl-review.json) 只核每代首次业务 BF16 SUM，未确认实际符号或 INT8 传输，未计入双入口通过数。|
|39|1 · `matmul.accumulation_range`|证据不足|部分机理一致|四层小样 wo_b 的完整 K 投影及后继读取有实证，缺硬件累加器内部越界证据。 需求属性为中间精度与溢出。 `matmul.accumulation_range` → `full_k_cancellation@3.0.0`。|
|40|1 · `kv.misdirect.in_block`|部分机理一致|部分机理一致|vk15 的联合两槽交换仅限旧对照。按联合物理写址另证，不能推定独立 V。 需求属性为写入目的错误。 `kv.misdirect.in_block` → `misdirect_kv@3.1.0`（另涉索引与映射错误）。联合 KV 物理写错址，保留受控旧值。 `kv.misdirect.previous_seed` → `swap_joint_kv@2.1.0`（另涉索引与映射错误）。联合 KV 双槽交换，不能证明独立 K 错址。 [第 3.1.0 版](vprod117-review.json) 的联合 KV 写址判为原机理一致，实际读者为 `npu_sparse_flash_mla`，限单层。|
|41|1 · `kv.tail_corruption`|证据不足|部分机理一致|D032 独立尾列故障。SWA 实改联合 KV 末 32 列，MLA 读取后恢复，无法证明独立 V 损坏。 需求属性为存储内容损坏。 `kv.tail_corruption` → `tail_column@3.1.0`。已发布的联合 KV 尾列损坏，打分和聚合均可能受影响。|
