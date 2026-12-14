# DeepSeek V4.1 原库逐行核查

每行只列一项代表。结论空白表示未结案。开发证据和 A3 资格分别审查。
各项可重叠。黄区可执行仅指已经交付清单中的项目。

写入消费 26、原机理确认 0、效果代理 2、小样首 token 变化 3、恢复通过 26、黄区可执行 15、未结案 6


配置类 4、待黄区验证 12、未结论 6、限定范围实现 9、当前无法实现 1、效果代理 2、模型不适用 3、不支持 1、复用第 15 行 1、硬件不适用 1、复用第 28 行 1、原机理实现 0

|库行|原库故障|适用性|位置|方法|蓝区实测|黄区入口|A3 实测|结论|未完成原因|下一步|
|---|---|---|---|---|---|---|---|---|---|---|
|1|rope_scaling 配置错误|部署配置|位置编码配置|核对启动 rope_scaling 与模型配置，另建错误配置对照|配置审查|配置对照|无现场回执|配置类||核对启动 rope_scaling 与模型配置，另建错误配置对照|
|2|持久权重重量化或参数扰动|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|ds.row2.indexer_requant|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 2。候选入口 site17.py --row 2|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|3|SwiGLU/gate 数值精度分歧|独立 BF16 小样|language_model.model.layers.3.mlp.shared_experts.act_fn|ds.row3.shared_activation_precision|[开发位置通过，未迁入清单](local-trials/dcat-blue-1214-v41-routing-r3.json)|未交付|无现场回执||量化小样的共享专家融合输出在两个 rank 都为零，BF16 试验独立计入|在非零的真实量化权重上检查 SwiGLU 码值和 down_proj 输入|
|4|离线量化校准数据分布不匹配|部署配置|校准数据和生成的量化参数|在制品构建阶段对照校准集与量化参数清单|配置审查|配置对照|无现场回执|配置类||在制品构建阶段对照校准集与量化参数清单|
|5|所需 RoPE 形态缺失|架构选型|位置编码能力|对照实际旋转算子的 NeoX 与 interleave 模式，核实选型|配置审查|配置对照|无现场回执|配置类||对照实际旋转算子的 NeoX 与 interleave 模式，核实选型|
|6|cos/sin 读取错误行|四层量化小样 TP2/EP2，最大上下文 8192|language_model.model.layers.0.self_attn.kv_norm|4095 位置保留，4096 和 4097 改读 cos/sin 第 0 和 1 行|[双 rank 旋转、实际散写与 MLA 读取通过](dcat-blue-1214-v41-dsrope-r2-review.json)|未交付|无现场回执|限定范围实现|真实部署尚待验证|独立验证现场分派、分片和恢复|
|7|MLP 部分 token 行贡献丢失|小样 TP2/EP2|language_model.model.layers.0.mlp|b3.row7.mlp_contribution_loss|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 7。候选入口 site17.py --row 7|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|8|有效激活行被 padding/零行替换|本次 TP2、PCP1，未部署 CP 恢复组|hidden_restore_idx|在 CP 恢复点保留有效行、padding 和请求归属|[配置核对及恢复分支源码审查](boundary17.md)|仅核对 PCP 启用条件|无现场回执|当前无法实现|PCP2 与 TP2 至少需 4 个 Worker，现部署不生成恢复索引|独立 PCP 配置核对有效行、padding 和重排读者|
|9|重量化饱和|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|b3.row9.quant_saturation|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 9。候选入口 site17.py --row 9|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|10|批共享 scale 导致分辨率拥挤|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|b3.row10.scale_overestimate|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 10。候选入口 site17.py --row 10|无现场回执|效果代理|尺度偏大，未证明跨请求共享|同一 B8 的请求、异常值、共享尺度和逐行读回|
|11|激活重量化错误|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|b3.row11.activation_requant|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 11。候选入口 site17.py --row 11|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|12|token词表映射坍塌，量化误差导致logits分布异常，lm_head被错误量化导致 Token 映射重叠|小样 TP2/EP2|language_model.lm_head|b3.row12.vocabulary_collapse|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 12。候选入口 site17.py --row 12|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|13|router 量化噪声改变路由|非哈希 MoE 小样|language_model.model.layers.3.mlp.gate|ds.row13.router_quant_noise|[量化小样双 rank 读取、选路、dispatch、恢复通过](dcat-blue-1214-v41-dsfield-r1-review.json)|未交付。候选入口 site17.py --row 13|无现场回执|限定范围实现|仅确认非哈希路由输入改写与消费，真实专家分布待核|A3 核对实际选路、派发和专家分片|
|14|旋转后 K cache 精度损失|四层量化小样 TP2/EP2|language_model.model.layers.0.self_attn.swa_cache_layer|旋转后 SWA 联合 KV 末 64 维量化|[双 rank 私有输入实测，原缓冲未变](dcat-blue-1214-v41-dsfield-r1-review.json)|未交付。候选入口 site17.py --row 14|无现场回执|限定范围实现|真实部署尚待验证|现场核对真实消费和恢复|
|15|ND 别名写入丢失|四层量化小样 TP2/EP2，最大上下文 8192|language_model.model.layers.0.self_attn.kv_norm|联合 KV 旋转写入独立副本，原别名未更新，散写与 MLA 使用旧值|[双 rank 旋转、实际散写与 MLA 读取通过](dcat-blue-1214-v41-dsrope-r2-review.json)|未交付|无现场回执|限定范围实现|真实部署尚待验证|独立验证现场分派、分片和恢复|
|16|卷积计算精度降低|仅限已核对的视觉塔卷积机理|DeepseekV41PatchEmbed.proj|核对上游 patch 展平和 Linear 的真实调用|[CPU 图片预处理与投影，未做视觉 NPU 注入](vision-cpu.json)|未交付|无现场回执|模型不适用|PatchEmbed 将图片块展平后用 Linear，未调用卷积，不适用于原卷积故障|若现场有独立卷积实现，按真实算子重新核对|
|17|卷积空间 padding 错误|仅限已核对的视觉塔卷积机理|DeepseekV41PatchEmbed.proj|核对上游 patch 展平和 Linear 的真实调用|[CPU 图片预处理与投影，未做视觉 NPU 注入](vision-cpu.json)|未交付|无现场回执|模型不适用|PatchEmbed 将图片块展平后用 Linear，未调用卷积，不适用于原卷积故障|若现场有独立卷积实现，按真实算子重新核对|
|18|API 数值缩放错误|小样 TP2/EP2|language_model.model.layers.0.input_layernorm|b3.row18.norm_output|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 18。候选入口 site17.py --row 18|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|19|矩阵乘累加精度或顺序错误|小样 TP2/EP2|language_model.lm_head|b3.row19.accumulation_precision|[写入、消费、恢复通过。首 token 变化](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 19。候选入口 site17.py --row 19|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|20|输入缓冲区错用；历史也列视觉操作数精度变体|四层量化小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|索引投影实际 QMM 输入末行替换为前一行|[双 rank 私有输入实测，原缓冲未变](dcat-blue-1214-v41-dsfield-r1-review.json)|未交付。候选入口 site17.py --row 20|无现场回执|限定范围实现|真实部署尚待验证|现场核对真实消费和恢复|
|21|权重 scale 持久损坏|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|ds.row21.indexer_scale|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 21。候选入口 site17.py --row 21|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|22|位置编码读取错误行|量化 TP2/EP2 小样，64 token 联合 KV 旋转|language_model.model.layers.0.self_attn.kv_norm|第 63 位置旋转错读第 62 行，其他位置不变|[双 rank 旋转、实际散写与 MLA 读取通过](dcat-blue-1214-v41-dsrow-r1-review.json)|未交付|无现场回执|限定范围实现|真实部署尚待验证|按现场实际消费者确认，保留 BF16 Q 路径独立记录|
|23|矩阵乘内部溢出导致非有限输出|小样 TP2/EP2|language_model.model.layers.3.mlp.shared_experts.down_proj|b3.row23.nonfinite_projection|[写入、消费、恢复通过。首 token 变化](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 23。候选入口 site17.py --row 23|无现场回执|效果代理|投影输出非有限，未证明内部累加溢出|在投影输出处验证非有限值传播，区别于内部溢出|
|24|采样指数噪声偏差|小样 TP2/EP2|@random_sample|b3.row24.sampling_noise_bias|[写入、消费、恢复通过。首 token 变化](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 24。候选入口 site17.py --row 24|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|25|独立 HCCL 故障工具的通信问题|独立外部工具|独立通信通道|不提供替代机制|未执行|不提供|无现场回执|不支持|负责人决定不支持独立 HCCL 故障工具|保留原库记录，不复用第 38 行|
|26|attention 输出写到错误目的区|量化 TP2/EP2 小样，投影层私有目的区|language_model.model.layers.0|实际注意力投影输出改写至私有残差，由 npu_hc_post 消费|[双 rank 投影输出重定向，mHC 读取](dcat-blue-1214-v41-dsdest-r1-review.json)|未交付|无现场回执||投影层目的地址改变，未验证 FIA 内核内部错误|确认原生 FIA 输出地址与历史错误的关系|
|27|与第15行相同的 ND alias 问题|同一机理|共享 base 的别名关系|沿用第 15 行别名验证，引用同一原件|尚无闭环证据|随对应行|无现场回执|复用第 15 行|随对应行验收|沿用第 15 行别名验证，引用同一原件|
|28|attention softmax 分母重放错误|量化 TP2/EP2 小样，首个因果位置|language_model.model.layers.0.self_attn|首位置保留真实 sink 和分子，分母重复一次有效键贡献|[首位置分母重复，逆旋转实际读取](dcat-blue-1214-v41-dsmass-r3-review.json)|未交付|无现场回执|限定范围实现|局部参考与原输出逐位相符，未改动内核内部|现场核对有效行、sink、归一化和消费者|
|29|特定硬件条件下的缺陷|限 310P|特定硬件的算子状态|核对 310P 专有硬件分支|[A2 非 310P](../fault-contracts-41.json)|核对目标硬件|无现场回执|硬件不适用|蓝区实测硬件为 A2，目标专有分支不适用|核对 310P 专有硬件分支|
|30|归一化方差计算错误|小样 TP2/EP2|language_model.model.layers.0.input_layernorm|b3.row30.norm_variance_under|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 30。候选入口 site17.py --row 30|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|31|重量化路径或 scale 传递错误|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|b3.row31.scale_transfer_corruption|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 31。候选入口 site17.py --row 31|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|32|卷积输入/计算精度错误|仅限已核对的视觉塔卷积机理|DeepseekV41PatchEmbed.proj|核对上游 patch 展平和 Linear 的真实调用|[CPU 图片预处理与投影，未做视觉 NPU 注入](vision-cpu.json)|未交付|无现场回执|模型不适用|PatchEmbed 将图片块展平后用 Linear，未调用卷积，不适用于原卷积故障|若现场有独立卷积实现，按真实算子重新核对|
|33|paged decode 累加故障|需核实|paged attention 累加路径|实际分页 decode，核实 launch、内核 ABI、布局及有效块|[尚无闭环证据](v41-scope17.md)|未交付|无现场回执||Source105 的真实 Worker 单点有效果和恢复，不能外推到当前镜像、形状和完整层集|实际分页 decode，核实 launch、内核 ABI、布局及有效块|
|34|图融合相关错误的有限精度代理|需核实|原图融合的计算语义|用原始形状和融合开关做差分，单列代理偏差|[尚无闭环证据](v41-scope17.md)|未交付|无现场回执||eager 关闭图编译。未排除底层显式融合|用原始形状和融合开关做差分，单列代理偏差|
|35|分母重放相关的错误输出|同一机理|内部 attention 分母状态|引用第 28 行分母路径的验证结果|尚无闭环证据|随对应行|无现场回执|复用第 28 行|随对应行验收|引用第 28 行分母路径的验证结果|
|36|BIOS 配置问题|部署配置|系统硬件配置|按部署记录核对 BIOS，不修改硬件设置|配置审查|配置对照|无现场回执|配置类||按部署记录核对 BIOS，不修改硬件设置|
|37|量化舍入偏差|四层量化小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|同尺度改向下舍入，不等同于历史负数截零|[双 rank 私有输入实测，原缓冲未变](dcat-blue-1214-v41-dsfield-r1-review.json)|r3 仅提供旧复合变体。候选入口 site17.py --row 37|无现场回执|限定范围实现|真实部署尚待验证|现场核对真实消费和恢复|
|38|TP 通信量化误差|小样 TP2/EP2|@tp.all_reduce|b3.row38.communication_quant.entry|[写入、消费、恢复通过。首 token 不变](dcat-blue-1214-v41-dsfield-r1-review.json)|yellow-kit-v41-r3 清单 38。候选入口 site17.py --row 38|无现场回执|待黄区验证|TP 入口已验证，B.3 为 INT2，原库要求 INT8。缺原精度库与 HCCL 调用实测|核对 TP 组与实际通信读者，Native 需动态库和 SHA|
|39|矩阵乘累加范围异常|需核实|内部累加范围|核对内部累加上限和实际乘加分段|[尚无闭环证据](v41-scope17.md)|未交付|无现场回执||选累加范围异常，输出非有限不证明内部溢出|核对内部累加上限和实际乘加分段|
|40|KV 更新写入错误槽位|四层量化小样 TP2/EP2|language_model.model.layers.0.self_attn.swa_cache_layer|私有页内交换 62 和 63 槽|[双 rank 私有输入实测，原缓冲未变](dcat-blue-1214-v41-dsfield-r1-review.json)|未交付。候选入口 site17.py --row 40|无现场回执|限定范围实现|真实部署尚待验证|现场核对真实消费和恢复|
|41|KV 缓存尾列扰动（D032）|四层量化小样 TP2/EP2|language_model.model.layers.0.self_attn.swa_cache_layer|私有 SWA 联合 KV 末列清零|[双 rank 私有输入实测，原缓冲未变](boundary17.md)|未交付。候选入口 site17.py --row 41|无现场回执||历史 K/V 末列与输入替换的对应关系待核|分别核对原文的 K 末列、V 末列与输入替换语义，禁止按相同编号推定对应|

## 分项核查

已证实写入和消费 26 行。推理影响单列。相同文字不代表概率逐位相同。

|库行|注入能力|机理符合程度|推理影响|恢复|
|---|---|---|---|---|
|1|无独立试验|配置类|无独立结果|无独立结果|
|2|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|3|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|4|无独立试验|配置类|无独立结果|无独立结果|
|5|无独立试验|配置类|无独立结果|无独立结果|
|6|双 rank 写入、消费通过|4095 位置保留，4096 和 4097 改读 cos/sin 第 0 和 1 行|小样首 token 未变化|请求内临时计算，解除和空闲审计通过，首 token 恢复|
|7|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|8|待证|未验证|未验证|未验证|
|9|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|10|小样写入、消费通过|代理，未证实多请求共享尺度|小样首 token 不变|小样撤销、输出恢复|
|11|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|12|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|13|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|14|双 rank 写入、消费通过|旋转后 SWA 联合 KV 末 64 维量化|小样首 token 未变化|原缓冲保持，解除和空闲审计通过，首 token 恢复|
|15|双 rank 写入、消费通过|联合 KV 旋转写入独立副本，原别名未更新，散写与 MLA 使用旧值|小样首 token 未变化|请求内临时计算，解除和空闲审计通过，首 token 恢复|
|16|待证|卷积机理不适用，线性投影未计入|未验证|未验证|
|17|待证|卷积机理不适用，线性投影未计入|未验证|未验证|
|18|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|19|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 变化|小样撤销、输出恢复|
|20|双 rank 写入、消费通过|索引投影实际 QMM 输入末行替换为前一行|小样首 token 未变化|原缓冲保持，解除和空闲审计通过，首 token 恢复|
|21|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|22|双 rank 写入、消费通过|第 63 位置旋转错读第 62 行，其他位置不变|小样首 token 未变化|请求内临时计算，解除和空闲审计通过，首 token 恢复|
|23|小样写入、消费通过|代理，未证实乘加内部溢出|小样首 token 变化|小样撤销、输出恢复|
|24|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 变化|小样撤销、输出恢复|
|25|未执行|负责人决定不支持|无|无|
|26|双 rank 写入、消费通过|实际注意力投影输出改写至私有残差，由 npu_hc_post 消费|小样首 token 未变化|原缓冲保持，解除和空闲审计通过，首 token 恢复|
|27|无独立试验|复用第 15 行|无独立结果|无独立结果|
|28|双 rank 写入、消费通过|首位置保留真实 sink 和分子，分母重复一次有效键贡献|小样首 token 未变化|请求内临时计算，解除和空闲审计通过，首 token 恢复|
|29|无独立试验|硬件不适用|无独立结果|无独立结果|
|30|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|31|小样写入、消费通过|仅验证小样所列位置和方法|小样首 token 不变|小样撤销、输出恢复|
|32|待证|卷积机理不适用，线性投影未计入|未验证|未验证|
|33|待证|未验证|未验证|未验证|
|34|待证|未验证|未验证|未验证|
|35|无独立试验|复用第 28 行|无独立结果|无独立结果|
|36|无独立试验|配置类|无独立结果|无独立结果|
|37|双 rank 写入、消费通过|同尺度改向下舍入，不等同于历史负数截零|小样首 token 未变化|原缓冲保持，解除和空闲审计通过，首 token 恢复|
|38|小样写入、消费通过|TP 入口量化，Native 待验|小样首 token 不变|小样撤销、输出恢复|
|39|待证|未验证|未验证|未验证|
|40|双 rank 写入、消费通过|私有页内交换 62 和 63 槽|小样首 token 未变化|原缓冲保持，解除和空闲审计通过，首 token 恢复|
|41|双 rank 写入、消费通过|私有 SWA 联合 KV 末列清零|小样首 token 未变化|原缓冲保持，解除和空闲审计通过，首 token 恢复|
