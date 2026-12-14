# DeepSeek V4.1 原库逐行核查

每行只列一项代表。结论空白表示未结案。开发证据和 A3 资格分别审查。

配置类 4、待黄区验证 13、未结论 19、效果代理 2、复用第 15 行 1、硬件不适用 1、复用第 28 行 1、原机理实现 0、限定范围实现 0

|库行|原库故障|适用性|位置|方法|蓝区实测|黄区入口|A3 实测|结论|未完成原因|下一步|
|---|---|---|---|---|---|---|---|---|---|---|
|1|rope_scaling 配置错误|部署配置|位置编码配置|核对启动 rope_scaling 与模型配置，另建错误配置对照|配置审查|配置对照|无现场回执|配置类||核对启动 rope_scaling 与模型配置，另建错误配置对照|
|2|持久权重重量化或参数扰动|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|ds.row2.indexer_requant|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 2|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|3|SwiGLU/gate 数值精度分歧|独立 BF16 小样|language_model.model.layers.3.mlp.shared_experts.act_fn|ds.row3.shared_activation_precision|[开发位置通过，未迁入清单](local-trials/dcat-blue-1214-v41-routing-r3.json)|未交付|无现场回执||尚缺完整量化部署和现场解析规则|找到门控乘法输入，核对共享专家与激活算子消费者|
|4|离线量化校准数据分布不匹配|部署配置|校准数据和生成的量化参数|在制品构建阶段对照校准集与量化参数清单|配置审查|配置对照|无现场回执|配置类||在制品构建阶段对照校准集与量化参数清单|
|5|所需 RoPE 形态缺失|架构选型|位置编码能力|对照实际旋转算子的 NeoX 与 interleave 模式，核实选型|配置审查|配置对照|无现场回执|配置类||对照实际旋转算子的 NeoX 与 interleave 模式，核实选型|
|6|cos/sin 读取错误行|需核实|旋转位置索引和对应 cos/sin 行|长请求对照 4095、4096、4097 的表行与旋转输出，排除普通错行|尚无闭环证据|未交付|无现场回执||选错 cos/sin 行更接近错误读取，clip 只覆盖边界位置|长请求对照 4095、4096、4097 的表行与旋转输出，排除普通错行|
|7|MLP 部分 token 行贡献丢失|小样 TP2/EP2|language_model.model.layers.0.mlp|b3.row7.mlp_contribution_loss|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 7|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|8|有效激活行被 padding/零行替换|需核实|有效行与 padding 的映射|在 CP 恢复点保留有效行、padding 和请求归属|尚无闭环证据|未交付|无现场回执||公共 8 已有 C2/C3 路径，须另证 CP 有效行与 padding、combine 归属及真实消费者|在 CP 恢复点保留有效行、padding 和请求归属|
|9|重量化饱和|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|b3.row9.quant_saturation|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 9|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|10|批共享 scale 导致分辨率拥挤|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|b3.row10.scale_overestimate|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 10|无现场回执|效果代理|尺度偏大，未证明跨请求共享|同一 B8 的请求、异常值、共享尺度和逐行读回|
|11|激活重量化错误|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|b3.row11.activation_requant|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 11|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|12|token词表映射坍塌，量化误差导致logits分布异常，lm_head被错误量化导致 Token 映射重叠|小样 TP2/EP2|language_model.lm_head|b3.row12.vocabulary_collapse|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 12|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|13|router 量化噪声改变路由|非哈希 MoE 小样|language_model.model.layers.3.mlp.gate|ds.row13.router_quant_noise|[开发位置通过，未迁入清单](local-trials/dcat-blue-1214-v41-routing-r2.json)|未交付|无现场回执||尚缺完整量化部署和现场解析规则|关联非哈希路由分数、选择 ID 和 dispatch 输入|
|14|旋转后 K cache 精度损失|需核实|新写入 K 槽位和 scale|关联旋转后 K 和真实 cache 写入、后续读|尚无闭环证据|未交付|无现场回执||在旋转后的 K 写入位置逐 token 量化，避免混入旋转前饱和|关联旋转后 K 和真实 cache 写入、后续读|
|15|ND 别名写入丢失|需核实|共享存储的别名与私有副本|记录别名偏移和生命周期，证明写入未到达读者|尚无闭环证据|未交付|无现场回执||保留别名关系对照并检查真实写回丢失|记录别名偏移和生命周期，证明写入未到达读者|
|16|卷积计算精度降低|需核实|卷积输入、权重和计算精度|真实图片，核对卷积累加精度与结果消费|尚无闭环证据|未交付|无现场回执||当前文本窗口没有执行视觉塔，需图片及实际权重|真实图片，核对卷积累加精度与结果消费|
|17|卷积空间 padding 错误|需核实|卷积输入的空间边界|真实图片，对照空间边界和 padding 读者|尚无闭环证据|未交付|无现场回执||当前文本窗口没有执行视觉塔，需图片及实际权重|真实图片，对照空间边界和 padding 读者|
|18|API 数值缩放错误|小样 TP2/EP2|language_model.model.layers.0.input_layernorm|b3.row18.norm_output|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 18|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|19|矩阵乘累加精度或顺序错误|小样 TP2/EP2|language_model.lm_head|b3.row19.accumulation_precision|[写入、消费、恢复通过。首 token 变化](increment/v41.json)|yellow-kit-v41-r3 清单 19|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|20|输入缓冲区错用；历史也列视觉操作数精度变体|需核实|算子实际输入存储|在实际读取前替换输入内容，读后逐字节恢复|尚无闭环证据|未交付|无现场回执||选输入缓冲区替换，视觉精度是另一边界|在实际读取前替换输入内容，读后逐字节恢复|
|21|权重 scale 持久损坏|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|ds.row21.indexer_scale|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 21|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|22|位置编码读取错误行|独立 BF16 小样|first_attn.rotary.query|ds.row22.rotary_q_previous|[开发位置通过，未迁入清单](local-trials/dcat-blue-1214-v41-routing-r3.json)|未交付|无现场回执||尚缺完整量化部署和现场解析规则|同一查询位置改读前一行旋转表，记录实际旋转输出|
|23|矩阵乘内部溢出导致非有限输出|小样 TP2/EP2|language_model.model.layers.3.mlp.shared_experts.down_proj|b3.row23.nonfinite_projection|[写入、消费、恢复通过。首 token 变化](increment/v41.json)|yellow-kit-v41-r3 清单 23|无现场回执|效果代理|投影输出非有限，未证明内部累加溢出|在投影输出处验证非有限值传播，区别于内部溢出|
|24|采样指数噪声偏差|小样 TP2/EP2|@random_sample|b3.row24.sampling_noise_bias|[写入、消费、恢复通过。首 token 变化](increment/v41.json)|yellow-kit-v41-r3 清单 24|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|25|独立 HCCL 故障工具的通信问题|需核实|集合通信缓冲和通信组|核对独立 HCCL 工具入口及通信组，不能套用第 38 行|尚无闭环证据|未交付|无现场回执||独立工具接口和可读缓冲证据未到|核对独立 HCCL 工具入口及通信组，不能套用第 38 行|
|26|attention 输出写到错误目的区|需核实|FIA 输出与实际 residual 目的区|核对实际 attention 输出与残差目的区|尚无闭环证据|未交付|无现场回执||选择 FIA 目的区，需追踪真实消费|核对实际 attention 输出与残差目的区|
|27|与第15行相同的 ND alias 问题|同一机理|共享 base 的别名关系|沿用第 15 行别名验证，引用同一原件|尚无闭环证据|随对应行|无现场回执|复用第 15 行|随对应行验收|沿用第 15 行别名验证，引用同一原件|
|28|attention softmax 分母重放错误|需核实|内部归一化分母状态|核对 softmax 内部归一化分母及重放位置|尚无闭环证据|未交付|无现场回执||直接重复 softmax 分母贡献比缩放输出更贴近原故障|核对 softmax 内部归一化分母及重放位置|
|29|特定硬件条件下的缺陷|限 310P|特定硬件的算子状态|核对 310P 专有硬件分支|[A2 非 310P](../fault-contracts-41.json)|核对目标硬件|无现场回执|硬件不适用|蓝区实测硬件为 A2，目标专有分支不适用|核对 310P 专有硬件分支|
|30|归一化方差计算错误|小样 TP2/EP2|language_model.model.layers.0.input_layernorm|b3.row30.norm_variance_under|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 30|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|31|重量化路径或 scale 传递错误|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|b3.row31.scale_transfer_corruption|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 31|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|32|卷积输入/计算精度错误|需核实|卷积输入与计算操作数|真实图片，核对卷积操作数精度和消费者|尚无闭环证据|未交付|无现场回执||当前文本窗口没有执行视觉塔，需图片及实际权重|真实图片，核对卷积操作数精度和消费者|
|33|paged decode 累加故障|需核实|paged attention 累加路径|实际分页 decode，核实 launch、内核 ABI、布局及有效块|尚无闭环证据|未交付|无现场回执||Source105 的真实 Worker 单点有效果和恢复，不能外推到当前镜像、形状和完整层集|实际分页 decode，核实 launch、内核 ABI、布局及有效块|
|34|图融合相关错误的有限精度代理|需核实|原图融合的计算语义|用原始形状和融合开关做差分，单列代理偏差|尚无闭环证据|未交付|无现场回执||历史 split-K 精度代理不能证明特定 shape 的 matmul 加法融合路径，需同形状融合开关对照|用原始形状和融合开关做差分，单列代理偏差|
|35|分母重放相关的错误输出|同一机理|内部 attention 分母状态|引用第 28 行分母路径的验证结果|尚无闭环证据|随对应行|无现场回执|复用第 28 行|随对应行验收|引用第 28 行分母路径的验证结果|
|36|BIOS 配置问题|部署配置|系统硬件配置|按部署记录核对 BIOS，不修改硬件设置|配置审查|配置对照|无现场回执|配置类||按部署记录核对 BIOS，不修改硬件设置|
|37|量化舍入偏差|小样 TP2/EP2|language_model.model.layers.1.self_attn.indexer.wq_b|b3.row37.rounding_bias|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 37|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|38|TP 通信量化误差|小样 TP2/EP2|@tp.all_reduce|b3.row38.communication_quant.entry|[写入、消费、恢复通过。首 token 不变](increment/v41.json)|yellow-kit-v41-r3 清单 38|无现场回执|待黄区验证|尚缺真实权重、A3 分支和八 Worker 实测|在真实实例重选位，核对归属、消费及恢复|
|39|矩阵乘累加范围异常|需核实|内部累加范围|核对内部累加上限和实际乘加分段|尚无闭环证据|未交付|无现场回执||选累加范围异常，输出非有限不证明内部溢出|核对内部累加上限和实际乘加分段|
|40|KV 更新写入错误槽位|需核实|请求所属 K cache 槽位|核对原槽、错槽、真实后续读取和双槽恢复|尚无闭环证据|未交付|无现场回执||块内错槽能隔离错误写入，跨块另验映射|核对原槽、错槽、真实后续读取和双槽恢复|
|41|KV 缓存尾列扰动（D032）|需核实|原位置待核|补齐原始错误与当前 K 缓存尾列实现的对应证据，不套用第 20 行|尚无闭环证据|未交付|无现场回执||历史映射已撤销，尚缺原文对应关系|补齐原始错误与当前 K 缓存尾列实现的对应证据，不套用第 20 行|
