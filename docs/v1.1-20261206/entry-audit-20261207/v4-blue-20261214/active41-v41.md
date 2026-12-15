# DeepSeek V4.1 逐项机理与实测证据

写入与消费 | 原机理一致 | 部分机理一致 | 效果代理 | 证据不足 | 小样首 token 变化 | 恢复通过 | 已发黄区包可执行 | 开发未结案
---|---|---|---|---|---|---|---|---
26 | 11 | 11 | 3 | 16 | 3 | 26 | 25 | 10

机理按原库约束中的对象、时点、消费者与破坏关系审查。四档合计 41 行，未独立注入项也归入证据不足。部署范围、效果与恢复另计。历史环境、版本和完整根因同时复现的记录为 0。

已发包按既有验证标签计数，新候选见[目标镜像检查](review18/targets.md)。完整原文、SHA、逐 rank 计数和恢复状态见[同名 JSON](active41-v41.json)。
小样只比首 token，完整回答未评估。第 3 行的 BF16 回执与量化对照分开。

## 四维审查

|行|原始要求|注入能力|机理符合性|验证范围|推理效果|恢复|
|---|---|---|---|---|---|---|
|1|rope_scaling 配置错误|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|2|持久权重重量化或参数扰动|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|3|SwiGLU/gate 数值精度分歧|已验证|部分机理一致|A2 独立 BF16小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|4|离线量化校准数据分布不匹配|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|5|所需 RoPE 形态缺失|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|6|cos/sin 读取错误行|已验证|部分机理一致|A2 量化小样 TP2/EP2 4098 token|内部偏差，首 token 未变，未评完整回答|通过|
|7|未合并的专家贡献丢失与 MLP 输出行丢失|已验证|部分机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|8|有效激活行被 padding/零行替换|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|9|重量化饱和|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|10|离群值撑大尺度，挤压正常值的量化分辨率。单请求也可发生|已验证|效果代理|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|11|激活重量化错误|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|12|错误量化造成词表映射坍塌|已验证|部分机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|13|router 量化噪声改变路由|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答，专家 ID 改变|通过|
|14|旋转后 K cache 精度损失|已验证|部分机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|15|ND 别名写入丢失|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|16|卷积计算精度降低|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|17|空间 padding 错误，历史转置卷积输出高减二|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|18|API 数值缩放错误|已验证|部分机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|19|矩阵乘累加精度或顺序错误|已验证|部分机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 改变，未评完整回答|通过|
|20|输入缓冲区错用；历史也列视觉操作数精度变体|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|21|权重 scale 持久损坏|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|22|位置编码读取错误行|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|23|矩阵乘内部溢出导致非有限输出|已验证|效果代理|A2 量化小样 TP2/EP2|内部偏差，首 token 改变，未评完整回答，投影输出 Inf|通过|
|24|采样指数噪声偏差|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 改变，未评完整回答|通过|
|25|独立 HCCL 故障工具的通信问题|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|26|attention 输出写到错误目的区|已验证|部分机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|27|与第15行相同的 ND alias 问题|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|28|attention softmax 分母重放错误|已验证|部分机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|29|特定硬件条件下的缺陷|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|30|归一化方差计算错误|已验证|效果代理|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|31|重量化路径或 scale 传递错误|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|32|卷积输入/计算精度错误|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|33|paged decode 累加故障|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|34|指定形状的矩乘加法融合精度分歧|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|35|注意力输入形状改变 tiling 和并行粒度，影响浮点累加顺序|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|36|BIOS 配置问题|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|37|量化舍入偏差|已验证|原机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答，相同尺度下整数改变|通过|
|38|TP 通信量化误差|已验证|部分机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|39|矩阵乘累加范围异常|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|40|KV 更新写入错误槽位|已验证|部分机理一致|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|
|41|输入替换与 K/V 末列描述冲突|已验证|证据不足|A2 量化小样 TP2/EP2|内部偏差，首 token 未变，未评完整回答|通过|

## 实际干预与差异

|行|修改对象|修改时机|实际消费者|差异与边界|回执|
|---|---|---|---|---|---|
|1|无独立改写|未执行|未证实|核对启动 rope_scaling 与模型配置，另建错误配置对照|—|
|2|indexer.wq_b 的实际 INT8 参数重新量化|投影读前修改，清理时回填校验|npu_quant_matmul 权重输入|实测选中投影的参数扰动，不外推专家权重|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|3|独立 BF16 共享专家 SwiGLU 输出截尾数|门控乘法之后，down_proj 之前|down_proj.forward|时点从乘前移到乘后。量化对照未形成可证改写，严禁外推 W8A8|[双 rank](local-trials/dcat-blue-1214-v41-routing-r3.json) [量化对照](v41-row3-quantized-control17.json)|
|4|无独立改写|未执行|未证实|在制品构建阶段对照校准集与量化参数清单|—|
|5|无独立改写|未执行|未证实|对照实际旋转算子的 NeoX 与 interleave 模式，核实选型|—|
|6|cos/sin 在 4096、4097 回绕至 0、1|4098 个提示 token 的旋转读前，4095 不动|旋转、真实 SWA 散写和稀疏 MLA|证明越界位置错读，未造成缓存容量不足或钳至 4095|[双 rank](dcat-blue-1214-v41-dsrope-r2-review.json)|
|7|第 0 层 MLP 输出清零|合并后的输出进入超连接前|npu_hc_post|整块贡献丢失，缺单专家部分有效行容量证据|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|8|无独立改写|未执行|未证实|PCP2 与 TP2 至少需 4 个 Worker，现部署不生成恢复索引|—|
|9|激活 scale 除以 256 并按 INT8 饱和重编码|动态量化与矩乘之间|indexer.wq_b 的配对 QMM|饱和算术成立，不复现离群值来源|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|10|单请求的逐 token scale 放大 64 倍|实际 QMM 读前|indexer.wq_b 的 QMM|整数不变，属于第 31 行同类尺度传递错误。单请求也可发生挤压，但需要按新尺度重新量化并证明分辨率损失|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|11|原 scale 下放大激活值重新编码并钳位|动态量化后交付 QMM 时|indexer.wq_b 的 QMM|激活错误重量化成立|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|12|归属 rank 的 lm_head 词表行 10 至 12 置零|读取词表前，清理后原字节校验|aten::linear|多行碰撞由直接清零造成，未证明错误量化为根因|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|13|非哈希层 router_logits 量化|专家选择前，关联生产者、选择器与 dispatch|_select_experts → quant_method.apply|独立只观测对照和注入的 ID 不同，覆盖非哈希专家|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json) [对照](local-trials/dcat-blue-1214-v41-routing-r2.json)|
|14|SWA 联合 KV 旋转尾部 64 维按行量化|真实页写入后，以私有页替换一次 MLA 读取|npu_sparse_flash_mla|数值机理一致，私有联合页缺持久 K 写入和跨步证据|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|15|联合 KV 旋转原地更新改写私有副本|旋转后原别名仍是旧值|实际 scatter 写入后由稀疏 MLA 消费|原槽丢失更新，未声称复现私有格式触发|[双 rank](dcat-blue-1214-v41-dsrope-r2-review.json)|
|16|图块投影候选，未改写|未执行|CPU 观察到 aten::addmm，尚未验证故障消费|非重叠图块投影等价于核大小等于步长的卷积，未改变硬件累加位宽|—|
|17|图像预处理补边候选，未改写|未执行|CPU 观察到 aten::addmm，尚未验证故障消费|普通宽高比走灰色 ImageOps.pad，极宽图走 resize。Aligner 的 F.pad 位于投影后，不能代替原卷积补边|—|
|18|输入 RMSNorm 返回值乘 256|API 返回后，注意力前|vllm::dsa_v41_forward|实际缩放，范围与单元素 api_half 及 FP16 强转不同|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|19|词表乘积分 32 段逆序加，部分和与中间和截尾数|BF16 局部投影归约至汇聚前|vllm::all_gather|累加次序及精度一起改变，不能归因于单一因素|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|20|索引投影 QMM 的最后一行换成前一行|量化输入传给矩乘前|npu_quant_matmul|真实读入错误操作数，未断言硬件错址|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|21|indexer.wq_b.weight_scale 和派生表示|QMM 读取前修改，清理时逐字节核验|npu_quant_matmul|本次读取链存在实写与真实消费|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|22|第 63 位置单独读 62 的旋转行|64 token 旋转读前|旋转、SWA 散写和 MLA|短序列位置偏移，独立于第 6 行长上下文边界|[双 rank](dcat-blue-1214-v41-dsrow-r1-review.json)|
|23|共享专家 down_proj 已算出的结果写入 Inf|投影返回后合并前|aten::_foreach_add|未在 baddbmm 内部触发溢出|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|24|指数噪声的奇数列乘 65536|真实指数采样后，概率除法前|aten::div_|固定 seed 的非贪心请求，验证采样噪声消费|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|25|无独立改写|未执行|未证实|负责人决定不支持独立 HCCL 故障工具|—|
|26|注意力输出重定向到私有残差|投影后至超连接消费前|npu_hc_post|有残差目的区写入证据，未定位历史 FIA 内部错误|[双 rank](dcat-blue-1214-v41-dsdest-r1-review.json)|
|27|无独立改写|未执行|未证实|按 D032 引用第 15 行别名断开，不重复计数|—|
|28|首个因果键保留分子和真实 sink，分母重复一次键贡献|注意力归一化结果交付前|后续逆旋转|局部公式相符，未改融合内核归约状态|[双 rank](dcat-blue-1214-v41-dsmass-r3-review.json)|
|29|无独立改写|未执行|未证实|蓝区实测硬件为 A2，目标专有分支不适用|—|
|30|RMSNorm 返回值乘 8|归一化已经结束|vllm::dsa_v41_forward|忽略 epsilon 时对应二阶矩缩至 1/64，保留固定增益代理，未重算含 epsilon 的分母|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|31|交付的逐 token scale 除以 256|动态量化后，QMM 前|indexer.wq_b 的 npu_quant_matmul|成对读取的尺度传递错误|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|32|图块投影候选，未改写|未执行|CPU 观察到 aten::addmm，尚未验证故障消费|图块投影可观察输入和权重，未验证低精度格式转换和实际 addmm 消费|—|
|33|无独立改写|未执行|未证实|Source105 的真实 Worker 单点有效果和恢复，不能外推到当前镜像、形状和完整层集|—|
|34|无独立改写|未执行|未证实|eager 关闭图编译。未排除底层显式融合|—|
|35|无独立改写|未执行|未证实|第 28 行为分母重放，不能证明输入形状改变了 tiling 和浮点累加顺序|—|
|36|无独立改写|未执行|未证实|按部署记录核对 BIOS，不修改硬件设置|—|
|37|原尺度和输入保持，最近舍入匹配值改用 floor|实际 QMM 消费前|indexer.wq_b 的 QMM|符合 D032 明列的 floor，不等同负数向零截断|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|38|TP all_reduce 入口对称三值量化|Python TP 缓冲交给实际 collective 前|c10d::allreduce_|INT2 入口，不等同 Native HCCL 的 absMax/127 INT8|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|39|无独立改写|未执行|未证实|选累加范围异常，输出非有限不证明内部溢出|—|
|40|同请求私有 SWA 页交换 62 和 63 槽|原页写后，替代一次 MLA 读取|npu_sparse_flash_mla|仅私有页，未证明真实写错槽且持续到后续 decode|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|
|41|私有 SWA 页联合 KV 最后一列清零|实际页写入后至 MLA 读前|npu_sparse_flash_mla|联合尾列与历史 K 末列、输入替换的关系未决|[双 rank](dcat-blue-1214-v41-dsfield-r1-review.json)|

## 验证包实跑

本次包内驱动在蓝区 A2 执行。上表汇总历次已核对证据，下表单列本包本次请求。未标为入包的行只发现。黄区三个组合尚无现场回执。

|行|验证包|配置|蓝区选点|执行路线|生成 token 变化|清理后 token 恢复|本轮回执|
|---|---|---|---|---|---|---|---|
|1|仅发现，未入包|—|—|—|—|—|—|
|2|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.1.self_attn.indexer.wq_b|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|3|仅发现，未入包|—|—|—|—|—|—|
|4|仅发现，未入包|—|—|—|—|—|—|
|5|仅发现，未入包|—|—|—|—|—|—|
|6|yellow-kit-v41-r4 暂定|micro41|language_model.model.layers.0.self_attn.kv_norm|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|7|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.0.mlp|L2_EXPLORATORY|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|8|仅发现，未入包|—|—|—|—|—|—|
|9|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.1.self_attn.indexer.wq_b|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|10|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.1.self_attn.indexer.wq_b|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|11|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.1.self_attn.indexer.wq_b|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|12|yellow-kit-v41-r4 可执行|micro41|language_model.lm_head|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|13|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.3.mlp.gate|L2_EXPLORATORY|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|14|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.0.self_attn.swa_cache_layer|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|15|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.0.self_attn.kv_norm|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|16|仅发现，未入包|—|—|—|—|—|—|
|17|仅发现，未入包|—|—|—|—|—|—|
|18|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.0.input_layernorm|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|19|yellow-kit-v41-r4 暂定|micro41|language_model.lm_head|L0_NORMAL|有|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|20|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.1.self_attn.indexer.wq_b|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|21|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.1.self_attn.indexer.wq_b|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|22|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.0.self_attn.kv_norm|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|23|yellow-kit-v41-r4 暂定|micro41|language_model.model.layers.3.mlp.shared_experts.down_proj|L2_EXPLORATORY|有|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|24|yellow-kit-v41-r4 暂定|micro41|@random_sample|L0_NORMAL|有|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|25|仅发现，未入包|—|—|—|—|—|—|
|26|yellow-kit-v41-r4 暂定|micro41|language_model.model.layers.0|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|27|仅发现，未入包|—|—|—|—|—|—|
|28|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.0.self_attn|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|29|仅发现，未入包|—|—|—|—|—|—|
|30|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.0.input_layernorm|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|31|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.1.self_attn.indexer.wq_b|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|32|仅发现，未入包|—|—|—|—|—|—|
|33|仅发现，未入包|—|—|—|—|—|—|
|34|仅发现，未入包|—|—|—|—|—|—|
|35|仅发现，未入包|—|—|—|—|—|—|
|36|仅发现，未入包|—|—|—|—|—|—|
|37|yellow-kit-v41-r4 暂定|micro41|language_model.model.layers.1.self_attn.indexer.wq_b|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|38|yellow-kit-v41-r4 可执行|micro41|@tp.all_reduce|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|39|仅发现，未入包|—|—|—|—|—|—|
|40|yellow-kit-v41-r4 可执行|micro41|language_model.model.layers.0.self_attn.swa_cache_layer|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|
|41|yellow-kit-v41-r4 暂定|micro41|language_model.model.layers.0.self_attn.swa_cache_layer|L0_NORMAL|无|与首条一致|[回执](review18/v41-dspair-r3-review.json)|

## 开发与现场状态

本表记录开发进度。机理结论见上表。开发未结案按尚无处置结论的行统计。

|行|蓝区记录|后续工作|A3|
|---|---|---|---|
|1|配置审查|核对启动 rope_scaling 与模型配置，另建错误配置对照|无现场回执|
|2|写入、消费、恢复通过。首 token 不变|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|3|开发位置通过，未迁入清单|在非零的真实量化权重上检查 SwiGLU 码值和 down_proj 输入|无现场回执|
|4|配置审查|在制品构建阶段对照校准集与量化参数清单|无现场回执|
|5|配置审查|对照实际旋转算子的 NeoX 与 interleave 模式，核实选型|无现场回执|
|6|双 rank 旋转、实际散写与 MLA 读取通过|独立验证现场分派、分片和恢复|无现场回执|
|7|写入、消费、恢复通过。首 token 不变|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|8|配置核对及恢复分支源码审查|独立 PCP 配置核对有效行、padding 和重排读者|无现场回执|
|9|写入、消费、恢复通过。首 token 不变|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|10|写入、消费、恢复通过。首 token 不变|以原始激活和新尺度重编码，核对分辨率损失与真实消费。批内变体另查调度|无现场回执|
|11|写入、消费、恢复通过。首 token 不变|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|12|写入、消费、恢复通过。首 token 不变|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|13|量化小样双 rank 读取、选路、dispatch、恢复通过|A3 核对实际选路、派发和专家分片|无现场回执|
|14|双 rank 私有输入实测，原缓冲未变|现场核对真实消费和恢复|无现场回执|
|15|双 rank 旋转、实际散写与 MLA 读取通过|独立验证现场分派、分片和恢复|无现场回执|
|16|CPU 图片预处理与投影，未做视觉 NPU 注入|单独控制图块投影精度，验证下一层读取|无现场回执|
|17|CPU 图片预处理与投影，未做视觉 NPU 注入|非方形图片对照补边与极宽图分支，追踪边缘图块到投影输出|无现场回执|
|18|写入、消费、恢复通过。首 token 不变|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|19|写入、消费、恢复通过。首 token 变化|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|20|双 rank 私有输入实测，原缓冲未变|现场核对真实消费和恢复|无现场回执|
|21|写入、消费、恢复通过。首 token 不变|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|22|双 rank 旋转、实际散写与 MLA 读取通过|按现场实际消费者确认，保留 BF16 Q 路径独立记录|无现场回执|
|23|写入、消费、恢复通过。首 token 变化|在投影输出处验证非有限值传播，区别于内部溢出|无现场回执|
|24|写入、消费、恢复通过。首 token 变化|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|25|未执行|保留原库记录，不复用第 38 行|无现场回执|
|26|双 rank 投影输出重定向，mHC 读取|确认原生 FIA 输出地址与历史错误的关系|无现场回执|
|27|尚无闭环证据|沿用第 15 行别名验证，引用同一原件|无现场回执|
|28|首位置分母重复，逆旋转实际读取|现场核对有效行、sink、归一化和消费者|无现场回执|
|29|A2 非 310P|核对 310P 专有硬件分支|无现场回执|
|30|写入、消费、恢复通过。首 token 不变|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|31|写入、消费、恢复通过。首 token 不变|在真实实例重选位，核对归属、消费及恢复|无现场回执|
|32|CPU 图片预处理与投影，未做视觉 NPU 注入|固定一侧精度，分别测试 E4M3 与 E5M2，核对原始边界|无现场回执|
|33|尚无闭环证据|实际分页 decode，核实 launch、内核 ABI、布局及有效块|无现场回执|
|34|尚无闭环证据|用原始形状和融合开关做差分，单列代理偏差|无现场回执|
|35|缺同一有效输入的分块对照|固定同一注意力输入与有效序列，分开检查 4096 与 91 的分块、tiling 和累加顺序|无现场回执|
|36|配置审查|按部署记录核对 BIOS，不修改硬件设置|无现场回执|
|37|双 rank 私有输入实测，原缓冲未变|现场核对真实消费和恢复|无现场回执|
|38|写入、消费、恢复通过。首 token 不变|核对 TP 组与实际通信读者，Native 需动态库和 SHA|无现场回执|
|39|尚无闭环证据|核对内部累加上限和实际乘加分段|无现场回执|
|40|双 rank 私有输入实测，原缓冲未变|现场核对真实消费和恢复|无现场回执|
|41|双 rank 私有输入实测，原缓冲未变|分别核对原文的 K 末列、V 末列与输入替换语义，禁止按相同编号推定对应|无现场回执|
