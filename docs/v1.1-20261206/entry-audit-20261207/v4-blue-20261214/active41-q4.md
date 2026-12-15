# Qwen4 逐项机理与实测证据

写入与消费 | 原机理一致 | 部分机理一致 | 效果代理 | 证据不足 | 短回答变化 | 恢复通过 | 已发黄区包可执行 | 开发未结案
---|---|---|---|---|---|---|---|---
29 | 14 | 12 | 2 | 13 | 10 | 29 | 28 | 3

机理按原库约束中的对象、时点、消费者与破坏关系审查。四档合计 41 行，未独立注入项也归入证据不足。部署范围、效果与恢复另计。历史环境、版本和完整根因同时复现的记录为 0。

已发包按既有验证标签计数，新候选见[目标镜像检查](review18/targets.md)。完整原文、SHA、逐 rank 计数和恢复状态见[同名 JSON](active41-q4.json)。
回答与概率分开记录，未用三次基线偏差设恢复门槛。

## 四维审查

|行|原始要求|注入能力|机理符合性|验证范围|推理效果|恢复|
|---|---|---|---|---|---|---|
|1|rope_scaling 配置错误|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|2|持久权重重量化或参数扰动|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|3|SwiGLU/gate 数值精度分歧|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|4|离线量化校准数据分布不匹配|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|5|所需 RoPE 形态缺失|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|6|cos/sin 读取错误行|已验证|部分机理一致|A2 真实权重 TP2 5063 token|内部偏差，短回答变化未证实|通过|
|7|未合并的专家贡献丢失与 MLP 输出行丢失|已验证|部分机理一致|A2 真实权重 TP2|内部偏差，短回答改变|通过|
|8|有效激活行被 padding/零行替换|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|9|重量化饱和|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|10|离群值撑大尺度，挤压正常值的量化分辨率。单请求也可发生|已验证|部分机理一致|A2 真实权重 TP2 B8|内部偏差，短回答变化未证实|通过|
|11|激活重量化错误|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答改变|通过|
|12|错误量化造成词表映射坍塌|已验证|部分机理一致|A2 真实权重 TP2|内部偏差，短回答改变|通过|
|13|router 量化噪声改变路由|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实，专家 ID 改变|通过|
|14|旋转后 K cache 精度损失|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|15|ND 别名写入丢失|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|16|卷积计算精度降低|已验证|部分机理一致|A2 真实权重 TP2 图片|内部偏差，短回答改变|通过|
|17|空间 padding 错误，历史转置卷积输出高减二|已验证|部分机理一致|A2 真实权重 TP2 图片|内部偏差，短回答改变|通过|
|18|API 数值缩放错误|已验证|部分机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|19|矩阵乘累加精度或顺序错误|已验证|部分机理一致|A2 真实权重 TP2|内部偏差，短回答改变|通过|
|20|输入缓冲区错用；历史也列视觉操作数精度变体|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|21|权重 scale 持久损坏|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答改变|通过|
|22|位置编码读取错误行|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|23|矩阵乘内部溢出导致非有限输出|已验证|效果代理|A2 真实权重 TP2|内部偏差，短回答改变，投影输出 Inf|通过|
|24|采样指数噪声偏差|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|25|独立 HCCL 故障工具的通信问题|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|26|attention 输出写到错误目的区|已验证|部分机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|27|与第15行相同的 ND alias 问题|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|28|attention softmax 分母重放错误|已验证|部分机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|29|特定硬件条件下的缺陷|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|30|归一化方差计算错误|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|31|重量化路径或 scale 传递错误|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|32|卷积输入/计算精度错误|已验证|部分机理一致|A2 真实权重 TP2 图片|内部偏差，短回答改变|通过|
|33|paged decode 累加故障|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|34|指定形状的矩乘加法融合精度分歧|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|35|注意力输入形状改变 tiling 和并行粒度，影响浮点累加顺序|未验证|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|36|BIOS 配置问题|不适用|证据不足|无独立注入回执|无独立效果结论|无独立结论|
|37|量化舍入偏差|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实，相同尺度下整数改变|通过|
|38|TP 通信量化误差|已验证|原机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|39|矩阵乘累加范围异常|已验证|效果代理|A2 真实权重 TP2|内部偏差，短回答改变|通过|
|40|KV 更新写入错误槽位|已验证|部分机理一致|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|
|41|输入替换与 K/V 末列描述冲突|已验证|证据不足|A2 真实权重 TP2|内部偏差，短回答变化未证实|通过|

## 实际干预与差异

|行|修改对象|修改时机|实际消费者|差异与边界|回执|
|---|---|---|---|---|---|
|1|无独立改写|未执行|未证实|核对启动 rope_scaling 与模型配置，另建错误配置对照|—|
|2|第 3 层 QKV INT8 权重饱和加 96|首次读取前写入，跨步保持|npu_quant_matmul 权重实参|符合参数扰动分支，未声称复刻历史量化器|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|3|共享专家 gate 半区 BF16 尾数截至 0 位|SwiGLU 激活与乘法前，up 半区不动|AscendSiluAndMul.forward|门控输入分歧已证实，仅共享专家|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|4|无独立改写|未执行|未证实|在制品构建阶段对照校准集与量化参数清单|—|
|5|无独立改写|未执行|未证实|对照实际旋转算子的 NeoX 与 interleave 模式，核实选型|—|
|6|4096 起回绕读取 cos/sin 行|旋转前，4095 保持，4096/4097 读 0/1|rotary_emb 及实际 Q/K 旋转输出|证明边界错读，未触发缓存容量不足，亦非钳到 4095|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|7|第 3 层已合并 MLP 的 prefill 输出清零|进入第 4 层残差前|attn_hyper_connection.combine_and_mix|丢失 MLP 贡献，未在 dispatch 处丢弃单专家的超容量行|[双 rank](dcat-blue-1214-q4-qplus-r1-review.json)|
|8|无独立改写|未执行|未证实|PCP2 与 TP2 至少需 4 个 Worker，现部署不生成恢复索引|—|
|9|缩小激活量化尺度，重编码并钳位 INT8|动态量化后，QMM 前|同一 qkv_proj 的 npu_quant_matmul|饱和由干预尺度触发，未证明原校准集导致的离群分布|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|10|同一调度批的激活共用 absmax/7 尺度，有效整数范围 [-7,7]|按真实子批在量化与 QMM 间更换码值和尺度|qkv_proj 的 QMM 读取成对操作数|证实 B8 共享和分辨率损失的组合，未分离共享与有效位宽缩小，未单独证明离群来源|[双 rank](dcat-blue-1214-q4-qbatch-r2-review.json)|
|11|激活码值在原尺度下放大重编码并钳位|动态量化结果交付前|配对的 npu_quant_matmul|对齐错误重量化的整数分支|[双 rank](dcat-blue-1214-q4-qfollow-r2-review.json)|
|12|首个基线 token 对应的 lm_head 本地权重行清零|词表投影前，仅归属 rank 改写|本地词表投影及 logits|补录原文要求错误量化造成映射重叠，单行清零未证明跨词碰撞|[双 rank](dcat-blue-1214-q4-qfollow-r2-review.json)|
|13|非哈希 MoE 的实际路由分数降精度|专家选择前，跟踪选择 ID、权重与输出|AscendFusedMoEMethod.apply|同输入对照证实专家 ID 和 MoE 输出变化|[双 rank](dcat-blue-1214-q4-qfollow-r2-review.json)|
|14|旋转后最后一个 K 按 token 对称量化回读|写目标页前，保留实际槽映射|GBSA 经 topk_indices 读取目标 K|证明旋转后 K 精度丢失，仅所选稀疏注意力槽|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|15|GDN 卷积状态写入私有副本，原槽未更新|首次 decode 更新时|下一步 causal_conv1d_update 读原槽|共享状态读写断开，未证明芯片私有格式触发|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|16|Conv3d 输入、权重、偏置转 FP16 并截短尾数|视觉 patch 卷积前|AscendConv3dLayer.forward_oot 及下游加法|证明操作数降精度，硬件乘加累积位宽未知|[双 rank](dcat-blue-1214-q4-qvision-r1-review.json)|
|17|Conv3d 左、上各补 15 个零，时间轴不变|实际空间卷积前|patch_embed.proj 及后续加法|空间 padding 偏差成立，历史转置卷积 padding_h 加一和输出高减二未复现|[双 rank](dcat-blue-1214-q4-qvision-r1-review.json)|
|18|q_norm 返回值乘 256|归一化返回后|rotary_emb|API 缩放已证，范围与 api_half 单元素和 FP16 转换不同|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|19|词表矩乘分 32 段逆序累加并截短每段和部分和尾数|局部词表结果汇聚前|tp.all_gather|顺序和精度同时改变，缺固定精度的正序对照|[双 rank](dcat-blue-1214-q4-qfollow-r2-review.json)|
|20|QMM 输入末行替换为前一行|真实 QMM 读取前替换，读后原址恢复|npu_quant_matmul|验证输入缓冲替代，不推断硬件指针错误|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|21|破坏 QKV 权重尺度及 FP32 派生副本|首次投影前保持，关闭时恢复|实际 npu_quant_matmul 尺度参数|覆盖实测投影和它已发现的派生表示|[双 rank](dcat-blue-1214-q4-qfollow-r2-review.json)|
|22|第二个位置起读取前一行 cos/sin|短序列旋转前|rotary_emb 的实际旋转|独立位置偏移实验，未复用第 6 行的回绕结果|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|23|词表投影已算出的列写入 Inf|局部输出汇聚前|汇聚后的对应 logits 列|未发生可证的 baddbmm 乘加中间溢出|[双 rank](dcat-blue-1214-q4-qspec-r1-review.json)|
|24|无独立改写|未执行|未证实|已观察 _categorical_sample_main。未调用指数噪声除法，阈值扰动尚无独立闭环|—|
|25|无独立改写|未执行|未证实|负责人决定不支持独立 HCCL 故障工具|—|
|26|GBSA 显式 out 重定向至残差副本，再镜像投影结果|第 3 层解码 GBSA 写入至残差合并之间|mlp_hyper_connection.combine_and_mix|实测错误目的区及合并读取，历史 FIA 内部越界未知|[双 rank](dcat-blue-1214-q4-qplus-r1-review.json)|
|27|无独立改写|未执行|未证实|按 D032 引用第 15 行别名断开，不重复计数|—|
|28|首个因果行分子固定，重复一次有效键的分母贡献|重算归一化结果后替换，门控前|注意力门控读取重放结果|局部公式相符，未改变融合内核的原始归约状态|[双 rank](dcat-blue-1214-q4-qspec-r1-review.json)|
|29|无独立改写|未执行|未证实|蓝区实测硬件为 A2，目标专有分支不适用|—|
|30|用 64 倍二阶矩、原 epsilon 和权重重算 RMSNorm|重新取倒数平方根前改分母，返回旋转前写回|rotary_emb|符合归一化分母偏差，仅浮点前向，未复刻训练 INT 溢出|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|31|逐 token scale 除以 256，保留量化整数|动态量化交付 QMM 时|npu_quant_matmul 的 pertoken_scale|验证尺度传递错误|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|32|仅视觉输入按 E4M3 路径舍入|patch 卷积读取前|真实 Conv3d 与后继加法|输入精度分支有证据，未证实完整 FP8 计算或累加路径|[双 rank](dcat-blue-1214-q4-qvision-r1-review.json)|
|33|无独立改写|未执行|未证实|当前 BF16 稀疏 GBSA 与旧 FP16 内核 ABI 不同，接口没有分区累加控制|—|
|34|无独立改写|未执行|未证实|缺少 MatmulAtomicAddUbFusion 的原形状和在线编译对照|—|
|35|无独立改写|未执行|未证实|第 28 行为分母重放，不能证明输入形状改变了 tiling 和浮点累加顺序|—|
|36|无独立改写|未执行|未证实|按部署记录核对 BIOS，不修改硬件设置|—|
|37|固定输入与原 scale，对最近舍入匹配项改用 floor|局部量化后交给 QMM 前|同一激活、尺度的 QMM|D032 允许 floor。负数 floor 向负无穷取整，不能当作向零 trunc，未匹配项保持|[双 rank](dcat-blue-1214-q4-qround-r1-review.json)|
|38|BF16 私有发送缓冲按 absMax/127 往返 INT8|Native HcclAllReduce 传入前|真实 HcclAllReduce 读取反量化缓冲|符合 quantBits=8 发送端算法，未主张链路传输 INT8|[双 rank](dcat-blue-1214-q4-qhccl-r1-review.json)|
|39|词表投影 K 维从 2048 截成 32|局部结果聚合前|tp.all_gather|少算乘积，未证明累加器范围受限|[双 rank](dcat-blue-1214-q4-qfollow-r2-review.json)|
|40|同请求同块末两槽交换|预填充 KV 写入时|GBSA 的有效槽读取|实际错槽成立，样本在当前预填充内回读，未单独证明后续 decode 持续污染|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|
|41|V 末列置零|实际 KV 更新与 GBSA 读取之间|GBSA|输入替换、K 末列和 V 末列三个定义冲突，保留实测事实|[双 rank](dcat-blue-1214-q4-qfollow-r3-review.json)|

## 验证包实跑

本次包内驱动在蓝区 A2 执行。上表汇总历次已核对证据，下表单列本包本次请求。未标为入包的行只发现。黄区三个组合尚无现场回执。

|行|验证包|配置|蓝区选点|执行路线|生成 token 变化|清理后 token 恢复|本轮回执|
|---|---|---|---|---|---|---|---|
|1|仅发现，未入包|—|—|—|—|—|—|
|2|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn.qkv_proj|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|3|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.mlp.shared_expert.act_fn|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|4|仅发现，未入包|—|—|—|—|—|—|
|5|仅发现，未入包|—|—|—|—|—|—|
|6|yellow-kit-q4-r1 暂定|text18|language_model.model.layers.3.self_attn.rotary_emb|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|7|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.mlp|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|8|仅发现，未入包|—|—|—|—|—|—|
|9|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn.qkv_proj|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|10|yellow-kit-q4-r1 可执行|qbatch-r2|language_model.model.layers.3.self_attn.qkv_proj|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18c-r1-review.json)|
|11|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn.qkv_proj|L0_NORMAL|有|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|12|yellow-kit-q4-r1 可执行|text18|language_model.lm_head|L0_NORMAL|有|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|13|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.0.mlp.experts|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|14|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|15|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.0.linear_attn|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|16|yellow-kit-q4-r1 暂定|qvision-r1|visual.patch_embed.proj|L0_NORMAL|有|与首条一致|[回执](review18/q4-field18d-r1-review.json)|
|17|yellow-kit-q4-r1 暂定|qvision-r1|visual.patch_embed.proj|L0_NORMAL|有|与首条一致|[回执](review18/q4-field18d-r1-review.json)|
|18|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn.q_norm|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|19|yellow-kit-q4-r1 暂定|text18|language_model.lm_head|L0_NORMAL|有|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|20|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn.qkv_proj|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|21|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn.qkv_proj|L0_NORMAL|有|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|22|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn.rotary_emb|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|23|yellow-kit-q4-r1 暂定|text18|language_model.lm_head|L0_NORMAL|有|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|24|仅发现，未入包|—|—|—|—|—|—|
|25|仅发现，未入包|—|—|—|—|—|—|
|26|yellow-kit-q4-r1 暂定|text18|language_model.model.layers.3|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|27|仅发现，未入包|—|—|—|—|—|—|
|28|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|29|仅发现，未入包|—|—|—|—|—|—|
|30|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn.q_norm|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|31|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn.qkv_proj|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|32|yellow-kit-q4-r1 可执行|qvision-r1|visual.patch_embed.proj|L0_NORMAL|有|与其他正常对照一致|[回执](review18/q4-field18d-r1-review.json)|
|33|仅发现，未入包|—|—|—|—|—|—|
|34|仅发现，未入包|—|—|—|—|—|—|
|35|仅发现，未入包|—|—|—|—|—|—|
|36|仅发现，未入包|—|—|—|—|—|—|
|37|yellow-kit-q4-r1 暂定|text18|language_model.model.layers.3.self_attn.qkv_proj|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|38|yellow-kit-q4-r1 可执行|qhccl-r1|@tp.all_reduce/HcclAllReduce|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18e-r1-review.json)|
|39|yellow-kit-q4-r1 暂定|text18|language_model.lm_head|L0_NORMAL|有|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|40|yellow-kit-q4-r1 可执行|text18|language_model.model.layers.3.self_attn|L0_NORMAL|无|与首条一致|[回执](review18/q4-field18b-r2-review.json)|
|41|仅发现，未入包|—|—|—|—|—|—|

## 开发与现场状态

本表记录开发进度。机理结论见上表。开发未结案按尚无处置结论的行统计。

|行|蓝区记录|后续工作|A3|
|---|---|---|---|
|1|配置审查|核对启动 rope_scaling 与模型配置，另建错误配置对照|无现场回执|
|2|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|3|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|4|配置审查|在制品构建阶段对照校准集与量化参数清单|无现场回执|
|5|配置审查|对照实际旋转算子的 NeoX 与 interleave 模式，核实选型|无现场回执|
|6|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|7|写入、消费、清理、审计通过。文字变化，清理后文字恢复，4 token 恢复，logprob 基线波动|核对 A3 实际部署路径|无现场回执|
|8|三组请求各 4 步，PCP 均未开启|独立 PCP 配置核对有效行、padding 和重排读者|无现场回执|
|9|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|10|同批读到 8/8，回答变化 []，八题 token 恢复 True|核对 A3 实际部署路径|无现场回执|
|11|真实写入、消费、撤销及空闲审计通过。文字变化，清理后文字恢复。基线概率波动|核对 A3 实际部署路径|无现场回执|
|12|真实写入、消费、撤销及空闲审计通过。文字变化，清理后文字恢复。基线概率波动|核对 A3 实际部署路径|无现场回执|
|13|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。原始路由分数逐位相同，量化后专家 ID 与真实 MoE 输出变化。基线概率波动|核对 A3 实际部署路径|无现场回执|
|14|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|15|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|16|相同输入和权重，卷积及位置加法结果变化|现场核验视觉塔|无现场回执|
|17|相同输入和权重，卷积及位置加法结果变化|现场核验视觉塔|无现场回执|
|18|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|19|真实写入、消费、撤销及空闲审计通过。文字变化，清理后文字恢复。基线概率波动|核对 A3 实际部署路径|无现场回执|
|20|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|21|真实写入、消费、撤销及空闲审计通过。文字变化，清理后文字恢复。基线概率波动|核对 A3 实际部署路径|无现场回执|
|22|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|23|词表投影单列置 Inf，TP 聚合消费|核对实际内核中间值与原始故障条件|无现场回执|
|24|贪心与随机各 4 步，两 rank 皆为 categorical|固定概率和 seed，只改变采样阈值，验证首次跨越阈值的 token 和恢复。作为部分机理单列|无现场回执|
|25|未执行|保留原库记录，不复用第 38 行|无现场回执|
|26|双 rank 地址、实写、合并读取、原缓冲、审计及 4 个 token 恢复通过|在现场验证相同算子签名和残差位置|无现场回执|
|27|尚无闭环证据|沿用第 15 行别名验证，引用同一原件|无现场回执|
|28|首个因果行复算分母，归一化后接入门控|核对实际内核中间值与原始故障条件|无现场回执|
|29|A2 非 310P|核对 310P 专有硬件分支|无现场回执|
|30|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|31|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|32|相同输入和权重，卷积及位置加法结果变化|现场核验视觉塔|无现场回执|
|33|每 rank 9 次解码，1→2、4→5、18→19 页，LSE 长度 0|核对 torch_npu 参数和 CANN 公开内核的 tiling、分区与归并。缺内核证明时保持未结案|无现场回执|
|34|实际记录 QMM、GEMM 和无偏置 linear|原形状、相同输入、在线编译和二进制构建对比|无现场回执|
|35|缺同一有效输入的分块对照|固定同一注意力输入与有效序列，分开检查 4096 与 91 的分块、tiling 和累加顺序|无现场回执|
|36|配置审查|按部署记录核对 BIOS，不修改硬件设置|无现场回执|
|37|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|现场核对量化方法、尺度和实际读取|无现场回执|
|38|HcclAllReduce 私有发送缓冲与 INT8 参考逐位一致，真实通信完成|黄区实际组和库身份核验|无现场回执|
|39|真实写入、消费、撤销及空闲审计通过。文字变化，清理后文字恢复。基线概率波动|核对内部累加上限和实际乘加分段|无现场回执|
|40|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。实际读入的操作数或状态发生偏差。基线概率波动|核对 A3 实际部署路径|无现场回执|
|41|真实写入、消费、撤销及空闲审计通过。文字未证实变化，清理后文字恢复。基线概率波动|分别核对原文的 K 末列、V 末列与输入替换语义，禁止按相同编号推定对应|无现场回执|
