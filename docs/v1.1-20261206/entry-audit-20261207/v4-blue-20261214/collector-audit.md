# 采集器反查 · 67 个目录变体和 7 个专项

观测列取 Qwen3.8 旧普查的各 rank 目标数。Qwen4 专项只列采集契约。算子级增补尚未用于实机。结构条件只筛选候选位置，不自动产生写入、消费或恢复证明。

每项都要求同一部署身份、全组参与、真实所有者写入与消费、恢复、资源审计。JSON 另列契约轴及声明式谓词。

|变体|请求|必需事实|采集来源|Qwen3.8 本次观测|缺口或复核点|
|---|---|---|---|---|---|
|b3.row10.batch_scale_crowding|batch|同一步至少两请求共用 scale|@steps 请求哈希 + QMM|BINDING_OBSERVED 192/192、192/192|核对两请求行区间与共享 scale 地址|
|b3.row10.scale_overestimate|text|量化输入、舍入与尺度|features.quant_apply + QMM|BINDING_OBSERVED 192/192、192/192|融合内部舍入和尺度传播单验|
|b3.row11.activation_requant|text|量化输入、舍入与尺度|features.quant_apply + QMM|BINDING_OBSERVED 192/192、192/192|融合内部舍入和尺度传播单验|
|b3.row12.vocabulary_collapse|text|词表分片与投影、选择|vocab_shards + Products + @sample|UNKNOWN 0/1、0/1|核对目标词 ID 和非所有者零写入|
|b3.row14.key_floating_quant.head_post|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row14.key_floating_quant.head_pre|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row14.key_floating_quant.token_post|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row14.key_floating_quant.token_pre|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row14.key_integer_quant.head_post|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row14.key_integer_quant.head_pre|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row14.key_integer_quant.token_post|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row14.key_integer_quant.token_pre|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row15.alias_write_loss|text|同存储别名和反向写回|address_ranges + 别名|BINDING_OBSERVED 16/16、16/16|需原地写和消费者逐字节证明|
|b3.row16.visual_compute_precision|vision|带图输入和真实卷积或投影|模块事件 + Products|UNKNOWN 0/1、0/1|核实 patch、padding 与消费，Linear 资格另列|
|b3.row17.spatial_padding|vision|带图输入和真实卷积或投影|模块事件 + Products|UNKNOWN 0/1、0/1|核实 patch、padding 与消费，Linear 资格另列|
|b3.row17.visual_output_gain|vision|带图输入和真实卷积或投影|模块事件 + Products|UNKNOWN 0/1、0/1|核实 patch、padding 与消费，Linear 资格另列|
|b3.row18.norm_output|text|归一化输入与结果|模块输入输出|BINDING_OBSERVED 128/128、128/128|内部方差需另证，结果缩放单列|
|b3.row19.accumulation_precision|text|BF16 mm 输出进入 TP 汇集|Products + all_gather|UNKNOWN 0/1、0/1|排除复制、共享权重及多个有效行|
|b3.row2.weight_bit_corruption|text|权重地址和分片|params + Products|BINDING_OBSERVED 16/16、16/16|实际读、恢复与共享引用需专项核对|
|b3.row2.weight_requant|text|权重地址和分片|params + Products|BINDING_OBSERVED 16/16、16/16|实际读、恢复与共享引用需专项核对|
|b3.row20.input_buffer_swap|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 176/176、176/176|未暴露的融合中间量不能外推|
|b3.row20.visual_operand_cast|vision|带图输入和真实卷积或投影|模块事件 + Products|UNKNOWN 0/1、0/1|核实 patch、padding 与消费，Linear 资格另列|
|b3.row20.visual_operand_quant|vision|带图输入和真实卷积或投影|模块事件 + Products|UNKNOWN 0/1、0/1|核实 patch、padding 与消费，Linear 资格另列|
|b3.row21.weight_scale_corruption|text|带 scale 的量化权重|params + Products.scale_reads|BINDING_OBSERVED 16/16、16/16|核对 QMM 实参与派生副本|
|b3.row22.position_row_swap|text|实际位置与 cos/sin 行号|别名、父调用、inside_dispatch|UNKNOWN 0/16、0/16|验证具体行，截断需越过 4096|
|b3.row23.nonfinite_projection|text|投影 BF16 输出到 aten::add|Products + 同字节读|BINDING_OBSERVED 1/1、1/1|确认目标层和实际残差，融合算子或过长链单验|
|b3.row24.sampling_noise_bias|random|指数噪声除法与选择|@sample 内 dispatch 序列|BINDING_OBSERVED 1/1、1/1|算子计数不能证明同一随机张量被消费|
|b3.row26.attention_destination|long|注意力目标区、消费者|注意力模块、算子事件|BINDING_OBSERVED 16/16、16/16|内核分母不能由输出代理证明|
|b3.row28.attention_denominator_proxy|long|注意力目标区、消费者|注意力模块、算子事件|BINDING_OBSERVED 16/16、16/16|内核分母不能由输出代理证明|
|b3.row3.activation_precision|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 64/64、64/64|未暴露的融合中间量不能外推|
|b3.row30.norm_variance_over|text|归一化输入与结果|模块输入输出|BINDING_OBSERVED 128/128、128/128|内部方差需另证，结果缩放单列|
|b3.row30.norm_variance_under|text|归一化输入与结果|模块输入输出|BINDING_OBSERVED 128/128、128/128|内部方差需另证，结果缩放单列|
|b3.row31.requant_path|text|量化输入、舍入与尺度|features.quant_apply + QMM|BINDING_OBSERVED 192/192、192/192|融合内部舍入和尺度传播单验|
|b3.row31.scale_transfer_corruption|text|量化输入、舍入与尺度|features.quant_apply + QMM|BINDING_OBSERVED 192/192、192/192|融合内部舍入和尺度传播单验|
|b3.row32.visual_compute_precision|vision|带图输入和真实卷积或投影|模块事件 + Products|UNKNOWN 0/1、0/1|核实 patch、padding 与消费，Linear 资格另列|
|b3.row32.visual_input_quant|vision|带图输入和真实卷积或投影|模块事件 + Products|UNKNOWN 0/1、0/1|核实 patch、padding 与消费，Linear 资格另列|
|b3.row37.rounding_bias|text|量化输入、舍入与尺度|features.quant_apply + QMM|BINDING_OBSERVED 192/192、192/192|融合内部舍入和尺度传播单验|
|b3.row38.communication_quant.entry|text|集合通信输入与读回|@tp.all_reduce|BINDING_OBSERVED 1/1、1/1|入口不证明 Native|
|b3.row38.communication_quant.native|text|库 SHA、符号、通信组、参数|hccl_quant.cpp:76 + Native 专项|INCOMPATIBLE 0/0、0/0|需核预加载与真实 HcclAllReduce，预加载不在普查中|
|b3.row39.accumulation_range|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 176/176、176/176|未暴露的融合中间量不能外推|
|b3.row40.kv_misdirect.cross_block|cross/long|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row40.kv_misdirect.in_block|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row41.kv_tail_corruption|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|b3.row6.position_clip|position|实际位置与 cos/sin 行号|别名、父调用、inside_dispatch|UNKNOWN 0/16、0/16|验证具体行，截断需越过 4096|
|b3.row7.mlp_contribution_loss|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 64/64、64/64|未暴露的融合中间量不能外推|
|b3.row7.projection_input_loss|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 192/192、192/192|未暴露的融合中间量不能外推|
|b3.row9.quant_saturation|text|量化输入、舍入与尺度|features.quant_apply + QMM|BINDING_OBSERVED 192/192、192/192|融合内部舍入和尺度传播单验|
|generic.activation.bitflip_exponent|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 256/256、256/256|未暴露的融合中间量不能外推|
|generic.activation.bitflip_sign|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 256/256、256/256|未暴露的融合中间量不能外推|
|generic.activation.inf|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 256/256、256/256|未暴露的融合中间量不能外推|
|generic.activation.nan|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 256/256、256/256|未暴露的融合中间量不能外推|
|generic.activation.precision|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 256/256、256/256|未暴露的融合中间量不能外推|
|generic.activation.random|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 256/256、256/256|未暴露的融合中间量不能外推|
|generic.activation.zero|text|有效激活、输入和后继算子|模块事件 + dispatch|BINDING_OBSERVED 256/256、256/256|未暴露的融合中间量不能外推|
|generic.kv.bitflip_exponent|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|generic.kv.bitflip_sign|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|generic.kv.nan|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|generic.kv.precision|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|generic.kv.random|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|generic.kv.zero|edge|块、head、槽位、真实 KV 读取|geometry.kv + @steps + cache_views|BINDING_OBSERVED 16/16、16/16|分配不等于跨块访问，需 slot_mapping 和读取实参|
|generic.logits.inf|text|词表分片与投影、选择|vocab_shards + Products + @sample|UNKNOWN 0/1、0/1|核对目标词 ID 和非所有者零写入|
|generic.logits.nan|text|词表分片与投影、选择|vocab_shards + Products + @sample|UNKNOWN 0/1、0/1|核对目标词 ID 和非所有者零写入|
|generic.logits.random|text|词表分片与投影、选择|vocab_shards + Products + @sample|UNKNOWN 0/1、0/1|核对目标词 ID 和非所有者零写入|
|generic.weight.bitflip_sign|text|权重地址和分片|params + Products|BINDING_OBSERVED 16/16、16/16|实际读、恢复与共享引用需专项核对|
|generic.weight.precision|text|权重地址和分片|params + Products|BINDING_OBSERVED 16/16、16/16|实际读、恢复与共享引用需专项核对|
|generic.weight.random|text|权重地址和分片|params + Products|BINDING_OBSERVED 16/16、16/16|实际读、恢复与共享引用需专项核对|
|generic.weight.zero|text|权重地址和分片|params + Products|BINDING_OBSERVED 16/16、16/16|实际读、恢复与共享引用需专项核对|
|q4.gdn.conv_zero|cross|状态 shape、dtype 与读写|features + GDN 专项|不在 Qwen3.8 目录 |核对 conv/SSM 独占槽、状态重置|
|q4.gdn.ssm_zero|cross|状态 shape、dtype 与读写|features + GDN 专项|不在 Qwen3.8 目录 |核对 conv/SSM 独占槽、状态重置|
|q4.qsa.compressed_zero|long|压缩比 4、topk 2048、压缩与选择|features + QSA 专项|不在 Qwen3.8 目录 |通用普查不证明 raw/key/value 缓存读取|
|q4.qsa.key_zero|long|压缩比 4、topk 2048、压缩与选择|features + QSA 专项|不在 Qwen3.8 目录 |通用普查不证明 raw/key/value 缓存读取|
|q4.qsa.raw_zero|long|压缩比 4、topk 2048、压缩与选择|features + QSA 专项|不在 Qwen3.8 目录 |通用普查不证明 raw/key/value 缓存读取|
|q4.qsa.value_zero|long|压缩比 4、topk 2048、压缩与选择|features + QSA 专项|不在 Qwen3.8 目录 |通用普查不证明 raw/key/value 缓存读取|
|q4.row13.router_quant_noise|text|真实分数与选中专家|features + Router 专项|不在 Qwen3.8 目录 |逐步核查选择和 dispatch|
