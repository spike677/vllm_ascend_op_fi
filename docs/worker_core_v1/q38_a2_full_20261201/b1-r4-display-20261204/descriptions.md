# 49 项覆盖性质归类（待确认）

对外采用三类：原机理复现、机理模拟、现象代理。详细位置、适用边界和证据索引见 descriptions.json。第 28 行分母重复贡献未实现；query32 代理归第 35 行。

|机制|库行|名称与作用|覆盖性质|效果展示|
|---|---|---|---|---|
|external.row2_faulty_requant|2|INT8 权重加一：将量化权重整数加一并裁剪，改变后续投影计算。|机理模拟|NLL / PPL|
|external.row2_param_perturb|2|INT8 权重位扰动：翻转量化权重的最低位，保留辅助 scale。|机理模拟|NLL / PPL|
|3.act_fn_output_mantissa3_round|3|SwiGLU 尾数降精度：将 SwiGLU 输出保留 3 位显式尾数，使用最近偶数舍入。|机理模拟|NLL / PPL|
|external.row6_rope_clip4096|6|RoPE 位置截断：把不小于 4096 的位置索引截为 4095，改变旋转位置编码。|机理模拟|回答对比及命中/恢复证据|
|external.module_input_gain|7|投影输入增益：改变投影模块输入幅值，观察下游量化与推理变化。|现象代理|NLL/PPL 与回答对比|
|external.mlp_output_rows|7|MLP 行贡献丢失：将选中 token 的 MLP 输出行置零，模拟贡献丢失。|现象代理|NLL/PPL 与回答对比|
|external.quant_result_saturation|9|激活量化饱和：缩小激活量化尺度，使大值在量化时被裁剪。|机理模拟|NLL / PPL|
|quant.batch_shared_scale|10|批内共享量化尺度：让实际 decode 批次共享尺度，降低部分 token 的量化分辨率。|机理模拟|回答对比及命中/恢复证据|
|10.qmm_pertoken_scale_gain|10|逐 token 尺度增益：将 QMM 的逐 token 尺度乘 2，改变反量化结果。|现象代理|回答对比及命中/恢复证据|
|11.faulty_requant_half|11|减半后重量化：按固定变体将输入减半，再执行量化变换。|机理模拟|NLL / PPL|
|external.row12_lm_head_weight|12|词表权重行改写：改写指定 token 的 lm_head 权重行，改变其输出分数。|现象代理|NLL / PPL|
|external.row14_int8_token_post|14|K 缓存 INT8 逐 token 旋转后：以逐 token 尺度对写入 K 缓存的值做 INT8 量化变换。|原机理复现|NLL/PPL 与回答对比|
|external.row14_int8_head_post|14|K 缓存 INT8 逐 head 旋转后：以逐 head 尺度对写入 K 缓存的值做 INT8 量化变换。|原机理复现|NLL/PPL 与回答对比|
|external.row14_fp8_token_post|14|K 缓存 FP8 逐 token 旋转后：以逐 token 尺度对写入 K 缓存的值做 FP8 量化变换。|原机理复现|NLL/PPL 与回答对比|
|external.row14_fp8_head_post|14|K 缓存 FP8 逐 head 旋转后：以逐 head 尺度对写入 K 缓存的值做 FP8 量化变换。|原机理复现|NLL/PPL 与回答对比|
|external.row14_int8_token_pre_saturating|14|K 缓存 INT8 逐 token 旋转前尺度饱和：以逐 token 尺度对写入 K 缓存的值做 INT8 量化变换。|原机理复现|NLL/PPL 与回答对比|
|external.row14_int8_head_pre_saturating|14|K 缓存 INT8 逐 head 旋转前尺度饱和：以逐 head 尺度对写入 K 缓存的值做 INT8 量化变换。|原机理复现|NLL/PPL 与回答对比|
|external.row14_fp8_token_pre_saturating|14|K 缓存 FP8 逐 token 旋转前尺度饱和：以逐 token 尺度对写入 K 缓存的值做 FP8 量化变换。|原机理复现|NLL/PPL 与回答对比|
|external.row14_fp8_head_pre_saturating|14|K 缓存 FP8 逐 head 旋转前尺度饱和：以逐 head 尺度对写入 K 缓存的值做 FP8 量化变换。|原机理复现|NLL/PPL 与回答对比|
|15.alias_detach|15、27|ND 视图别名断开：使 Attention 输出视图的写入不再更新原 base。|现象代理|NLL / PPL|
|external.conv3d_compute_downcast|16|Conv3d 低精度重算：使用低精度副本重算真实视觉 Conv3d，改变卷积结果。|机理模拟|NLL/PPL 与回答对比|
|17.spatial_padding|17|Conv3d 空间 padding：改变视觉 Conv3d 空间 padding，制造边界或位置差异。|现象代理|NLL/PPL 与回答对比|
|external.conv3d_output_gain|17|Conv3d 输出增益：将视觉 Conv3d 输出乘 0.75，改变下游视觉特征。|现象代理|NLL/PPL 与回答对比|
|18.api_half|18|RMSNorm 单元素缩放：缩放 RMSNorm 返回值中的单个元素。|现象代理|NLL/PPL 与回答对比|
|external.row19_bf16_reverse_splitk|19|投影逆序分块累加：在非量化词表投影上改变分块累加顺序，观察精度差。|机理模拟|NLL / PPL|
|20.buffer_substitute|20|量化输入缓冲替换：替换真实 DynamicQuant 输入缓冲内容，改变后续计算。|机理模拟|NLL / PPL|
|20.operator_input_precision_transform|20|Conv3d 参数副本默认精度：将真实 Conv3d 计算参数副本按默认精度变换后参与计算。|机理模拟|NLL / PPL|
|external.row21_param_perturb|21|持久权重量化尺度扰动：改变投影权重的量化尺度，影响开启期间的读取。|机理模拟|NLL / PPL|
|22.wrong_row|22|旋转编码错行：让融合旋转编码读取错误的 Q/K 位置行。|机理模拟|NLL / PPL|
|39.output_proxy|23|投影输出非有限值：把投影输出的有限值改为正无穷，让消费者读取异常值。|现象代理|非有限值与回答变化|
|external.row24_exponential_noise|24|采样指数噪声扰动：改变真实采样除法使用的指数噪声，随后恢复。|机理模拟|采样变化|
|26.fia_destination|26|FIA 目标缓冲扰动：在 FIA 的真实目标缓冲处施加输出扰动。|现象代理|NLL / PPL|
|28.fia.query_partition_proxy|35|Attention 查询分块：用合法 query32 分区产生累加或舍入差异。|现象代理|NLL / PPL|
|18.variance_over4|30|归一化方差偏大代理：按方差偏大 4 倍对应的固定增益缩小归一化输出。|现象代理|NLL/PPL 与回答对比|
|18.variance_under4|30|归一化方差偏小代理：按方差偏小 4 倍对应的固定增益放大归一化输出。|现象代理|NLL/PPL 与回答对比|
|31.scale_transfer_break|31|量化尺度传递断裂：在真实量化投影边界扰动尺度传递，造成反量化不一致。|机理模拟|NLL / PPL|
|31.dequant_requant_path|31|反量化再量化路径：改变真实投影的反量化再量化计算路径。|机理模拟|NLL / PPL|
|32.conv3d_input_e4m3range_fakequant|32|Conv3d 输入伪量化：按 E4M3 数值范围对 Conv3d 输入做逐张量对称均匀伪量化。|现象代理|NLL/PPL 与回答对比|
|external.conv3d_internal_recompute|32|Conv3d 内部低精度重算：以低精度副本重算视觉卷积输出。|机理模拟|NLL/PPL 与回答对比|
|external.row37_rounding_trunc|37|量化舍入截断：固定输入和尺度，将局部量化舍入改为向零截断。|机理模拟|NLL / PPL|
|external.row38_entry_int8|38|通信入口 INT8 误差：在 TP 通信入口进行 INT8 量化变换，观察归约误差。|原机理复现|回答对比及命中/恢复证据|
|external.row38_hccl_int8|38|原生 HCCL INT8 归约：在原生 HCCL 边界使用 INT8 归约变体，改变通信数值。|原机理复现|回答对比及命中/恢复证据|
|39.matmul_range|39|矩阵乘精度偏差：改变投影重算的精度，产生有限数值偏差。|现象代理|数值偏差，不产生 NaN/Inf|
|external.row40_in_block|40|KV 块内错写：将 KV 写入错向同块目标槽，保留源槽旧内容。|原机理复现|非有限 logits 与回答对比|
|external.row40_cross_block|40|KV 跨块错写：将 KV 写入错向另一块目标槽，保留源槽旧内容。|原机理复现|非有限 logits 与回答对比|
|41.tail_column|41|KV 尾列扰动：改变真实 KV 写入区域的尾部列，影响后续读取。|现象代理|NLL / PPL|
|20.operator_input_precision_transform.bits4|20|Conv3d 参数副本 4bit：将真实 Conv3d 计算参数副本按 4bit 变换后参与计算。|机理模拟|NLL / PPL|
|20.operator_input_precision_transform.bits2|20|Conv3d 参数副本 2bit：将真实 Conv3d 计算参数副本按 2bit 变换后参与计算。|机理模拟|NLL / PPL|
|20.operator_input_precision_transform.to_fp16|20|Conv3d 参数副本 FP16：将真实 Conv3d 计算参数副本按 FP16 变换后参与计算。|机理模拟|NLL / PPL|
