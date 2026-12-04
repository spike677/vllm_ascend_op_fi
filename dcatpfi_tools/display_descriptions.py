"""Human-readable descriptions; internal registration metadata stays separate."""
WORDS = {
'external.row2_faulty_requant': ('INT8权重加一', '将量化权重整数加一并裁剪，改变后续投影计算。', '复用能力；量化故障模拟', '不是重跑原重量化内核'),
'external.row2_param_perturb': ('INT8权重位扰动', '翻转量化权重的最低位，保留辅助scale。', '复用能力；位扰动', '只作用于已登记的真实权重区域'),
'3.act_fn_output_mantissa3_round': ('SwiGLU尾数降精度', '将SwiGLU输出保留3位显式尾数，使用最近偶数舍入。', '复用能力；命名机理代理', '保留BF16指数；不是融合gate内部或原生FP8故障'),
'external.row6_rope_clip4096': ('RoPE位置截断', '把不小于4096的位置索引截为4095，改变旋转位置编码。', '复用能力；真实索引变换', '仅8K部署；没有到达阈值就不能证明效果'),
'external.module_input_gain': ('投影输入增益', '改变投影模块输入幅值，观察下游量化与推理变化。', '现象代理', '不是token贡献置零，也不复现MoE超容量根因'),
'external.mlp_output_rows': ('MLP行贡献丢失', '将选中token的MLP输出行置零，模拟贡献丢失。', '现象代理', 'dense路径不复现MoE路由超容量'),
'external.quant_result_saturation': ('激活量化饱和', '缩小激活量化尺度，使大值在量化时被裁剪。', '复用能力；量化变换', '须有真实scale除法和clip消费者'),
'quant.batch_shared_scale': ('批内共享量化尺度', '让实际decode批次共享尺度，降低部分token的量化分辨率。', '复用能力；批内共享scale', 'B8业务并发；金丝雀串行；单请求批不注入'),
'10.qmm_pertoken_scale_gain': ('逐token尺度增益', '将QMM的逐token尺度乘2，改变反量化结果。', '现象代理（原归属为复用）', '不是批内共享scale，库行10主覆盖仍为Batch'),
'11.faulty_requant_half': ('减半后重量化', '按固定变体将输入减半，再执行量化变换。', '复用能力；机理模拟', '步骤由命名变体定义，不声称恢复黄区遗失的原实现'),
'external.row12_lm_head_weight': ('词表权重行改写', '改写指定token的lm_head权重行，改变其输出分数。', '现象代理', '只在词表所属rank写入；不复刻完整映射坍塌根因'),
'15.alias_detach': ('ND视图别名断开', '使Attention输出视图的写入不再更新原base。', '现象代理', 'B档ND语义；不含私有格式触发条件'),
'external.conv3d_compute_downcast': ('Conv3d低精度重算', '使用低精度副本重算真实视觉Conv3d，改变卷积结果。', '复用能力；低精度计算', '必须有真实视觉塔和图片输入；原权重不写入'),
'17.spatial_padding': ('Conv3d空间padding', '改变视觉Conv3d空间padding，制造边界或位置差异。', '现象代理', '不等价于ConvTranspose输出高度减2'),
'external.conv3d_output_gain': ('Conv3d输出增益', '将视觉Conv3d输出乘0.75，改变下游视觉特征。', '现象代理', '只模拟输出误差，不是padding配置根因'),
'18.api_half': ('RMSNorm单元素缩放', '缩放RMSNorm返回值中的单个元素。', '现象代理', '不是整体FP16强转，也不是方差档'),
'external.row19_bf16_reverse_splitk': ('投影逆序分块累加', '在非量化词表投影上改变分块累加顺序，观察精度差。', '复用能力；命名累加变体', '有限误差不能证明溢出或原编译融合根因'),
'20.buffer_substitute': ('量化输入缓冲替换', '替换真实DynamicQuant输入缓冲内容，改变后续计算。', '复用能力；内容替换', '不声称复现内核地址槽错误'),
'external.row21_param_perturb': ('持久权重量化尺度扰动', '改变投影权重的量化尺度，影响开启期间的读取。', '复用能力；持久参数变换', '须走持久区恢复，不能以临时输入恢复代替'),
'22.wrong_row': ('旋转编码错行', '让融合旋转编码读取错误的Q/K位置行。', '复用能力；错行代理', '实际rotary消费者必须存在'),
'39.output_proxy': ('投影输出非有限值', '把投影输出的有限值改为正无穷，让消费者读取异常值。', '现象代理', '不复现baddbmm内部FP16溢出根因'),
'external.row24_exponential_noise': ('采样指数噪声扰动', '改变真实采样除法使用的指数噪声，随后恢复。', '复用能力；采样变换', '需要真实采样路径；确定性采样不能冒充随机路径命中'),
'26.fia_destination': ('FIA目标缓冲扰动', '在FIA的真实目标缓冲处施加输出扰动。', '现象代理', '仅fia_destination；不包含residual_stomp'),
'28.fia.query_partition_proxy': ('Attention查询分块', '用合法query32分区产生累加或舍入差异。', '现象代理', '对应库行35；库行28分母重复贡献未实现'),
'18.variance_over4': ('归一化方差偏大代理', '按方差偏大4倍对应的固定增益缩小归一化输出。', '现象代理', '不实现训练方差错误；对应故障库行30'),
'18.variance_under4': ('归一化方差偏小代理', '按方差偏小4倍对应的固定增益放大归一化输出。', '现象代理', '不实现训练方差错误；对应故障库行30'),
'31.scale_transfer_break': ('量化尺度传递断裂', '在真实量化投影边界扰动尺度传递，造成反量化不一致。', '复用能力；命名尺度变体', '只使用登记的命名配置，不外推到所有scale路径'),
'31.dequant_requant_path': ('反量化再量化路径', '改变真实投影的反量化再量化计算路径。', '复用能力；命名计算变体', '仅登记的W8A8路径适用'),
'32.conv3d_input_e4m3range_fakequant': ('Conv3d输入伪量化', '按E4M3数值范围对Conv3d输入做逐张量对称均匀伪量化。', '复用能力；数值代理', '不是FP8 dtype或原生FP8算子'),
'external.conv3d_internal_recompute': ('Conv3d内部低精度重算', '以低精度副本重算视觉卷积输出。', '复用能力；计算精度变体', '与输入cast变体分别记录，不宣称内部硬件故障'),
'external.row37_rounding_trunc': ('量化舍入截断', '固定输入和尺度，将局部量化舍入改为向零截断。', '复用能力；舍入变体', '不全局替换torch.round'),
'external.row38_entry_int8': ('通信入口INT8误差', '在TP通信入口进行INT8量化变换，观察归约误差。', '复用能力；通信入口变体', 'TP2、16token专用部署；与原生HCCL变体分列'),
'external.row38_hccl_int8': ('原生HCCL INT8归约', '在原生HCCL边界使用INT8归约变体，改变通信数值。', '复用能力；原生通信变体', '独立通道、全rank一致；16token专用部署'),
'39.matmul_range': ('矩阵乘精度偏差', '改变投影重算的精度，产生有限数值偏差。', '现象代理', '数值偏差，不产生NaN/Inf'),
'external.row40_in_block': ('KV块内错写', '将KV写入错向同块目标槽，保留源槽旧内容。', '复用能力；KV错槽写入', '后续token可能读到污染；按请求/页代际恢复'),
'external.row40_cross_block': ('KV跨块错写', '将KV写入错向另一块目标槽，保留源槽旧内容。', '复用能力；KV错槽写入', '不得覆盖已复用页面或后续合法写入'),
'41.tail_column': ('KV尾列扰动', '改变真实KV写入区域的尾部列，影响后续读取。', '现象代理', '依赖已审核Native库、部署和真实消费者'),
}
for fmt in ('int8','fp8'):
 for gran in ('token','head'):
  for timing in ('post','pre_saturating'):
   name=f'external.row14_{fmt}_{gran}_{timing}'
   g='逐token' if gran=='token' else '逐head'
   t='旋转后' if timing=='post' else '旋转前尺度饱和'
   WORDS[name]=(f'K缓存{fmt.upper()} {g}{t}',f'以{g}尺度对写入K缓存的值做{fmt.upper()}量化变换。','复用能力；KV量化变体',
      ('使用旋转后尺度' if timing=='post' else '尺度取自旋转前；旋转后允许饱和误差')+'；仅全注意力层、按页代际恢复')
for suffix,label in [('', '默认精度'),('.bits4','4bit'),('.bits2','2bit'),('.to_fp16','FP16')]:
 WORDS['20.operator_input_precision_transform'+suffix]=(f'Conv3d参数副本{label}',f'将真实Conv3d计算参数副本按{label}变换后参与计算。','复用能力；精度变体','原始权重不写入；视觉部署；与输入缓冲替换不同')

# Public labels are reviewed separately from unchanged internal coverage.type.
ORIGINAL = {
 'external.row38_entry_int8', 'external.row38_hccl_int8',
 'external.row40_in_block', 'external.row40_cross_block',
} | {name for name in WORDS if name.startswith('external.row14_')}
PHENOMENON = {
 'external.module_input_gain', 'external.mlp_output_rows',
 '10.qmm_pertoken_scale_gain', 'external.row12_lm_head_weight', '15.alias_detach',
 '17.spatial_padding', 'external.conv3d_output_gain', '18.api_half',
 '39.output_proxy', '26.fia_destination', '28.fia.query_partition_proxy',
 '18.variance_over4', '18.variance_under4',
 '32.conv3d_input_e4m3range_fakequant', '39.matmul_range', '41.tail_column',
}
INTERNAL_KINDS = {name: value[2] for name, value in WORDS.items()}
for name, (title, description, _, limits) in list(WORDS.items()):
 WORDS[name] = (title, description,
                '原机理复现' if name in ORIGINAL else '现象代理' if name in PHENOMENON else '机理模拟', limits)
