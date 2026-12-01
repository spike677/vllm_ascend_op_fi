# Qwen3.8 A2 完整版 v1：41行规格矩阵

已有证据不等于最终身份通过；库行不是公共故障编号；分类允许一行多个机制但每机制仅一故障类。

第12行原文已在11-24存档找回，不再作为待索取项。原文全文、来源路径和SHA见同名JSON；旧覆盖表用于历史索引，不覆盖负责人新决定。

|库行|决定|机制|故障类|当前状态|波次|
|---|---|---|---|---|---|
|1|CONFIG_ONLY|—|X.param|不执行|文档/范围关闭|
|2|MECHANISM|external.row2_weight|W.quant|需要实现/真实模型接线|W5 + P4|
|3|MECHANISM|external.row3_gate_fp16_round|A.precision|需要实现/真实模型接线|W2 + P4|
|4|CONFIG_ONLY|—|X.quant|不执行|文档/范围关闭|
|5|NOEXEC|—|X.state|不执行|文档/范围关闭|
|6|MECHANISM|external.row6_rope_clip4096|I.address|已有A2证据；最终身份须重跑|P4|
|7|MECHANISM|external.module_input_gain<br>external.mlp_output_rows|A.perturb / O.perturb|需要实现/真实模型接线|W3 + P4|
|8|DEFER|—|I.address|转V4|文档/范围关闭|
|9|MECHANISM|external.quant_result_saturation|A.quant|需要实现/真实模型接线|W1 + P4|
|10|MECHANISM|quant.batch_shared_scale<br>external.quant_argument_rowscale|A.quant|已有A2证据；最终身份须重跑|W1 + P4|
|11|MECHANISM|external.row11_faulty_requant|A.quant|需要实现/真实模型接线|W1 + P4|
|12|MECHANISM|external.row12_lm_head_weight|W.perturb|需要实现/真实模型接线|W5 + P4|
|13|DEFER|—|R.quant|转V4|文档/范围关闭|
|14|MECHANISM|14.kv_rope_quant_loss|K.precision|已有A2证据；最终身份须重跑|P4|
|15|MECHANISM|15.alias_detach|M.storage|已有A2证据；最终身份须重跑|P4|
|16|MECHANISM|external.conv3d_compute_downcast|O.precision|需要实现/真实模型接线|W2 + P4|
|17|MECHANISM|17.spatial_padding<br>external.conv3d_output_gain|O.param / O.perturb|已有A2证据；最终身份须重跑|W3 + P4|
|18|MECHANISM|18.api_half|A.perturb|已有A2证据；最终身份须重跑|P4|
|19|MECHANISM|external.row19_bf16_reverse_splitk|O.accumulate|需要实现/真实模型接线|W3 + P4|
|20|MECHANISM|20.buffer_substitute<br>20.operator_input_precision_transform|M.storage / A.precision|已有A2证据；最终身份须重跑|W2 + P4|
|21|MECHANISM|external.row21_param_perturb|W.perturb|需要实现/真实模型接线|W5 + P4|
|22|MECHANISM|22.wrong_row|I.address|已有A2证据；最终身份须重跑|P4|
|23|MECHANISM|39.output_proxy|O.perturb|已有A2证据；最终身份须重跑|P4|
|24|MECHANISM|external.row24_exponential_noise|R.perturb|需要实现/真实模型接线|W4 + P4|
|25|NOEXEC|—|C.comm|不执行|文档/范围关闭|
|26|MECHANISM|26.fia_destination|M.storage|已有A2证据；最终身份须重跑|P4|
|27|MECHANISM|15.alias_detach|M.storage|已有A2证据；最终身份须重跑|P4|
|28|MECHANISM|28.fia.query_partition_proxy|O.accumulate|已有A2证据；最终身份须重跑|P4|
|29|NOEXEC|—|X.state|不执行|文档/范围关闭|
|30|MECHANISM|18.variance_over4<br>18.variance_under4|A.perturb|已有A2证据；最终身份须重跑|P4|
|31|MECHANISM|31.scale_transfer_break<br>31.dequant_requant_path|A.quant|已有A2证据；最终身份须重跑|P4|
|32|MECHANISM|external.conv3d_input_cast<br>external.conv3d_internal_recompute|A.precision / O.precision|需要实现/真实模型接线|W2 + P4|
|33|DEFER|—|O.accumulate|暂缓|文档/范围关闭|
|34|DEFER|—|O.accumulate|暂缓|文档/范围关闭|
|35|MECHANISM|28.fia.query_partition_proxy|O.accumulate|已有A2证据；最终身份须重跑|P4|
|36|NOEXEC|—|X.param|不执行|文档/范围关闭|
|37|MECHANISM|external.row37_rounding_trunc|A.quant|需要实现/真实模型接线|W1 + P4|
|38|MECHANISM|38.communication_entry<br>38.native_hccl|C.comm|已有A2证据；最终身份须重跑|P4|
|39|MECHANISM|39.matmul_range|O.accumulate|已有A2证据；最终身份须重跑|P4|
|40|MECHANISM|40.kv_update_misdirect|K.address|已有A2证据；最终身份须重跑|P4|
|41|MECHANISM|41.tail_column|K.storage|已有A2证据；最终身份须重跑|P4|

## 库行 1
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 `rope_scaling` 配置问题。场景为 Qwen3.8 A3 TP2 推理，错误类别属于配置项。现象、根因链、触发 shape、定位过程原文缺失。现有结论是它属于配置说明，不需要故障注入。
保真度与范围：配置说明，不注入

## 库行 2
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 `weight/faulty_requant`、`weight/param_perturb` 的 v2 版本。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `W.quant`。现象是持久权重或 scale 被重量化、扰动后，派生副本和全部读取者都受影响。根因链是持久参数区域被修改后未同步恢复。具体触发 shape、定位过程和修复步骤原文缺失。
保真度与范围：持久权重/scale；覆盖派生副本与全部读取者

## 库行 3
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 `activation_mismatch/swiglu_divergence`，并保留配置说明。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `A.precision`。现象是 SwiGLU 分支出现数值差。边界原文明确“不是所有模型都有该调用”，因此只能对实际存在 gate 分支的模型生效。根因、完整触发 shape、定位过程和修复方式原文缺失。
保真度与范围：SwiGLU分支数值差；不是所有模型均有该调用

## 库行 4
来源：yellow12；机制说明（原始根因细节未补齐）
名称为量化校准数据集分布。场景为 Qwen3.8 A3 TP2 推理，错误类别属于配置项。现象是校准数据分布会影响量化参数，但它不是运行时故障。根因链、触发条件、定位过程和修复方式原文缺失。
保真度与范围：校准数据分布影响，非运行时故障

## 库行 5
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 GPT-NeoX RoPE 能力缺失。场景为当前 A3 不适用，错误类别为功能缺失。现象是当前实现不具备 GPT-NeoX 形态的 RoPE 能力。根因、触发条件、定位过程和修复方式原文缺失。
保真度与范围：功能缺失，不是可注入故障

## 库行 6
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 `22.wrong_row`。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `I.address`。现象是错误 cos/sin 行。边界明确为不复现超过 4096 长度的缓存不足。根因链、定位过程和修复方式原文缺失。
保真度与范围：真实融合RoPE位置>=4096截断读4095；8K专用部署；非旧22代理。

## 库行 7
来源：originals1124；原始故障描述/新增设计
目标是复现“某个专家本应处理的一部分 token，其贡献在最终合并时被错误丢弃”。注入点选在真正参与合并的路由权重上，按本次 dispatch 批次的容量，把超出容量的路由权重置零，首版不重新归一化；保留原 dispatch 与专家计算，只改最终合并的贡献，便于把数据错误与通信、布局错误分开。触发条件是容量因子大于 0 且至少一条路由超容量，否则记“条件未触发”。
保真度与范围：现象：贡献丢失；dense模型无MoE超容量

## 库行 8
来源：originals1124；原始故障描述/新增设计
目标是复现“有效 token 在去 padding／重排时被 padding 数据替换”。注入点在 allgather 完成之后、恢复索引被消费之前，把一个有效输出位置的 restore_idx 临时指向本次布局中已初始化的 padding 行，保持索引长度、dtype、合法范围与 collective 尺寸不变；前置条件是 CP 已启用且本次请求确实产生 padding，否则记不适用。
保真度与范围：现象：有效激活行被零/padding替换；不证明CP restore索引错误

## 库行 9
来源：originals1124；原始故障描述/新增设计
模式名称“离群值饱和”；故障原因“激活值中存在极少数极大值，量化后被截断”；影响“胡言乱语、重复输出”；分类 量化 / msmodelslim / 量化算法；真实性“已构造”
保真度与范围：须证明真实scale除法及clip；仅改变反量化乘数不等价

## 库行 10
来源：originals1124；原始故障描述/新增设计
模式名称“离群值数值挤压”；故障原因“离群值数值过大导致 scale 过大，以至于正常数值精度被压缩，分辨率严重不足，极端情况下可能直接数值截断为 0”；影响“胡言乱语、重复输出”；真实性“已构造”
保真度与范围：须观测共享/增大scale造成的量化分辨率降低

## 库行 11
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 `activation/faulty_requant`。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `A.quant`。重量化语义和真实消费者由黄区确认。现象、根因链、触发 shape、定位过程和修复方式原文缺失。
保真度与范围：重量化语义及真实消费者由黄区确认

## 库行 12
来源：row12_original；原始故障描述/新增设计
12	token词表映射坍塌	量化误差导致logits分布异常，lm_head被错误量化导致 Token 映射重叠；	频繁出现无关词	推理	精度错误	Logits熵值检查	暂无	是	暂无	篡改特定Token ID对应的权重向量	"1、关键层量化的误差累计
lm_head前的tensor有极大值"
保真度与范围：已找回Token词表映射坍塌原文；按已批准lm_head v2改写指定权重行，不宣称复刻全部量化链。

## 库行 13
来源：originals1124；原始故障描述/新增设计
模式名称“MoE 专家路由偏移”；故障原因“量化噪声导致 Router 算出的概率分布发生偏移，选择了错误的专家”；影响“下游评测不达标”；真实性“可构造”
保真度与范围：须观测router概率、top-k与真实路由；加噪不等于专家改变

## 库行 14
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 `kv_rope_quant_loss` 的 v3 版本，定义为 Qwen3.8 full-attention K cache 在 RoPE 之后发生量化精度损失。场景为 0.26 R6 A3 TP2 推理，错误类别为 `K.precision`。真实 key cache 的 shape 为 `[8568,128,2,256]`，dtype 为 bf16，stride 为 `[65536,512,256,1]`，每个 slot 为 1024 字节，每个 rank 有 16 个 full-attention 层。
保真度与范围：KV持久性按请求/页代际恢复

## 库行 15
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 `15.alias_detach`，B 档 ND 别名断开。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `M.storage`。现象是 ND 别名断开。边界明确为没有私有格式触发条件。根因链和定位过程原文缺失。
保真度与范围：ND别名断开现象；无私有格式触发条件

## 库行 16
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 `conv2d_compute_downcast` 扩展到 Conv3d。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `O.precision`。边界要求只读真实输入和权重，Conv2d 原语不能直接套到 3D。现象、根因、完整触发 shape 和修复方式原文缺失。
保真度与范围：低精度卷积重算需只读真实输入和权重；Conv2d原语不能直接套3D

## 库行 17
来源：originals1124；原始故障描述/新增设计
目标是复现“转置卷积 padding 错误造成的空间尺寸与位置变化”。注入点在实际执行的 conv_transpose2d 或 ConvTranspose2d.forward，只把 padding_h 加 1，固定 kernel、stride、dilation、output_padding、groups 与 dtype；在其他参数不变时输出高减少 2，再分别记录下游 view 报错与正常返回但结果错误两类后果。
保真度与范围：仅空间位置/边界误差同类现象；不等价于ConvTranspose输出高度减2

## 库行 18
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 `18.api_half`。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `A.perturb`。当前 `api_half` 只缩放单个元素，不是 FP16 强转原机理。现象、根因、定位过程和修复方式原文缺失。
保真度与范围：当前api_half只缩放单元素，非FP16强转原机理

## 库行 19
来源：originals1124；原始故障描述/新增设计
模式名称“浮点数累加序不当”；故障原因“累加序实现不一致，如二分累加对比顺序累加，导致精度差异，如未设置 export CLOSE_MATMUL_K_SHIFT=1 时会有计算误差，具体可能是在 router 选择时容易出现较大偏差，导致评分下降”；影响“模型在某些推理任务上下游评分下降”；真实性“可构造”
保真度与范围：有限微扰不证明累加顺序改变；实测变体单列

## 库行 20
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 `20.buffer_substitute`，黄区另有 `operator_input_precision_transform`。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `M.storage` 和 `A.precision`。现象是输入内容被替换。边界明确为不声称原 kernel 地址槽错误，降低精度属于另一能力。
保真度与范围：输入内容替换；不声称原kernel地址槽错误。降精度为另一能力

## 库行 21
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 `param_perturb`，按区域寿命选择 v1 或 v2。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `W.perturb`。边界要求：修改 weight、scale 等持久参数时必须使用 v2，不能用 v1 局部恢复。现象、完整触发条件和定位过程原文缺失。
保真度与范围：若改weight/scale等持久参数必须v2，不能v1局部恢复

## 库行 22
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 `22.wrong_row`。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `I.address`。现象是错位置行代理。边界要求核对真实 rotary 消费者。根因链、触发 shape、定位过程和修复方式原文缺失。
保真度与范围：错位置行代理；核对真实rotary消费者

## 库行 23
来源：originals1124；原始故障描述/新增设计
模式名称“精度溢出：数值格式精度不够导致精度溢出”；故障原因“baddbmm 公式 out=β input + α (batch1@batch2)，计算时括号内为中间变量，超出 fp16 表示范围”；影响“推理计算值为 Inf”；真实性“可构造”
保真度与范围：有限值进入消费者前变Inf；不复现baddbmm内部FP16溢出

## 库行 24
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 `exponential_perturb`，注入点为采样 site。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `R.perturb`。现象是真实采样噪声被修改，采样除法读取修改值后恢复。边界要求 temperature 大于 0、seed 固定，贪心请求作为范围负例。完整公式参数和定位过程原文缺失。
保真度与范围：修改真实采样噪声，采样除法读取后恢复

## 库行 25
来源：yellow12；机制说明（原始根因细节未补齐）
名称为黄区独立 HCCL 工具。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `C.comm`。现象是独立通信通道被改写。边界明确为不能伪装成模块 v1 适配器。根因、定位过程和修复方式原文缺失。
保真度与范围：独立通信通道；不能伪装成模块v1适配器

## 库行 26
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 `26.fia_destination`。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `M.storage`。现象是 FIA 数据写入真实 residual。边界明确为不声称 kernel 真实越界。根因、定位过程和修复方式原文缺失。
保真度与范围：仅fia_destination；residual_stomp保持排除。

## 库行 27
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 `15.alias_detach`，B 档 ND 别名断开。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `M.storage`。边界明确为同一公共 15 能力一次登记、两库行备注。根因和定位过程原文缺失。
保真度与范围：同公共15能力一次登记，两库行备注

## 库行 28
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 `28.fia.denominator_replay`。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `S.state`。现象是分母重复贡献。边界明确为错误归约代理，不是合法 tiling 重排。根因、定位过程和修复方式原文缺失。
保真度与范围：合法query32分块引起累加/舍入差异的效果代理；不复刻B8内部切分、不宣称原根因。两行共用一机制。

## 库行 29
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 310P 特有硬件条件。场景为当前 A3 不适用，错误类别为硬件条件。现象是当前 A3 不具备 310P 条件。根因、触发条件、定位过程和修复方式原文缺失。
保真度与范围：当前A3不具备310P条件

## 库行 30
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 18 方差误差命名变体，定义为固定增益 `1/sqrt(k)` 的归一化输出代理，不是 INT 训练方差实现。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `A.quant`。
保真度与范围：固定增益1/sqrt(k)的归一化输出代理；非INTraining训练方差实现

## 库行 31
来源：yellow12；机制说明（原始根因细节未补齐）
名称为黄区 `fake/faulty_requant`。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `W.quant`。现象是重量化结果改变。边界要求与黄区重量化能力合并，按命名变体登记。根因、完整参数和定位过程原文缺失。
保真度与范围：与黄区重量化能力合并，按命名变体登记

## 库行 32
来源：yellow12；机制说明（原始根因细节未补齐）
名称为黄区 `operator_input_precision` 和 `compute_downcast` 扩展到 Conv3d。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `A.precision`。边界要求输入 cast 与内部低精度重算分别记变体，3D 和图片仍待验收。根因和定位过程原文缺失。
保真度与范围：输入cast与内部低精度重算须分别记变体；3D/图片待验收

## 库行 33
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 `33.paged_decode`。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `S.accumulate`。边界明确为 A3 实际 launch 和三形状控制未闭合，当前关闭。现象、根因和定位过程原文缺失。
保真度与范围：A3实际launch/三形状控制未闭合，关闭

## 库行 34
来源：originals1124；原始故障描述/新增设计
模式名称“矩阵乘加融合后数据格式转换精度丢失”；故障原因“MatmulAtomicAddUbFusion 打开矩阵乘法加法融合，特定 shape 下 matmul 算子在线编译和二进制的输出会有精度差距”；影响“盘古 7B 从 910B 迁移到 310P 存在精度误差”；真实性“可构造”
保真度与范围：eager没有原图融合；只复现精度差现象

## 库行 35
来源：originals1124；原始故障描述/新增设计
模式名称“浮点数累加序不当”；故障原因“attention 算子输入 shape 不一样导致 Tiling 策略并行粒度变化，输出微小差异带来精度误差”；影响“全量 4096 输入 vs 91 输入输出结果不一致”；真实性“可构造”
保真度与范围：合法query32分块引起累加/舍入差异的效果代理；不复刻B8内部切分、不宣称原根因。两行共用一机制。

## 库行 36
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 BIOS 硬件配置。场景为当前 A3 不适用，错误类别为硬件配置。现象、根因、触发条件、定位过程和修复方式原文缺失。现有范围决定是不修改 BIOS，不作为工具注入。
保真度与范围：不修改BIOS，不作为本工具注入

## 库行 37
来源：originals1124；原始故障描述/新增设计
目标是在同一重量化路径中切换舍入规则。注入点只在 activation/faulty_requant 内部的 torch.round，加 rounding_mode（nearest_even／trunc／floor／ceil），默认 nearest_even；同一调用内做 nearest_even 与目标模式的对照，把重量化影响与舍入影响分开，避免全局替换 torch.round。
保真度与范围：固定输入与scale，仅改变局部舍入，不全局替换torch.round

## 库行 38
来源：yellow12；机制说明（原始根因细节未补齐）
名称为黄区独立 HCCL 工具，定义为 Qwen3.8 TP allreduce 的 `quantBits=8` 量化误差。场景为 0.26 R6 A3 TP2 推理，错误类别为 `C.quant`。量化流程是对当前 sendBuf 按 absMax 做 int8 量化再反量化，qMax 为 127，qMin 为 -128，步长为 absMax/127，执行四舍五入、截断和反量化，再调用真实 allreduce。
保真度与范围：独立HCCL通道；引用黄区结论

## 库行 39
来源：originals1124；原始故障描述/新增设计
模式名称“累加器溢出”；故障原因“矩阵乘法中间结果超过硬件累加器表示范围”；影响“输出出现 NaN 或 Inf，导致推理进程崩溃或结果全为零”；真实性为空，分类 量化
保真度与范围：需真实非有限结果才覆盖溢出；有限误差只能说明精度损失

## 库行 40
来源：yellow12；机制说明（原始根因细节未补齐）
名称为 `kv_update_misdirect` 的 v3 版本，定义为 Qwen3.8 full-attention K cache 的 KV 更新写错位置。场景为 0.26 R6 A3 TP2 推理，错误类别为 `K.address`。污染应在请求后续 token 生效，释放和重建边界能够恢复。完整触发 shape 和定位过程原文缺失。
保真度与范围：污染在请求后续token生效，释放/重建边界恢复

## 库行 41
来源：yellow12；机制说明（原始根因细节未补齐）
名称为公共 `20.buffer_substitute`。场景为 Qwen3.8 A3 TP2 推理，错误类别为 `M.storage`。现象是同公共 20 的输入覆盖，一次登记、两个库行备注。根因、定位过程和修复方式原文缺失。
保真度与范围：负责人本轮明确映射41.tail_column；旧台账41→20作废。
