# 8 月精度故障母表与算子保真度

8 月母表的 41 个编号和原名逐字保存在 [AUGUST_TITLES](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/fault_injection/b3/catalogue.py)。原名不随推理实现、硬件能力或验收结果改变。11–12 月归档只用于追溯历史证据。

## 四个独立问题

| 问题 | 口径 | 权威来源与用法 |
|---|---|---|
| 何时交付 | 5 大工程批次 | [PLAN-v1 §2.3](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/docs/PLAN-v1.md) 的验收顺序。批次 5 内部按 5a、5b、5c 推进。范围项单列。 |
| 首次错误属于哪类计算 | 16 类计算机理 | [implementation_map.PRIMARY](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/tools/service_validation/implementation_map.py) 每行唯一主标签。SECONDARY 按实际变体追加已有标签。多选不增加行数。 |
| 复现到什么程度 | 5 档机理保真度 | 按被破坏的对象、时序和真实首读关系定级。主行只计一次，核内子例单列。 |
| 在哪里绑定 | 18 个语义 Role | [service_catalogue.ROLES](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/fault_injection/b3/service_catalogue.py) 约束生产者、注入时机、首读者与恢复。运行时由 Contract 选 Role，再经四维绑定解析成一个 CompositePlan / CompositeSession。 |

**批次顺序**　1 量化投影，2 归一化与位置，3 缓存与状态，4 专家与路由，5a 计算与采样，5b 注意力与布局，5c 视觉与通信。41 在第 4 批后补验，机理仍是存储内容损坏。20 文本归 1，图像变体随 5c。7 的两种贡献丢失同属第 4 批。范围项不另起第 6 批。

**主标签**　下表主标签列列全 16 种。例如 14 主标签为操作数精度损失，`key_post_int4` 另标数值编码与重量化。19 主标签为归约与分区错误，`reverse_bf16` 另标中间精度与溢出。8 个 capability_family 只作说明，扫描器的 18 个组件槽位也不参与运行时 Role 计数。`paths.capabilities` 引用物理投影族。

**角色和分支**　下表 Role 一列去重即全部 18 个语义角色。同一角色可服务多个 Contract，同一行也可按对象分成不同 Role。W19 [REGISTRY](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/fault_injection/b3/bindings/registry.py) 的实际长度为 **58 条记录**，按各记录的 `names` 展开得 109 个候选。一个记录可包含多种通信或采样分支。统计时以安装包为准，不把构造器定义或候选名称当成独立角色。

## 保真度判据

| 等级 | 主行数 | 可以作出的声明 |
|---|---:|---|
| 原机理一致 | 8 | 实际受损对象、错误关系和首读时序与目标一致。仍须独立证明本次绑定及恢复。 |
| 算子边界等价近似 | 25 | 在可见算子边界构造受控的操作数或选择错误，保留对应读者。不能据此推断核内实现或现场根因。 |
| 输出效果代理 | 2 | 26、28 仅复现传播后果或受控替代关系。 |
| 核内离线诊断 | 0 | 仅关联 31-C 独立算子案例，零新增主行、零在线命令。 |
| 配置或部署范围外 | 6 | 1、4、5、25、29、36。保留独立编号，不计在线操作。 |

**分母**　普通清单并集 34 行、44 个操作。PCP2 单列第 8 行，合计 35/35 行、45 个精准操作。7、18、22、23、30 各两种操作，20 有四种操作，31 有三种操作。第 24 行按实际采样实现择一，兼容入口和历史变体不加数。加上 8 个通用现象，宿主同时静态列出第 24 行的两个公开名，共 54 个别名、162 个动作。配对审计模式 34 个操作按 8 月行号重排为 29 行。

## 过渡编号对照

| 11–12 月 B.3 标记 | 8 月行号与原名 | 公开操作与沿革 |
|---|---|---|
| #10a 批内挤压 | #15 大Batch下推理精度偏差 | `quant.batch_scale_crowding`，8 月 `fault15_scale_granularity`，10 月 `batch_shared_scale_v2_bf_statistics` |
| #10b 单行尺度高估 | #10 离群值数值挤压 | `quant.scale_overestimate` |
| #15 别名写丢失、#27 曾列重复 | #27 竞品实现不一致：特定私有数据排列格式 | `attention.alias_write_loss`，`fault27_alias_detach`，历史 NC1HWC0/NZ as_strided |
| #25 通信、#36 BIOS | #36 跨机器通信故障 | 旧说明撤回。#25 保留第二条确定性计算需求。 |

内部路由键保留旧拼写。公共报表按主行去重，不能从键中的数字推断主行。每行按最接近原始机理的可用变体定级，各操作另在导出中给出各自等级。

## 41 行主表

| 行 | 8 月原名 | 批次 | 主标签 | 机理保真度等级 | Role | 公开操作 | 首错与边界 |
|---:|---|---|---|---|---|---|---|
| 1 | 预设配置与实际需求不匹配 | 范围 | 配置和制品错误 | 配置或部署范围外 | — | — | 预设参数无法满足目标长度或运行需求，属部署配置 |
| 2 | 权重量化错误 | 1 | 数值编码与重量化 | 原机理一致 | `projection` | `weight.requant_bias` | 整数权重持久错码，按物理分配恢复 |
| 3 | 优化器配置与标杆不一致 | 5a | 操作数精度损失 | 算子边界等价近似 | `shared_gate` | `activation.swiglu_precision` | 训练优化器与标杆不一致可能改变门控有效精度。推理侧仅窄化 SwiGLU 的 Gate，Up 保持原值，未重训 |
| 4 | 量化矫正数据集分布与实际使用不一致 | 范围 | 配置和制品错误 | 配置或部署范围外 | — | — | 校准分布不符，离线制品问题 |
| 5 | 竞品相关功能未实现未适配 | 范围 | 配置和制品错误 | 配置或部署范围外 | — | — | 架构缺失能力需适配，无法靠在途注入补齐 |
| 6 | 代码实现逻辑错误：未考虑长序列适配 | 2 | 索引与映射错误 | 原机理一致 | `rotary` | `rope.position_clip` | 旋转读取位置截断至既定上界 |
| 7 | 参数配置错误 | 4 | 专家与路由错误 | 算子边界等价近似 | `expert_capacity`、`mlp_output` | `mlp.contribution_loss`、`moe.expert_overflow` | 容量或筛选参数错误导致专家或 MLP 行贡献缺失，分别核实派发和合并 |
| 8 | padding策略错误 | 5b | 索引与映射错误 | 原机理一致 | `residual_destination` | `pcp.restore_padding` | PCP2 恢复索引错读已初始化的填充行 |
| 9 | 离群值饱和 | 1 | 数值编码与重量化 | 算子边界等价近似 | `projection` | `quant.saturation` | 缩小编码步长，引入饱和 |
| 10 | 离群值数值挤压 | 1 | 数值编码与重量化 | 算子边界等价近似 | `projection` | `quant.scale_overestimate` | 逐行高估动态尺度后重编码，零码比例上升 |
| 11 | 关键层/敏感算子精度坍塌 | 1 | 数值编码与重量化 | 算子边界等价近似 | `projection` | `quant.activation_requant` | 仅目标读者实收错误激活码 |
| 12 | token词表映射坍塌 | 5a | 数值编码与重量化 | 算子边界等价近似 | `vocabulary` | `lm_head.vocabulary_collapse` | 本地词表动态选行，INT8 残差量化碰撞。核对分片、汇聚和逐字节恢复 |
| 13 | MoE 专家路由偏移 | 4 | 专家与路由错误 | 算子边界等价近似 | `expert_routing` | `moe.router_round` | 选择前舍入路由分数，TopK 可能不变 |
| 14 | KV Cache量化位置编码信息丢失 | 3 | 操作数精度损失 | 原机理一致 | `main_cache` | `kv.key_quant.int4.token_post` | 旋转后 K 降精度，MLA 按联合布局 |
| 15 | 大Batch下推理精度偏差 | 1 | 数值编码与重量化 | 原机理一致 | `projection` | `quant.batch_scale_crowding` | 同一步至少两个有效请求真实共享 amax/127，重编 INT8 送入 QMM |
| 16 | 低精度误差累积 | 5c | 操作数精度损失 | 算子边界等价近似 | `image_patches` | `vision.compute_precision` | 视觉 Linear、Conv2d 或 Conv3d 的输入、权重和可用偏置转 FP16 并截尾后参与真实乘加，局部误差沿视觉塔累积，未修改硬件内部累加器 |
| 17 | 代码实现逻辑错误：padding策略实现错误 | 5c | 计算几何参数错误 | 算子边界等价近似 | `image_patches` | `vision.spatial_padding` | 根据 Conv2d 或 Conv3d 的核、步幅、原始填充与膨胀动态左上补零，按需裁去右下边缘，保留输出网格及时间轴 |
| 18 | 确定性计算未实现 | 2 | 归一化计算错误 | 算子边界等价近似 | `norm` | `norm.output_gain`、`norm.split_reduce` | 真实 RMS 输入分块 BF16 归约与分立逆平方根。固定顺序不承诺随机性，旧增益操作仅为输出效果代理 |
| 19 | 浮点数累加序不当 | 5a | 归约与分区错误 | 算子边界等价近似 | `head_reduction` | `lm_head.accumulation_precision` | 逆序合并 BF16 部分积，词表或门控 |
| 20 | 硬件导致算子不支持未拦截 | 1 / 5c | 输入来源错误 | 算子边界等价近似 | `image_patches`、`projection` | `projection.input_buffer_swap`、`projection.input_fp16_cast`、`vision.image_previous`、`vision.operand_quant` | 浮点层执行 FP16 乘法，W8A8 层窄化激活后重新动态量化送原生 QMM。文本和图像前驱替换均为传播代理。视觉全操作数逐张量对称伪量化支持 2、4、8 位，默认 4 位，各自独立定标，持久参数只读 |
| 21 | NPU适配引入额外参数 | 1 | 尺度损坏与传递错误 | 原机理一致 | `projection` | `weight.scale_corruption` | 适配新增的 weight_scale 及已物化的 weight_scale_fp32 直接参与反量化，原址损坏并逐副本按字节恢复 |
| 22 | tensor下标超出数值范围 | 2 | 索引与映射错误 | 算子边界等价近似 | `rotary` | `rope.offset_wraparound`、`rope.position_row_swap` | 按实际表行字节步长模拟有符号 16 位乘法翻转，负偏移重定位到表内。小下标不变。未分配超过 2 GiB 的相位表，旧错行仍为输出效果代理 |
| 23 | 精度溢出：数值格式精度不够导致精度溢出 | 5a | 中间精度与溢出 | 算子边界等价近似 | `projection_output` | `projection.fp16_overflow`、`projection.nonfinite` | R20 按每行真实绝对峰值与符号构造有限因子，做真实 FP16 baddbmm，FP32 对照有限，窄结果上溢。核验同号无穷或软截断后的 ±cap。旧首列代理保留 |
| 24 | 算子实现精度不一致：指数函数精度实现错误 | 5a | 采样随机性错误 | 算子边界等价近似 | `sampler` | `sampling.exponential_noise`、`sampling.repeat_counter` | 指数噪声除数改变为边界近似，复用计数器仅代理采样后果，均未重写指数核 |
| 25 | 确定性计算未实现 | 范围 | 归约与分区错误 | 配置或部署范围外 | — | — | CANN V19 R22 的 ReduceScatter 在三卡及以上因 (a+b)+c ≠ a+(b+c) 出现跨卡求和次序差异。案例中 HCCL 支持确定性计算，LCCL 不支持，归独立 HCCL 集合通信工具 |
| 26 | 越界读写：内存踩踏覆盖 | 5b | 写入目的错误 | 输出效果代理 | `residual_destination` | `attention.destination_misdirect` | 私有残差实参错位，未写越界地址 |
| 27 | 竞品实现不一致：特定私有数据排列格式 | 3 | 存储别名错误 | 算子边界等价近似 | `alias` | `attention.alias_write_loss` | 私有布局转视图后别名断开，副本写入未回到同代原状态。未重造 NC1HWC0 或 NZ 布局 |
| 28 | tiling切分策略的逻辑异常 | 5b | 归约与分区错误 | 输出效果代理 | `attention_key_mass` | `attention.denominator_proxy` | 重算可见键质量并替换门控前结果 |
| 29 | 精度溢出：特定硬件数值格式导致精度溢出 | 范围 | 配置和制品错误 | 配置或部署范围外 | — | — | 特定硬件条件，未开放 |
| 30 | 边界值异常 | 2 | 归一化计算错误 | 算子边界等价近似 | `norm` | `norm.variance_over`、`norm.variance_under` | 归一化方差上偏或下偏 |
| 31 | 融合算子反量化位置不当 | 1 | 尺度损坏与传递错误 | 原机理一致 | `projection` | `quant.early_dequant`、`quant.previous_token_scale`、`quant.scale_transfer_corruption` | 31-A 提前解码两路 INT8，BF16 乘积进入真实读者。等级仅指算术路径，未更改图优化器 |
| 32 | 输入数据类型强转低精丢失 | 5c | 操作数精度损失 | 算子边界等价近似 | `image_patches` | `vision.input_quant` | 仅视觉补丁输入做 E4M3FN 往返，权重和偏置保持原值 |
| 33 | tiling切分策略不同分支处理精度不一致 | 5b | 归约与分区错误 | 算子边界等价近似 | `attention_key_mass` | `attention.paged_blocksize_tiling` | R30 原生 FIA 按请求解码，私有原页宽与 192 页宽保留相同历史，只传递对照与服务逐位相同的真实差值 |
| 34 | 矩阵乘加融合后数据格式转换精度丢失 | 5a | 中间精度与溢出 | 算子边界等价近似 | `projection` | `matmul.fused_cast_boundary` | R31 有偏置时用实际偏置作加数，无偏置时按 K 分段取尾段乘积。仅当 FP32 相加晚转吻合原生、首段早转恰差 1 BF16 ULP 才交付，不推断图融合已开启 |
| 35 | 浮点数累加序不当 | 5b | 归约与分区错误 | 算子边界等价近似 | `attention_key_mass` | `attention.query_shape_tiling` | R32 原生 FIA 或无压缩滑窗 MLA 连续因果预填按至多 91 行分段，保持逐行可见前缀。与整段同值时跳过，未观测核内指令顺序 |
| 36 | 跨机器通信故障 | 范围 | 通信数据错误 | 配置或部署范围外 | — | — | 跨机通信由独立工具验证，38 的本地精度误差不替代 |
| 37 | 浮点 round 舍入方式处理与GPU不一致 | 1 | 数值编码与重量化 | 原机理一致 | `projection` | `quant.rounding_bias` | 保留真实动态尺度，将可复算的最近舍入换为 floor，原 QMM 消费新码。未声称所有 GPU 按 floor 舍入 |
| 38 | 通信算子精度误差 | 5c | 通信数据错误 | 算子边界等价近似 | `tp_local_quant_sum` | `comm.allreduce_quant.entry` | TP SUM 前本地量化往返 |
| 39 | 累加器溢出 | 5a | 中间精度与溢出 | 算子边界等价近似 | `matmul_inputs` | `matmul.accumulation_range` | 有限 BF16 对冲操作数触发实际矩阵乘的非有限中间累加。核内寄存器位置和微指令顺序不可见 |
| 40 | KV Cache 更新路径中的物理线性地址精度丢失 | 3 | 写入目的错误 | 算子边界等价近似 | `main_cache` | `kv.misdirect.in_block` | 物理线性地址有效位不足可使两个更新槽混叠。受控地写入同页另一合法槽，未截断硬件指针 |
| 41 | 算子内存越界 | 4 后补验 | 存储内容损坏 | 算子边界等价近似 | `main_cache` | `kv.tail_corruption` | 校验槽与池的 data_ptr 相同。真实 KV 物理页已发布尾列原址清零，原生核读后按字节恢复。仅限合法映射，无野地址访问 |

## 第 31 行的四个证据对象

依据 [PLAN-v1 第 31 行增量](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/docs/PLAN-v1.md)、[决策记录](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20/decisions.md) 和 [31-C 案例](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20/operator-cases.json)。均归第 1 批、尺度损坏与传递错误。主表第 31 行的等级只统计现有公开变体。

| 变体 | 被破坏的关系 | Role、入口与保真边界 |
|---|---|---|
| 31-A | 提前反量化导致纯整数乘路径退化 | `projection`，`quant.early_dequant`。取同一目标有效行的原 INT8 码和逐行、逐列尺度，先解码成 BF16 再矩阵乘。只选W8 线性层，不解包 W4 专家。 |
| 31-B | 同请求相邻位置的真实尺度误归属 | `projection`，`quant.previous_token_scale`，算子边界等价近似。核实生产者、位置、原码和旁读。MRv1 索引投影限本步连续行。 |
| 31-C | W13 融合量化中，SwiGLU 写回与逐行归约之间同步缺失 | 核内离线诊断。首读是同一行绝对值归约，无独立 Role 或在线命令。只取得隔离原生算子对照。 |
| F36 固定倍率对照 | 仅改变送入读者的尺度乘数 | `projection`，`quant.scale_transfer_corruption`，算子边界等价近似。源尺度和整数码保持，不能证明 31-A/B/C。 |

**证据范围单列**　代理、原生算子隔离复现、单引擎实测、四成员全量产品验收分别记录。代码可达、分支候选、服务实际命中和黄区资格分开判定。停止要求全组无残钩、需恢复的物理字节与原址一致、派生缓存失效。按[接续台账](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20/resume-v18.md)保留原生自然波动对照，不能只凭恢复文本相同授予资格。扩展流程见[接入指南](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/docs/EXTENDING_MODELS_AND_FAULTS.md)。
