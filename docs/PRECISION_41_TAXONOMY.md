# 41 条精度故障分类体系与保真度权威口径说明

范围为 Precision 的 41 条需求。行号来自[原始台账](v1.1-20261206/entry-audit-20261207/fault-contracts-41.source.json)。对外汇报先说行号和实际分支，再给保真度及证据范围。Effects 不进入这套计数。

## 四个独立问题

| 问题 | 口径 | 权威来源与用法 |
|---|---|---|
| 何时交付 | 5 大工程批次 | [PLAN-v1 §2.3](PLAN-v1.md) 的验收顺序。批次 5 内部按 5a、5b、5c 推进。范围项单列。 |
| 首次错误属于哪类计算 | 16 类计算机理 | [implementation_map.PRIMARY](../tools/service_validation/implementation_map.py) 每行唯一主标签。SECONDARY 按实际变体追加已有标签。多选不增加行数。 |
| 复现到什么程度 | 5 档机理保真度 | 按被破坏的对象、时序和真实首读关系定级。主行只计一次，核内子例单列。 |
| 在哪里绑定 | 18 个语义 Role | [service_catalogue.ROLES](../fault_injection/b3/service_catalogue.py) 约束生产者、注入时机、首读者与恢复。运行时由 Contract 选 Role，再经四维绑定解析成一个 CompositePlan / CompositeSession。 |

**批次顺序**　1 量化投影，2 归一化与位置，3 缓存与状态，4 专家与路由，5a 计算与采样，5b 注意力与布局，5c 视觉与通信。41 在第 4 批后补验，机理仍是存储内容损坏。20 文本归 1，图像变体随 5c。7 的两种贡献丢失同属第 4 批。范围项不另起第 6 批。

**主标签**　下表主标签列列全 16 种。例如 14 主标签为操作数精度损失，`key_post_int4` 另标数值编码与重量化。19 主标签为归约与分区错误，`reverse_bf16` 另标中间精度与溢出。8 个 capability_family 只作说明，扫描器的 18 个组件槽位也不参与运行时 Role 计数。`paths.capabilities` 引用物理投影族。

**角色和分支**　下表 Role 一列去重即全部 18 个语义角色。同一角色可服务多个 Contract，同一行也可按对象分成不同 Role。W12 [REGISTRY](../fault_injection/b3/bindings/registry.py) 的实际长度为 **54 条记录**，按各记录的 `names` 展开得 89 个候选。一个记录可包含多种通信或采样分支。统计时以安装包为准，不把构造器定义或候选名称当成独立角色。

## 保真度判据

| 等级 | 主行数 | 可以作出的声明 |
|---|---:|---|
| 原机理一致 | 9 | 实际受损对象、错误关系和首读时序与目标一致。仍须独立证明本次绑定及恢复。 |
| 算子边界等价近似 | 18 | 在可见算子边界构造受控的操作数或选择错误，保留对应读者。不能据此推断核内实现或现场根因。 |
| 输出效果代理 | 4 | 23、26、28、39 仅证明可见效果或替代关系，分别不证明核内溢出、越界写、softmax 内核故障或累加器损坏。 |
| 核内离线诊断 | 3 | 33、34、35。另关联 31-C 独立算子案例，零新增主行、零在线命令。 |
| 配置或部署范围外 | 7 | 1、4、5、25、27、29、36。保留历史引用，禁止替代计功。 |

**验收分母**　9 + 18 + 4 + 3 + 7 = 41。前三档合计 31 个具有运行时变体的主行。7、10、20、30、31 各多一个操作，合计 36 个公开操作槽位。普通清单 30 行、35 操作，第 8 行需独立 PCP2 声明。第 24 行两个名称随实际算法择一，第 19 行词表与门控复用同一名称。历史 `previous_seed` 不再加一。早期 `RUNTIME_ROWS` 的 28 行分母仍供旧归档使用，当前用 `NATIVE_RUNTIME_ROWS`、`TOPOLOGY_RUNTIME_ROWS` 对账。各模型按适用性与实测范围单列。

## 41 行主表

同一单元格内按对应顺序列出变体。破折号表示没有运行时 Role 或公开命令。主行类别不代表某镜像、模型或拓扑已通过实测。

| 行 | 批次 | 主标签 | 机理保真度等级 | Role | 公开操作 | 首错与边界 |
|---:|---|---|---|---|---|---|
| 1 | 范围 | 配置和制品错误 | 配置或部署范围外 | — | — | 配置 rope_scaling，需重新部署 |
| 2 | 1 | 数值编码与重量化 | 原机理一致 | `projection` | `weight.requant_bias` | 整数权重持久错码，按物理分配恢复 |
| 3 | 5a | 操作数精度损失 | 算子边界等价近似 | `shared_gate` | `activation.swiglu_precision` | SwiGLU 仅降低 Gate 精度，保留 Up |
| 4 | 范围 | 配置和制品错误 | 配置或部署范围外 | — | — | 校准分布不符，离线制品问题 |
| 5 | 范围 | 配置和制品错误 | 配置或部署范围外 | — | — | 缺失所需 RoPE 形态 |
| 6 | 2 | 索引与映射错误 | 原机理一致 | `rotary` | `rope.position_clip` | 旋转读取位置截断至既定上界 |
| 7 | 4 | 专家与路由错误 | 算子边界等价近似 | `mlp_output` / `expert_capacity` | `mlp.contribution_loss` / `moe.expert_overflow` | 有效 MLP 行贡献丢失或超容量专家贡献丢失 |
| 8 | 5b | 索引与映射错误 | 原机理一致 | `residual_destination` | `pcp.restore_padding` | PCP2 恢复索引错读已初始化的填充行 |
| 9 | 1 | 数值编码与重量化 | 算子边界等价近似 | `projection` | `quant.saturation` | 缩小编码步长，引入饱和 |
| 10 | 1 | 数值编码与重量化 | 算子边界等价近似 | `projection` | `quant.batch_scale_crowding` / `quant.scale_overestimate` | 同批共享尺度或逐行高估后重编码 |
| 11 | 1 | 数值编码与重量化 | 算子边界等价近似 | `projection` | `quant.activation_requant` | 仅目标读者实收错误激活码 |
| 12 | 5a | 数值编码与重量化 | 算子边界等价近似 | `vocabulary` | `lm_head.vocabulary_collapse` | 词表行量化坍塌，验证分片及汇聚 |
| 13 | 4 | 专家与路由错误 | 算子边界等价近似 | `expert_routing` | `moe.router_round` | 选择前舍入路由分数，TopK 可能不变 |
| 14 | 3 | 操作数精度损失 | 原机理一致 | `main_cache` | `kv.key_quant.int4.token_post` | 旋转后 K 降精度，MLA 按联合布局 |
| 15 | 3 | 存储别名错误 | 原机理一致 | `alias` | `attention.alias_write_loss` | 原状态别名更新丢失 |
| 16 | 5c | 操作数精度损失 | 算子边界等价近似 | `image_patches` | `vision.compute_precision` | 卷积操作数精度降低 |
| 17 | 5c | 计算几何参数错误 | 算子边界等价近似 | `image_patches` | `vision.spatial_padding` | Conv3d 非对称补边，仅限实测几何 |
| 18 | 2 | 归一化计算错误 | 原机理一致 | `norm` | `norm.output_gain` | 归一化输出缩放错误 |
| 19 | 5a | 归约与分区错误 | 算子边界等价近似 | `head_reduction` | `lm_head.accumulation_precision` | 逆序合并 BF16 部分积，词表或门控 |
| 20 | 1 / 5c | 输入来源错误 | 算子边界等价近似 | `projection` / `image_patches` | `projection.input_buffer_swap` / `vision.image_previous` | 同请求文本行或同图像补丁错用前驱输入 |
| 21 | 1 | 尺度损坏与传递错误 | 原机理一致 | `projection` | `weight.scale_corruption` | 权重尺度损坏，连同派生 FP32 恢复 |
| 22 | 2 | 索引与映射错误 | 原机理一致 | `rotary` | `rope.position_row_swap` | 旋转位置读错行 |
| 23 | 5a | 中间精度与溢出 | 输出效果代理 | `projection_output` | `projection.nonfinite` | 投影输出写正无穷，可能被 softcap 截断 |
| 24 | 5a | 采样随机性错误 | 算子边界等价近似 | `sampler` | `sampling.repeat_counter` / `sampling.exponential_noise` | 采样计数器复用或指数噪声变化 |
| 25 | 范围 | 通信数据错误 | 配置或部署范围外 | — | — | 独立 HCCL 工具范围，不以 38 替代 |
| 26 | 5b | 写入目的错误 | 输出效果代理 | `residual_destination` | `attention.destination_misdirect` | 私有残差实参错位，未写越界地址 |
| 27 | 范围 | 存储别名错误 | 配置或部署范围外 | — | — | 重复第 15 行，不再导出 |
| 28 | 5b | 归约与分区错误 | 输出效果代理 | `attention_key_mass` | `attention.denominator_proxy` | 重算可见键质量并替换门控前结果 |
| 29 | 范围 | 配置和制品错误 | 配置或部署范围外 | — | — | 特定硬件条件，未开放 |
| 30 | 2 | 归一化计算错误 | 算子边界等价近似 | `norm` | `norm.variance_over` / `norm.variance_under` | 归一化方差上偏或下偏 |
| 31 | 1 | 尺度损坏与传递错误 | 算子边界等价近似 | `projection` | `quant.previous_token_scale` / `quant.scale_transfer_corruption` | 尺度传递错误，固定倍率与前驱错配分列 |
| 32 | 5c | 操作数精度损失 | 算子边界等价近似 | `image_patches` | `vision.input_quant` | 视觉补丁输入低精度往返 |
| 33 | 5b | 归约与分区错误 | 核内离线诊断 | — | — | 分页解码核内累加 |
| 34 | 5a | 中间精度与溢出 | 核内离线诊断 | — | — | 图融合内部精度差异 |
| 35 | 5b | 归约与分区错误 | 核内离线诊断 | — | — | 注意力输入形状改变 tiling 和并行粒度，影响浮点累加顺序 |
| 36 | 范围 | 配置和制品错误 | 配置或部署范围外 | — | — | BIOS 部署配置 |
| 37 | 1 | 数值编码与重量化 | 算子边界等价近似 | `projection` | `quant.rounding_bias` | 固定尺度，修改编码舍入方向 |
| 38 | 5c | 通信数据错误 | 算子边界等价近似 | `tp_local_quant_sum` | `comm.allreduce_quant.entry` | TP SUM 前本地量化往返 |
| 39 | 5a | 中间精度与溢出 | 输出效果代理 | `matmul_inputs` | `matmul.accumulation_range` | 有限部分积抵消输入，未改累加寄存器 |
| 40 | 3 | 写入目的错误 | 算子边界等价近似 | `main_cache` | `kv.misdirect.in_block` | 同页写错槽，按真实地址对核读 |
| 41 | 4 后补验 | 存储内容损坏 | 原机理一致 | `main_cache` | `kv.tail_corruption` | 发布后缓存尾列破坏，读后恢复 |

## 第 31 行的四个证据对象

依据 [PLAN-v1 第 31 行增量](PLAN-v1.md)、[决策记录](v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20/decisions.md) 和 [31-C 案例](v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20/operator-cases.json)。均归第 1 批、尺度损坏与传递错误。主表第 31 行的等级只统计现有公开变体。

| 变体 | 被破坏的关系 | Role、入口与保真边界 |
|---|---|---|
| 31-A | 提前反量化导致整数乘路径退化 | 目标为 `projection`。独立定义，尚无独立公开实现，不以倍率对照代验。 |
| 31-B | 同请求相邻位置的真实尺度误归属 | `projection`，`quant.previous_token_scale`，算子边界等价近似。核实生产者、位置、原码和旁读。MRv1 索引投影限本步连续行。 |
| 31-C | W13 融合量化中，SwiGLU 写回与逐行归约之间同步缺失 | 核内离线诊断。首读是同一行绝对值归约，无独立 Role 或在线命令。只取得隔离原生算子对照。 |
| F36 固定倍率对照 | 仅改变送入读者的尺度乘数 | `projection`，`quant.scale_transfer_corruption`，算子边界等价近似。源尺度和整数码保持，不能证明 31-A/B/C。 |

**证据范围单列**　代理、原生算子隔离复现、单引擎实测、四成员全量产品验收分别记录。代码可达、分支候选、服务实际命中和黄区资格分开判定。停止要求全组无残钩、需恢复的物理字节与原址一致、派生缓存失效。按[接续台账](v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20/resume-v18.md)保留原生自然波动对照，不能只凭恢复文本相同授予资格。扩展流程见[接入指南](EXTENDING_MODELS_AND_FAULTS.md)。
