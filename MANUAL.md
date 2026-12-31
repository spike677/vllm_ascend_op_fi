# 双线部署、验证与恢复手册

> 同名开发版本也要核对安装实现摘要。当前 main 的 [cfe.cnf](cfe/cfe.cnf) 保留 W18 的全部 52 个宿主段，扩展到 54 个，[映射 JSON](cfe/pfi_aliases.json) 由清理后的源码构建导出。部署冻结包时请始终取自该包的 `cfe/`，不要混用不同构建的 JSON。下文的开发提交号仅用于追溯各冻结包。

[项目首页](README.md) · [安装](#install) · [精准配置](#precision) · [串行切换](#cycle) · [轻量部署](#effects) · [全员回执](#receipts) · [宿主接入](#host) · [版本校验](#versions)

> 仅在隔离实例使用合成测试流量。注入影响整个实例。未确认全组恢复时保持隔离，保留原代回执。

<a id="w14"></a>
<a id="w16"></a>
<a id="w17"></a>
<a id="w18"></a>
<a id="w19"></a>

## W19 现场复验

普通清单并集覆盖 34 个主行、44 个精准操作。PCP2 另加第 8 行，合计 35/35 行、45 个精准操作。第 24 行按实例择一，宿主静态表同时保留两个采样名。46 个精准短名与 8 个通用短名合计 54 个别名、162 个动作。 CLI 操作名与宿主短名沿用既有拼写。静态候选按量化 Q4、Q4 BF16、V4.1、Muse BF16、Muse W8A8 顺序分别为 42、32、43、30、40。V4.1 纯语言部署另排除 5 个图像入口，余 38 项。现场以实测清单与本轮许可为准。

### 视觉投影与缓存复验

`image_patches` 只绑定声明的视觉投影及其首读者。对同一张 PNG 做三次独立的单 token 对话请求，固定请求内容、随机种子、模型与前端。基线请求后执行 `dcat inject vision.compute_precision`，再发图并执行 `dcat query vision.compute_precision`。调用 `dcat clean vision.compute_precision` 后再次发图。换成下表其他名称时也按此顺序操作。无图、直接复用嵌入、只查询和预热均不能证明命中。

| 行 | 公开名 | 核对内容 |
| --- | --- | --- |
| 16 | `vision.compute_precision` | Linear、Conv2d 或 Conv3d 的输入、权重与可用偏置临时转 FP16 并截尾，结果回原类型 |
| 17 | `vision.spatial_padding` | 根据实际卷积核、步幅、原填充与膨胀算出左上补零量，必要时裁掉右下边缘，输出网格和时间轴不变 |
| 20 | `vision.image_previous` | 同图相邻补丁替换，禁止跨图取前驱 |
| 20 | `vision.operand_quant` | 各操作数按独立最大绝对值对称伪量化，原语支持 2、4、8 位，静态默认 4 位 |
| 32 | `vision.input_quant` | 只有输入做 E4M3FN 往返 |

启停前排空请求，框架同步失效前缀及编码器缓存。逐秩核对消费计数、`hooks == 0`、`bytes_verified` 与恢复卷积输出。使用 msProbe 时，按原始执行顺序分别找 Module 和 Functional 的首差。模块输入要保持一致，Functional 实参按上表变化。报告同时记录请求内的首个 Prefill 和探针的全局步号。文本相同不足以判定未命中，文本不同也不能单独判定成功。

### 87 快速复验

- V4.1 关闭融合后，以多 token 预填和并发解码触发不同通信分支。先对 `moe.expert_overflow` 执行一次完整注入与停注，再单独测 `moe.router_round`。核对各秩 `consumed` 下的 `all_to_all_v`、`mc2`，分别记录 `calls`、`changed`。实际选路由框架和负载决定。只有前者的 `non_self_inverse.witness` 能证明两次置换没有回到原槽。容量内的单 token 解码可能没有溢出，须让多个有效行集中到同一专家。
- Muse TP4 用一个未缓存的 3500 token 请求做短对照，再换新前缀发至少 4608 token，生成 4 个 token。核对各秩各全局层的 `details[path]`。保留两次查询回执并执行 `clean`。停注后再次发相同输入，检查恢复回执、四类资源和服务可用性。

标准全局 FIA 的 Split-KV 分界受每秩 Q 头数、布局、内核版本和负载影响。128/192 页宽的 BNSD 路径中，16Q/1KV 常在有效历史 > 2048 时出现差值，8Q/1KV（Muse 32Q、TP4）可能要 > 4096。建议输入至少 4608 token，并保留解码空间。以上数值用于选择测试长度，产品不按头数或长度硬判命中。

逐层核对 `details[path]` 的 `q_heads`、`kv_heads`、`query`、`history`、`original`、`alternate` 和 `requests`。合批时 `max_history` 给出最长历史，`paired_requests` 统计真正完成两支复算的请求。若 `anchored > 0` 且 `differences = 0`，已进入 FIA 但两支同值。若二者没有共同变化元素，记 `NO_TILING_DELTA` 并返回原值。未捕获 FIA 读者单列 `FIA_READER_ABSENT`。每层分别保留最近一次命中与跳过，以及累计次数。

普通 TP SUM 对本秩 BF16 部分和按峰值除以 127 量化，按最近偶数舍入，再以 BF16 交给原生规约。A5 启用量化通信时，Q4、V4.1 与 Muse 共用 `a5_comm.Wire`，只在首次发送前替换私有消息。MXFP8 保留块指数，INT8 向零收粗原生码，求尺度的 MAX 保持不动。核对 `before_send` 和原生结果的首读，量化引擎退回普通规约时单列。

### 实卡触发条件与读者回执

先在隔离的 eager 实例按同包清单和实际能力授权，再对单项执行 `dcat "show <操作名>"`、`dcat "inject <操作名>"`、业务请求、`dcat "query <操作名>"`、`dcat "clean <操作名>"`。对照同一输入的基线与停注结果。四类资源 hooks、owners、leases、bindings 都应归零，要求全员恢复回执。输出文本相同也可能存在内部精度差。

| 操作 | 首次复验建议 | 命中判据 |
|---|---|---|
| `attention.paged_blocksize_tiling` | 标准全局 FIA，建议单请求至少 4608 token，再生成 4 token | 真实解码历史超过 192。保持因果历史，私有页宽 128 与 192 稳定复算，控制与服务一致的元素出现差异并实收 |
| `attention.query_shape_tiling` | 标准全局 FIA，单请求 4096 token 连续因果预填 | 每段至多 91 行，每一行仍可见相同前缀，核对真实整段与分段输出及首读 |
| `matmul.fused_cast_boundary` | BF16 或 W8A8 单目标投影 | 晚转与原生输出相同，早转相差恰 1 BF16 ULP。可使用真实偏置 |
| `rope.offset_wraparound` | 连续文本 1025 token，按真实行步长复核阈值 | 字节偏移首次到达 32768 时出现补码符号翻转。阈值内不改变，供体始终在表内 |
| `projection.fp16_overflow` | 短请求，按行核对选列 | 正负峰值同号上溢，FP32 对照有限，软截断核对 ±cap。零行跳过 |

两条 Tiling 命令均覆盖已审的标准全局 FIA。第 35 行还支持未压缩的滑窗 MLA，沿用原始 sink。QSA 仅接受 128 页宽，联合稀疏预填探针同值。MLA 多页宽解码未观察到差值。A5 量化分页未认证。单页或同值记 `NO_TILING_DELTA`。有效步未达条件时不要把 HTTP 200 当作命中。条件满足且无拒绝、失败时，以实际差值和首读记录验收。短请求、批量和不同执行布局可能没有可见差异。

W8A8 层对有效行执行 `BF16 → FP16 → BF16`，沿用原动态量化参数重编码码值和尺度，保留原生 `npu_quant_matmul`。BF16 线性层直接执行 FP16 矩阵乘。 W8A8 的整数码及尺度未改变时，`NO_NUMERICAL_CHANGE` 表示已消费但不计命中。

线性投影按实际调用解释 `x2_offset` 和偏置。反量化使用 `(w.float() - offset) * weight_scale`，按原输出语义加一次偏置。#34 有浮点偏置时比较乘积与偏置相加前后的 BF16 转换，无偏置时用分段乘积。只交付晚转对齐原值、早转相差 1 ULP 的结果。

`rope.offset_wraparound` 用相位表实际行字节步长 `d` 计算有符号 16 位偏移。在 `p × d < 32768` 时原样查表。负偏移重定位后按步长向下整除，再裁入合法表行。支持 `0 < d <= 32768`，M-RoPE 的图像坐标和非递增请求段保持原值，同行批次中独立的连续文本照常处理。 对整除步长，首次翻转位置从零计为 `32768 // stride_bytes`。非整除时要向上取整，例如 192 字节在位置 171 翻转。常见 32–512 字节行对应 64–1024 token 阈值，从位置 0 发送 `>= 1025` 个连续文本 token 可跨过这组阈值。

五份标准清单均在 `layer_roles.pcp` 声明 #8，与 #26 复用 `residual_destination` 角色。`ReplicaDiscovery` 按 DP 引擎、TP 与 PCP 实际有序成员核验二维分组，组内独立验证汇聚和恢复索引。`PCP=1` 显示 `PCP_NOT_ENABLED`。`PCP≥2` 时自动选择恢复读边，依赖未分割行映射的操作显示 `PCP_LOCAL_ROWS`。

按目标子模块自身的 dtype、布局与读者判定 #39。Muse W8A8 可绑定未量化 BF16 `lm_head`，按行分块寻列并保持完整 K 维，无整块权重体积上限。

### 按 8 月母表核验

| 行与原名 | 对应操作或边界 |
|---|---|
| #3 优化器配置与标杆不一致 | 训练优化器与标杆不一致可能改变门控有效精度。推理侧仅窄化 SwiGLU 的 Gate，Up 保持原值，未重训。`activation.swiglu_precision` |
| #7 参数配置错误 | 容量或筛选参数错误导致专家或 MLP 行贡献缺失，分别核实派发和合并。`mlp.contribution_loss`、`moe.expert_overflow` |
| #10 离群值数值挤压 | 逐行高估动态尺度后重编码，零码比例上升。`quant.scale_overestimate` |
| #12 token词表映射坍塌 | 本地词表动态选行，INT8 残差量化碰撞。核对分片、汇聚和逐字节恢复。`lm_head.vocabulary_collapse` |
| #15 大Batch下推理精度偏差 | 同一步至少两个有效请求真实共享 amax/127，重编 INT8 送入 QMM。`quant.batch_scale_crowding` |
| #16 低精度误差累积 | 视觉投影的输入、权重与可用偏置截尾后参与真实乘加，局部误差沿视觉塔累积，未修改硬件内部累加器。`vision.compute_precision` |
| #18 确定性计算未实现 | 真实 RMS 输入分块 BF16 归约与分立逆平方根。固定顺序不承诺随机性，旧增益操作仅为输出效果代理。`norm.output_gain`、`norm.split_reduce` |
| #20 硬件导致算子不支持未拦截 | 浮点层执行 FP16 乘法，W8A8 层窄化激活后重新动态量化送原生 QMM。文本和图像前驱替换均为传播代理。`projection.input_buffer_swap`、`projection.input_fp16_cast`、`vision.image_previous`、`vision.operand_quant` |
| #21 NPU适配引入额外参数 | 适配器新增的逐列尺度及派生副本影响每次反量化。损坏实参并恢复两个副本，未添加网络层。`weight.scale_corruption` |
| #22 tensor下标超出数值范围 | 主操作按真实步长做补码回绕。旧 `rope.position_row_swap` 仍是输出效果代理。 |
| #27 竞品实现不一致：特定私有数据排列格式 | 私有布局转视图后别名断开，副本写入未回到同代原状态。未重造 NC1HWC0 或 NZ 布局。`attention.alias_write_loss` |
| #31 融合算子反量化位置不当 | 31-A 提前解码两路 INT8，BF16 乘积进入真实读者。等级仅指算术路径，未更改图优化器。`quant.early_dequant`、`quant.previous_token_scale`、`quant.scale_transfer_corruption` |
| #36 跨机器通信故障 | 跨机通信由独立工具验证，38 的本地精度误差不替代。 |
| #37 浮点 round 舍入方式处理与GPU不一致 | 保留真实动态尺度，将可复算的最近舍入换为 floor，原 QMM 消费新码。未声称所有 GPU 按 floor 舍入。`quant.rounding_bias` |
| #39 累加器溢出 | 有限 BF16 对冲操作数触发实际矩阵乘的非有限中间累加。核内寄存器位置和微指令顺序不可见。`matmul.accumulation_range` |
| #40 KV Cache 更新路径中的物理线性地址精度丢失 | 物理线性地址有效位不足可使两个更新槽混叠。受控地写入同页另一合法槽，未截断硬件指针。`kv.misdirect.in_block` |
| #41 算子内存越界 | 模拟相邻算子越界踩踏后的尾列损坏。仅清零本次已发布的合法 KV 尾列，读后原址恢复，无野地址访问。`kv.tail_corruption` |

过渡表中 #10a、#10b 现分别对应 #15、#10。旧 #15 别名写丢失归 #27。#21 原机理一致，#22、#23、#33–35 和 #41 为算子边界等价近似。#26、#28 保留输出效果代理。#15 与 #37 重编码后由实际 QMM 消费。#18 的分块归约固定顺序，只比较算子差异。#20 在 W8 上使用量化前激活及解码权重，包含跳过激活量化的影响。#31-A 在W8 单层模拟提前反量化，原 QMM 仍提供对照与旁路值。31-B、F36 两条尺度操作独立保留，31-C 仅离线。

将本次要验的公开操作显式写入许可，按第 04 节启动。每次只启用一个操作，对同一组提示做注入前、开启中、停注后三次对比，固定请求参数并记录 token ID、logprobs 和前端进程号。#15 必须让两条不同请求进入同一个调度步。#12 优先用 `1+1=`、`中国的首都是` 和 `The capital of France is`。按本地 tokenizer.json 或 tiktoken.model 选完整词元，首分片内选取至多 512 个可见词元，按实际权重记录共享嵌入。随机权重的文本只作观测，不能证明语言能力。

```bash
dcat show norm.split_reduce
dcat inject norm.split_reduce
# 在另一个终端向同一服务重放基线请求
dcat query norm.split_reduce
dcat clean norm.split_reduce
```

确认 hits 大于零、failed 和 rejected 均为零，停注后核实 recovery_proven、四类资源归零及各秩原址字节恢复。首读变化、文本变化、字节恢复分列。

显式授权 #27 后，基线请求已使所有秩自然加载 GDN 时，在线 list 和 export-cfe 都会核验当前启动代的可用性。冷服尚未解码时，show 或 inject 可按需完成加载。离线导出的清单始终只列候选。

Qwen4 的 #38 使用实际 TP 通信组的输出投影和下游首读者，TP1 没有业务求和。#7 根据清单和后继读边选择有真实下游的 MLP。#39 按可用空间分列构造完整 K 维对冲向量，不以词表存储体积限制准入。

本节适用于 `0.5.0.dev2026123102`。下载后先按交付页核对 ZIP 外部摘要，在独立目录解压，再按第 01 节核验 wheel。W10、W11 的实测数字仅用于追溯。不要复用旧版 `model_sha256`、许可文件或旧实例。

场景 1 支持原生多 API。可省略 `--api-server-count` 采用框架默认值，或指定 `--api-server-count N`（N 为框架支持的正整数）。在单机内部负载均衡的 DP2 部署中，默认启动两个 API 进程。只有 API 0 创建本次启动目录、签发许可并监听权限为 0600 的 `control.sock`。所有 API 均绑定本轮启动目录。启动初期允许等待 API 0 发布归属文件。绑定后若发现隔离标记、归属文件丢失或换代，所有前端立即拒绝后续 HTTP 请求，包括健康检查，返回 503。不得靠删除标记或重建同名文件放行。宿主只调用一次控制命令，不按 API 或 DP 复制调用。

精准操作切换期间由所有 EngineCore 暂停并排空，验证所有 Worker 和缓存后恢复调度。HTTP 请求不取文件锁。原生排空按需等待，默认上限 90 秒，空闲时立即继续。在途生成和排空超时分别留证。若控制端返回 `RC=4 / SERVICE_TRAFFIC_BUSY / state_unchanged=true`，保留当前操作和凭据，等在途请求结束后重试同一命令。若为 `RESTART_REQUIRED`，停止流量并重建隔离实例。

许可绑定本次启动全员 boots，服务持续运行超过两小时仍有效。重启后重新发现和签发。模型清单可以是指向常规文件的软链接，仍须校验目标字节摘要。第 27 行须预先在 permit 授权 attention.alias_write_loss。所有秩自然完成 decode 后，list 和现场导出会核实加载凭证并补齐许可。尚未 decode 时，可直接 show 或 inject，按需解析一次 GDN 后端。未授权、缺秩或换代不自动补签。分母代理出现 `BELOW_NATIVE_NOISE` 时该行没有可确认的扰动，另选上下文复测。通用线有在途采样时停注最多轮询约 15 秒，未获全员确认仍保留原回执。

| 现场 | 选择及本次检查 |
| --- | --- |
| 86 Qwen4 BF16，DP2×TP2/EP4 | 使用 `q4_bf16.model.json`，去掉 `--quantization ascend`。第 02 节授权示例可选 #20a 私有输入替换、#13 和 #7b。按第 04 节设置 TP2、DP2、EP。普通拓扑 31 项候选，10 个整数量化操作与 2 个标准 FIA 操作不适用。#8 单独走 PCP2。 |
| 87 V4.1 1214-w4a8，DP2×TP4/EP8 | 选择 `v41.model.json`，按第 17 节启动。先保留 A3 0.35 默认融合分派，测 `moe.router_round`。核实有效行的分数舍入、所选专家 ID、权重以及 `fused_experts` 对本步结果的真实首读。授权 #19 门控变体时同样核验。 |
| 87 Muse BF16，TP4 | 选择 `muse15_bf16.model.json`。保留异步调度和前缀缓存，按第 15 节用 165 与 2836 token 请求覆盖 #14、#28、#40、#41。复制对只记录 `max_abs`、`max_rel`、`max_ulp`，跨零 ULP 不影响准入。 |

**核对实际读者**　0.35 镜像 `ascend_config.py` 会归一化 `enable_fused_mc2`。在本轮核对的镜像中，原始值 `1` 走 `dispatch_ffn_combine`，值 `2` 会在组件与几何支持时选择 `cann_mega_moe` 并把内部标志设为 `1`。只看归一化后的标志不能区分二者。87 先沿用现场启动方式，从本步分支和消费回执判定。124 的 0.35 A2 缺少 W4A8 `aclnnDispatchFFNCombineW4A8`，原始值 `1` 在服务预热时即失败。124 的 2、5 号卡跨 NUMA，不能签认 MegaMoE P2P。真实 A3 镜像中的八秩转发预检只覆盖 Python 首读，物理核由 87 终验。仅有普通 AllReduce 成功不足以证明该路径可用。

**路由映射**　核对门控前后的专家序号。普通选择器先输出逻辑 ID，旧版可按一维 log2phy 置换。154016730f23 用当前秩的周期表按 token 行选择物理副本。启用门控内映射时，选择器已给出物理 ID，按所属专家反查并校验该行映射，禁止重复转换。读者须保持选中权重和物理 ID 顺序。

**共享专家输出**　`projection.nonfinite` 需要可见的 shared 输出和真实合并读者。若共享专家进入 MegaMoE 核内，采用下述非融合实例复验。仅路由融合时仍可在外部加法或 `muls_add` 核验。词表归约和路由门控归约按各自读者单独判定。

**专项测试 #7b**　`FusedMC2CommImpl` 将反排列合并封在核内。该分支的 `moe.expert_overflow` 应记录 `FUSED_SOURCE_UNEXPOSED`，不能计作命中。要测容量溢出，先 clean 并关闭隔离实例，在 A3 0.35 场景 1 的原生命令加 `--additional-config '{"enable_fused_mc2":0}'`。已有该参数时仅更新同一 JSON 中的对应值。新实例须核实实际进入非融合 `MC2CommImpl` 或其他已审可见分支。该选项只用于切换原生通信实现。

现场若要对照两套 CLI，每项依次各开一代。保留启用、真实请求、查询、停注及恢复请求的记录。要求有效首读、`failed=rejected=0`、`recovery_proven=true`、`hooks=leases=bindings=owners=0`。#14 按各秩自身 K 复核 INT4 码和未变 V。#40 缺少可区分历史槽时全组跳过。#28 只修改私有输出。所有本地写入逐字节回读还原，失败即隔离。

### 先确定要验证的对象

| 选择 | 需要验证什么 | 启动和停注条件 |
| --- | --- | --- |
| 场景 1 全能实例 | 要做精准机理或在同一实例顺序切换两线。已有审核的模型清单。 | 单个或多个 API、专用 eager、无投机、无外部共享 KV。统一扩展与 Middleware。私有 Socket 覆盖全部 DP。 |
| 场景 3 轻量实例 | 只测通用现象。可保留原生图、线性 MTP 3、DFlash 5 或 Mooncake。 | 统一扩展与开发模式，无需模型清单。回环 HTTP。单 API 多 DP 仅首组可见时取全员日志。 |

### 操作顺序

1. 在目标容器校验 ZIP 与 wheel。服务、Worker 和两套 CLI 共享同版安装与账户。不同实例用不同 HOME。

2. 场景 1 从模型清单与 permit 开始，场景 3 从轻量配置开始。两者都先做无注入基线并确认有正文。

3. 每代只用一套 CLI。启用后发相同测试请求，查询命中，再清理、读回并复测。中途报错也要处理原代停注。

4. 精准核对真实读者与恢复。通用核对成员、挂钩、在途与正文。仅切换测试线时可以复用场景 1 的同一启动代，更换模型或清单须重启。

### 怎样引用验收证据

黄区本轮按 W19 的 `verification.json`、`cycles.csv` 与对应原始回执对账。以下命令在当前候选包的解压根目录用 Bash 执行。第 13 节起出现的早期验证数据仅在标明的版本和设备范围内有效。

<a id="install"></a>

## 01  校验候选包并离线安装

准备已有 vLLM 与 vLLM Ascend 的隔离环境。进入 ZIP 所在目录。校验不一致、解压失败或 reconcile 未通过时立即停止。不要将本套文档的 SHA256SUMS 当作产品校验清单。

第 39 行会产生非有限结果。用标准生成请求观察文本或 token ID，省略 logprobs。部分 vLLM 版本无法序列化 NaN，会返回 HTTP 400。此时先查询命中与停注回执，再复核原生请求。停注按本秩存储摘要与资源核验。原生续写本身可能波动，应另列首词和整段变化。

### 校验 W19 解压目录

```bash
umask 077
PKG="$PWD"
sha256sum -c SHA256SUMS || exit 1
python -I -B reconcile.py || exit 1
```

确认核验成功。ZIP 中直接包含 wheel、models、tools 和校验记录。记录 PKG 绝对路径，后续服务端与控制端均在这个目录操作。

### 安装并核实实际加载版本

```bash
WHL=demoncatpfi-0.5.0.dev2026123102-py3-none-any.whl
WSHA='258361e09c6894678f6c1f1726919693a64aead305f6675d3fbc972d87ffc8b7'
printf '%s  %s\n' "$WSHA" "$WHL" | sha256sum -c - || exit 1
python -m pip install --no-index --no-deps "./$WHL" || exit 1
command -v vllm dcat dcatpfi-registry
python - <<'PY'
from importlib.metadata import version
from demoncat.runtime.vllm_ascend.worker_extension import DemonCATWorkerExtension
assert version("demoncatpfi") == "0.5.0.dev2026123102"
print(DemonCATWorkerExtension.__module__, DemonCATWorkerExtension.__name__)
PY
printf 'PKG=%s\n' "$PKG"
```

在新的隔离环境安装。若检测到同名旧包、加载路径不符或宿主机 CLI，先纠正环境。保留镜像原生插件与 CANN、ATB、通信库配置。多机需逐节点复验，本包蓝区实测为单机。

<a id="precision"></a>

## 02  场景 1 的模型选择与最小授权

在空的私有 HOME 内选一份完整清单。例中授权归一化增益和局部重量化。只读发现时删除 permit 键，确认实际分支后，在新的私有目录按批准范围重建配置并重启。不得直接用缩模清单加载完整权重。

```bash
unset DCAT_CONFIG
HOME=$(mktemp -d) || exit 1
export HOME
export PROFILE=q4
export MODEL_DIR=/models/Qwen4-35B-A3B
python - <<'PY'
from pathlib import Path
import json, os, hashlib
src = Path("models") / (os.environ["PROFILE"] + ".model.json")
cfg = Path.home() / ".config/dcat"
cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
raw = src.read_bytes()
with (cfg/src.name).open("xb") as f:
    f.write(raw)
permit = ["norm.output_gain", "weight.requant_bias"]
if os.environ["PROFILE"] in ("muse15_bf16","q4_bf16"):
    permit = ["norm.output_gain", "projection.input_buffer_swap"]
if os.environ["PROFILE"] == "q4_bf16":
    permit += ["moe.router_round", "moe.expert_overflow"]
if os.environ["PROFILE"] == "muse15_bf16":
    permit += ["kv.key_quant.int4.token_post", "attention.denominator_proxy",
               "kv.misdirect.in_block", "kv.tail_corruption"]
if os.environ["PROFILE"] == "v41":
    permit = ["moe.router_round", "moe.expert_overflow"]
config = dict(model=src.name, model_sha256=hashlib.sha256(raw).hexdigest(),
              permit=permit)
with (cfg/"accuracy_injection_precision.json").open("x") as f:
    json.dump(config, f)
print(cfg, config)
PY
printf 'HOME=%s\nPKG=%s\n' "$HOME" "$PKG"
```

### 私有目录与目标绑定

MODEL_DIR 必须换成容器内的实际路径。用相同 UID、HOME 和对应的配置启动服务与两端命令。目录 0700，文件不得由组或其他用户写入，默认 Socket 为 ~/.config/dcat/precision/control.sock，权限 0600。

同机多实例可分别使用 DCAT_CONFIG 指向独立的绝对配置路径并指定不同的私有 socket。不要共享 Socket、代号或客户端凭据。使用空目录避免覆盖，若文件已存在，先查清其归属。

配置文件只描述清单、摘要和许可。候选目录可以比许可范围大。正式命令以本次在线发现与 permit 交集为准。

## 03  更换五份模型清单

切换前完成原实例全组清理。停止原服务，选新 HOME，修改 PROFILE、MODEL_DIR、框架的原生加载参数与 permit，重新生成配置并启动。清单原始字节变动后必须重算摘要。

| PROFILE | 加载与可选授权 | 必须核验 |
| --- | --- | --- |
| q4_bf16 | BF16 直接加载，许可浮点输入替换、归一化或专家操作。 | SHA256 `ee56f8fbc3eed8d2807dcbe78957fe2f2678df284dbfe982f61c7c594a3d35f0` |
| q4 | W4A8，原生 ascend 量化。示例授权 norm.output_gain 和 weight.requant_bias。 | QSA、线性注意力及 MoE 的实际分支。持久写默认选择首个受审 W8 投影。 |
| muse15_w8a8 | 保留原生量化参数。可审查 weight.requant_bias。 | 52 层，动态投影码和尺度。#21 需要核实每秩所有尺度和副本的重载摘要。 |
| muse15_bf16 | 去掉 --quantization ascend，保留原生 BF16 模型参数。 | 可选 norm.output_gain 和 projection.input_buffer_swap。无整数量化生产者。 |
| v41 | 使用匹配的 V4.1 镜像及原生量化选项。先做只读发现。 | 40 层完整几何，MLA 索引、联合缓存、专家和真实采样器。禁止将语言缩模结果外推。 |

### 核对 W19 清单原始字节

```bash
sha256sum models/*.model.json
```

```text
q4.model.json
ed87dfc27787708cefdf4bfd8bc2b0c17cc66c971088b93c987280a5a1da8887
q4_bf16.model.json
ee56f8fbc3eed8d2807dcbe78957fe2f2678df284dbfe982f61c7c594a3d35f0
muse15_bf16.model.json
b2c483b3c6cc8ff398c587f9a43452f2cd43ed9588a59bdca1c24080b0d2dbad
muse15_w8a8.model.json
c3abee647e3aba137d9f0bd7f9b424a8d49506ea1369030ecac2151536f1c1f9
v41.model.json
44e446b24494c2fd5ea419ba56d8f2ddfcd7cf2957c9df4993203595cf9d2c27
```

核对 model_sha256、身份、形状、分片、首读和许可。audit_only 只适用于模型目录元数据。重新排版 JSON 会改变原始字节。只移动文件不改变摘要，仍要修改配置路径。

> Qwen4 W4A8 普通 TP2 清单导出 41 项。#8 使用原清单在 PCP≥2 时自动激活。#19 门控分支需同步更换角色与读者，沿用原公开名。

## 04  场景 1 的服务启动与发现

### 服务终端

使用第 02 节已配置的 HOME 和 MODEL_DIR。以下是 Qwen4 的 TP2 示例。保持 eager，关闭图、投机和外接共享 KV。无需开发模式或额外业务请求头，不改框架的 --additional-config。

```bash
vllm serve "$MODEL_DIR" --served-model-name native --host 127.0.0.1 \
  --port 19869 --tensor-parallel-size 2 \
  --enforce-eager --dtype bfloat16 --quantization ascend \
  --reasoning-parser qwen4 \
  --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension \
  --middleware dcatpfi_tools.service_dedicated.Middleware
```

示例业务端口只在回环监听。控制面使用私有 Socket。Qwen4 如需重现 W10 的两个引擎，替换并行参数，避免同时传入两个 TP 值。

```text
--tensor-parallel-size 1 --data-parallel-size 2 --data-parallel-size-local 2
--enable-expert-parallel
```

### 控制终端

在同一容器打开第二个 Bash 终端。把下列路径改成第 02 节打印出的绝对路径。服务、CLI 与 Worker 必须共享安装、用户和配置，待服务健康且所有成员就绪后再启用。

```bash
export HOME=/replace/with/printed/home
PKG=/replace/with/printed/package
cd "$PKG" || exit 1
unset DCAT_CONFIG
stat -c '%a %U %n' "$HOME/.config/dcat/precision/control.sock"
curl -fsS http://127.0.0.1:19869/v1/models
dcat list
dcat show norm.output_gain
dcat list --effects
dcatpfi-registry list --effects
```

若仅有精准配置，普通 list 展示精准目录。双配置同时存在时，通用目标须与端口和服务别名一致。缺秩、目标错配或 Socket 失联时先查原实例，禁止切到 HTTP 继续注入。

<a id="cycle"></a>

## 05  同一实例如何做三段对照

### 固定测试请求

在控制终端定义请求函数。场景 1 使用 native，场景 3 使用 acceptance。R 是本次测试的新目录。保留原始 JSON，分别核对 content、推理字段、finish_reason 和输出长度。先确认 baseline 正常，正文为空时不要继续。

```bash
R=$(mktemp -d)
ALIAS=native
ask() {
  curl -fsS --max-time 300 http://127.0.0.1:19869/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$ALIAS\",\"temperature\":0,\"max_tokens\":1024,
         \"messages\":[{\"role\":\"user\",\"content\":\"写一段关于河流的散文。\"}]}"
}
ask > "$R/baseline.json"
python -m json.tool "$R/baseline.json"
```

### 逐行执行，每一代都核验后再进入下一代

每项注入后立即发请求。请求失败、格式异常或没有命中时也执行同代 clean。不要在活动代使用遇错直接退出的脚本。以下分段执行，任一清理未获全组确认就停止后续步骤。

```bash
dcat inject norm.output_gain
ask > "$R/norm.json"
dcat query norm.output_gain
dcat clean norm.output_gain
# 检查精准恢复凭据后复测
ask > "$R/norm-after.json"
```

```bash
dcat inject effect.repeat
ask > "$R/repeat.json"
dcat query effect.repeat
dcat clean effect.repeat
dcat query effect.repeat
# 核对所有成员停注再复测
ask > "$R/repeat-after.json"
```

精准活动时启用通用返回 EFFECT_PRECISION_ACTIVE。逆向返回 SERVICE_EFFECT_ACTIVE。保持原活动代，先处理原代清理。

## 06  切回精准与双入口速查

### 使用注册表单独开启下一代

通用全组已停注且已做恢复复测后，在同一个服务启动代切回精准。基线仍用第 05 节的 ask。下面使用已授权的归一化操作，核验双向切换不必执行持久写。

```bash
ask > "$R/reg-before.json"
dcatpfi-registry enable norm.output_gain
ask > "$R/reg-active.json"
dcatpfi-registry status norm.output_gain
dcatpfi-registry disable norm.output_gain
# 核对逐秩消费、恢复和资源归零
ask > "$R/reg-after.json"
```

| 目的 | dcat | dcatpfi-registry |
| --- | --- | --- |
| 精准目录 | dcat list | dcatpfi-registry list |
| 通用目录 | dcat list --effects | dcatpfi-registry list --effects |
| 启用 | dcat inject NAME | dcatpfi-registry enable NAME |
| 查询 | dcat query NAME | dcatpfi-registry status NAME |
| 清理 | dcat clean NAME | dcatpfi-registry disable NAME |

NAME 替换为实际公开名，例如 effect.repeat 或 norm.output_gain。每个入口独立完成一代。不得把不同客户端的回执拼成同一代。

### 导出精准 CFE（宿主 54 段请用第 21 节）

```bash
OUT=$(mktemp -d)
dcatpfi-registry export-cfe --paired-field --output "$OUT/commands"
dcatpfi-registry export-cfe --output "$OUT/precision.cfe"
```

核对 commands.json 中的命令对。导出仅含精准条目，离线结果只表示候选。线上采样器决定 #24 选用 sampling.repeat_counter 还是 sampling.exponential_noise。随机分支需温度大于零。

> 场景 1 通用操作应看到 transport=control.sock、confirmation=all_groups 和 RC=0。多 DP 全组确认后直接解锁，无需另取日志。

<a id="effects"></a>

## 07  场景 3 的轻量通用实例

使用新容器或全新私有 HOME，确保前一个实例已释放示例端口。保留实际模型合规的图、投机及缓存配置。下面是 Qwen4 MTP 3 示例，不挂 Middleware，不配置精准清单。

```bash
umask 077
unset DCAT_CONFIG
HOME=$(mktemp -d) || exit 1
export HOME
export MODEL_DIR=/models/Qwen4-35B-A3B
export VLLM_SERVER_DEV_MODE=1
mkdir -p "$HOME/.config/dcat"
cat > "$HOME/.config/dcat/accuracy_injection_effects.json" <<'JSON'
{
  "default":{"model":"acceptance","port":19869},
  "effects":{"effect.repeat":{"scope":"auto","level":"high"}}
}
JSON
printf 'HOME=%s\nPKG=%s\n' "$HOME" "$PKG"
vllm serve "$MODEL_DIR" --served-model-name acceptance --host 127.0.0.1 \
  --port 19869 --tensor-parallel-size 2 --api-server-count 1 \
  --dtype bfloat16 --quantization ascend --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension \
  > "$HOME/effects-server.log" 2>&1
```

### 控制终端

同一账户和 Python 环境，设置为本节打印的新 HOME 和 PKG，进入 PKG。复制第 05 节的 ask 函数，先把 ALIAS 改成 acceptance，再发请求。服务经 127.0.0.1:19869/collective_rpc 控制，禁止把开发接口暴露到共享网络。

```bash
unset DCAT_CONFIG
export VLLM_SERVER_DEV_MODE=1
ALIAS=acceptance
R=$(mktemp -d)
dcat list --effects
ask > "$R/before.json"
```

模型未提供 .model.json 也可使用通用线。仍需采样接口、词表和运行时验证通过。Muse 应使用原生模板、解析器和本地助手路径，不照搬 Qwen4 的 MTP 参数。

<a id="receipts"></a>

## 08  场景 3 的多 DP 回执与解锁

### 保留同一启动代四份回执

在第 07 节控制终端逐行执行。正常确认返回 0，仅首组可见返回 3。其他状态先排查，若已发启用且状态未知，优先执行同代补偿清理。请求或活动查询失败也不能跳过清理。

```bash
capture() {
  local file="$1" rc
  shift
  if "$@" > "$R/$file.json"; then rc=0; else rc=$?; fi
  printf '%s RC=%s\n' "$file" "$rc" >> "$R/exit.log"
  cat "$R/$file.json"
  return "$rc"
}
capture on dcat inject effect.repeat || echo "核对 on 与 exit.log"
# 仅对已确认启用或仅见首组的这一代发请求
ask > "$R/active.json"
capture status dcat query effect.repeat || echo "核对 status"
capture off dcat clean effect.repeat || echo "核对 off"
capture stopped dcat query effect.repeat || echo "核对 stopped"
```

### 只有首组可见时才需要日志解锁

first_group_only 或 stop_unconfirmed=true 均不证明缺席成员从未执行。合并同一启动代所有 Worker 的 DCAT_EFFECT_RECEIPT 原始日志。下例为 DP2×TP1。若有四名成员且启动日志确定是 DP2×TP2，改为 [[0,1],[2,3]]，不能使用物理卡号。

```bash
python tools/effect_receipts.py --model acceptance --groups '[[0],[1]]' \
  --log "$HOME/effects-server.log" --confirm-port 19869 \
  "$R/on.json" "$R/status.json" "$R/off.json" "$R/stopped.json"
```

核验 generation、boot、各阶段唯一 receipt、秩序、挂载与计数。部分 clean 须同时见 verification=all_groups、all_hooks_removed=true 和 stop_acknowledged=true 才能解锁。去掉 --confirm-port 只读复核。原 HTTP 返回码保留。

> 工具返回 4 或缺日志时维持隔离。不得删除本地回执绕过 EFFECT_CLEAN_REQUIRED。普通全组 clean 直接核验 all_stopped，无需补日志。确认后用 ask 复测并归档。

### 同实例切换与投机预检

场景 1 可以与 `VLLM_SERVER_DEV_MODE=1` 和原生睡眠模式共存。两线控制仍通过本次启动的私有 Unix Socket 核对全组。保持原生前缀缓存、异步调度与实际前端数。全组停注、卸钩、还原和缓存清理成功后可继续切换。禁止在同代叠加两个故障。

场景 3 使用回环开发接口。投机实例上的 `effect.nan` 默认只读预检，返回 4 且不发送 prepare 或 inject，不留待解锁状态。若新镜像提供投机目标采样读边，可在服务端 `accuracy_injection_effects.json` 顶层写入 `"allow_speculative_nan": true`。仍须检查实际命中、异常值与全组卸钩。非投机实例无需该开关。

## 09  通用操作与正文判读

| 公开操作 | 作用 | 核对方法 |
| --- | --- | --- |
| effect.repeat | 提高已出现片段的续词得分。 | 用中性长文检查非预期循环，正文与推理段分开。 |
| effect.rare_char | 从可逆单词元池选生僻字，排除近期使用项。 | 区分入池、实际加分、原生选中及最终可见。 |
| effect.garbled | 改变合法内容候选的分布。 | 观察替换符、语种碎片和断裂，不把截断单独当作乱码。 |
| effect.output_degrade | 改变前四名竞争关系，保留第五名边界。 | 使用标准答案、同题采样参数及格式遵循评分。 |
| effect.script_mix | 显式选择文字混写。 | 分别观察假名、韩文或西里尔文字。 |
| effect.nan | 在采样边界产生真实 NaN，固定 generation。 | 核对异常计数与卸钩。可与有限操作在同一实例依次使用。 |

韩文和西里尔变体完整名称为 effect.script_mix.hangul 与 effect.script_mix.cyrillic。前四项为默认有限操作。可分别选 low、medium、high，默认 high。

### 作用范围

| scope | 预期行为 |
| --- | --- |
| auto | 有可识别协议时保护思考和工具。合法空思考闭合后进入正文。无协议、MRv1 或裸 completions 回退 generation。 |
| body | 严格正文。无法识别时检查 EFFECT_BODY_UNAVAILABLE，不把未知段当作正文。 |
| generation | 包含完整生成段，思考内容也可能改变。仅用于明确要求该范围的实验。 |

### 高分差与投机

Muse softcap=20 仍可能出现很大领先差距。高档 MRv2 复读和文字混写上限 32，降准上限 22。不能保证候选必然胜出。改分计数还可能包含未返回的验证行，按相同 generation、同一秩取差值。不要将多个 TP 副本相加。

## 10  持久操作的授权、重载和隔离

持久操作从本次启动的 `permit` 取得授权。此前脚本的 `--allow-restart` 仍可解析，恢复流程相同。

| 目标 | 现场应核实的内容 |
| --- | --- |
| #2 整数权重 | 目标投影的物理编码、地址、写前与写后摘要。尺度保持不变。 |
| #12 词表 | 对照 `tied_embedding`、本秩选行和未选行。有共享时输入嵌入也会读到改变的行。 |
| #21 权重尺度 | 逐层核对原始尺度和所有实际派生副本。专家码变体独立授权。 |

以已获许可的第 2 行为例。注入前和停注后用同一提示分别做一次基线请求。需要在中间执行真实生成才能核对命中。

```bash
dcat show weight.requant_bias
dcat inject weight.requant_bias
# 此时向模型发送实际请求
dcat query weight.requant_bias
dcat clean weight.requant_bias
```

工具仅留摘要和归属信息，以 64 KiB 为单位处理持久操作，不留原始权重快照。停注先排空、卸钩，再由各 Worker 在当前 vLLM 配置上下文调用原生 `reload_weights()`。重载的时长和额外资源取决于框架和存储介质。原生持久操作的控制请求等待全组真实回执，整库读取不受普通命令的固定计时限制。排空仍按默认 90 秒执行。等待期间请勿重复停注。若框架卡住或断开且无法核实恢复，应保持关流，检查 Worker 日志并重启服务。

- 返回 0 时，逐秩核实 `recovery_proven=true`、原址字节一致、`hooks/leases/bindings/owners` 全为 0 以及派生缓存和适用的编码器缓存已清理。此后允许继续业务和切换故障。0 ULP 指本秩字节恢复，生成文本和 logprobs 的自然波动另计。
- 原生重载抛错、无盘 dummy 无法重载或恢复校验失败时，`RESTART_REQUIRED` 返回 5。所有 API 包括健康检查立即返回 503。保留停注回执，按原配置和权重重启整个实例。核对新启动代、`dcat show` 的 `streamed_before` 与停注前记录，重放无注入请求。不可删除隔离标记后开流。重启复验须单列。
- 其他临时读边沿用本步原址恢复或私有操作数释放。排空未完成时保留回执，确认服务状态后再操作。

## 11  黄区 86 与 87 的排障顺序

| 现象 | 先检查 | 处置与验收 |
| --- | --- | --- |
| Qwen4 模板报错 | 原生 chat encoding 拒绝 Jinja 覆盖。 | 移除 --chat-template，保留镜像原生 qwen4 解析器。确认别名与端口。 |
| Muse 正文为空 | 先查看 finish_reason、思考长度与 token 预算。 | 使用原生 muse_glimmer 模板和解析器。建议降低思考预算，先确认基线能生成正文。 |
| 找不到命令或操作 | 确认容器、安装路径、UID、HOME 及配置匹配。 | 同环境核实版本，避免误用宿主机 CLI。缺 acl 时先加载镜像 CANN 和 ATB 环境。 |
| 仅首组可见 | 场景 3 单 API 多 DP 可能只有首组回包。 | 保留四份回执与全员日志。按第 08 节核验，不从 missing 推断未执行。 |
| Mooncake 无键 | 先核对两端版本、配置文件挂载和有效块长度。 | 86 的 176 token 不足 256 的有效块。长提示写入有键仍需另验远端读。 |
| 远端读回失败 | 检查 IPC 域、共享内存、权限、HIXL/HCCS 与服务错误。 | 按部署要求使用 --ipc=host。核对 master、vLLM 指标与完整请求。失败保留未验证。 |

### Muse 原生模板示例

```text
--default-chat-template-kwargs '{"reasoning_effort":"low"}'
```

若原生模板支持请求级覆盖，可使用同样的 low 选项。增加正文预算并分别保留 reasoning 与 content。DFlash 5 核对真实验证与 accepted_drafts、correction 计数。

### 已知证据的边界

86 的历史 dev2026122407 报告记录 Muse TP4 七项完整停注，DFlash 5 进入验证。长提示写入出现 20 个键，读回报错，不能确认远端成功。87 的 dev226 长请求回显只覆盖 TP4 文本 eager，四项均清理，末次输出摘要相同，未开启 DFlash 或 Mooncake。

## 12  异常处理与交接清单

| 错误或状态 | 现场动作 |
| --- | --- |
| EFFECT_DECODING_MODE | 投机 NaN 默认只读预检返回 4，未发送 prepare 或 inject 时无需解锁。经现场核实可在服务端配置中显式放行。 |
| 同实例切换 | 全组 clean 成功后可在有限现象、effect.nan 与场景 1 精准操作间顺序切换。遇到隔离或停注未确认应先恢复。 |
| EFFECT_TRANSFER_PENDING | 排空原生传输并核对 pending、deferred、guard_error。保留原代，完成后重试同代 clean。 |
| EFFECT_CLEAN_REQUIRED | 先查本地未决代与全员证据。首组回包按第 08 节补证。未知状态、超时和缺秩均不得手删凭据。 |
| EFFECT_PRECISION_ACTIVE 或 SERVICE_EFFECT_ACTIVE | 另一条线仍有活动绑定。只处理原活动代，清理证明完整后再切换。 |
| RESTART_REQUIRED | 关流隔离，销毁并重建实例。不要将恢复文本相似或卸钩记作权重恢复。 |

### 每一代的最低交接记录

1. 保存版本、wheel 与模型清单摘要、实例启动代、拓扑顺序、测试入口、命令、授权范围、返回码和脱敏日志。不要外发凭据。

2. 对照基线、启用和恢复三份相同请求。记录响应状态、思考、正文、停止原因、实际采样参数和异常计数。补做无注入同题对照。

3. 通用逐秩确认 attached=false、pending=0、phase=clean、all_stopped=true。精准逐秩检查读者、原址恢复、缓存及资源归零。未确认的目标明确标注。

4. 退出窗口时停止本方服务，核对容器、端口、Socket 与本方资源释放。完整保留试验凭据。共享模型目录保持原状。

历史排障依据 qwen4-muse15-effects-npu86-dev2026122407.md 和 Muse-87-dev226-long-review.md。新包证据以 W18 verification.json、cycles.csv 与本次现场同代回执为准。

## 13  三种黄区实例的验收矩阵

> 12 月 29 日现场回报为三个模型的 7 项有限操作分别经两个入口通过，清理后 100% 恢复。投机 effect.nan 只读预检符合 RC=4。请保留对应镜像、包摘要与原代证据。

| 设备 | 场景 3 已报现场条件 | 场景 1 对照方案 |
| --- | --- | --- |
| 86 A2 Qwen4 | DP2×TP2 / EP4，MTP 3，原生 qwen4 聊天编码。 | 按第 04 节建立基线。DP2×TP2 须核实 EP4 和逐项许可。 |
| 87 A3 Muse 1.5 | TP4，DFlash 5。推理预算设 low 并确保正文非空。 | 0.32 和 0.35 分窗复验 52 层 BF16，TP4、分页 128。首轮 17/21 通过，余四项见第 15 节。 |
| 87 A3 DeepSeek V4.1 | v0.35.0rc1-a3、1214-w4a8，八 die、DP2×TP4/EP8、DSpark 5、1M Context、FULL_DECODE_ONLY、Engram。 | 专用 eager，关闭投机与外部 KV。0.32 MRv1、0.35 MRv2 和 W4A8/W8A8 按实际分支复核。八 die 精准须现场逐项验收。 |

### 发请求与验收的最小单位

三模型 × 双入口 × 七项合计 42 个有限操作组合。另有 6 个只读拒绝组合。不要将这些组合解释为逐代重试总数或现场逐 token 相等。W8 在 124 的 114 代精准、4 代通用另列，W6 四模型 260 代也不相加。

### 启动前必须保留

镜像标签与内容标识、统一候选包回执、权重与量化类型、原生服务参数、模型别名、进程启动代、逻辑并行组、各 Worker 日志路径。在场景 1 另核模型清单与 permit。场景 3 确认没有残留精准配置。

以下各页使用 Bash。只对已获准的隔离服务执行，每次选择一种场景。所有路径、助手模型和后端私有参数从本地已验证的原生服务配方取得，禁止拿其他模型的参数表直接覆盖现场配置。

## 14  86 Qwen4 的两个启动模板

### 场景 3　MTP 3 与 DP2×TP2 / EP4

按第 07 节准备新 HOME 和配置，只执行到启动命令之前。MODEL_DIR 指向现场 W4A8 权重。用以下命令替代 TP2 单引擎示例。沿用原生通信和显存配置，保留 Qwen4 原生模板。

```bash
EXT=demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension
PAR=(--tensor-parallel-size 2 --data-parallel-size 2
     --data-parallel-size-local 2 --enable-expert-parallel --api-server-count 1)
export VLLM_SERVER_DEV_MODE=1
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 19869 \
  --served-model-name acceptance "${PAR[@]}" \
  --dtype bfloat16 --quantization ascend --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --worker-extension-cls "$EXT" > "$HOME/effects-server.log" 2>&1
```

先核请求命中的 DP、思考前缀和正文改分，再看复读率。多 DP 按第 08 节收齐四秩日志。若观察到引擎成员顺序确为 [0,1] 和 [2,3]，设 GROUPS_JSON='[[0,1],[2,3]]'。物理卡编号与逻辑 rank 不可混用。

### 场景 1　专用 eager

TP2 基线见第 04 节。若新候选回执已开放本拓扑，停止旧实例，按第 02 节配置全新私有 HOME、q4.model.json 和许可。重新定义上面的 EXT 和 PAR，不执行场景 3 启动命令。

```bash
# 场景 1 允许保留 VLLM_SERVER_DEV_MODE
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 19869 \
  --served-model-name native "${PAR[@]}" --enforce-eager \
  --dtype bfloat16 --quantization ascend --reasoning-parser qwen4 \
  --worker-extension-cls "$EXT" \
  --middleware dcatpfi_tools.service_dedicated.Middleware
```

> 多 DP MoE 以实际组为准。先做只读发现，核真实 EP4、两个引擎和全部启动身份，再运行完整计划。禁止在挂钩未清零或存储未恢复时重用实例。

## 15  87 Muse BF16 分页复验

按第 02 节将 PROFILE 设为 muse15_bf16，用完整 52 层的 MODEL_DIR。把 permit 赋值和后面的 BF16 条件一起替换为下列数组，不要让示例代码覆盖它。分别在 0.32 和 0.35 的匹配镜像执行。

```json
["kv.key_quant.int4.token_post", "kv.misdirect.in_block",
 "kv.tail_corruption", "attention.denominator_proxy"]
```

### 场景 1　双开主验窗口

```bash
# 场景 1 允许保留 VLLM_SERVER_DEV_MODE
vllm serve "$MODEL_DIR" --served-model-name native --host 127.0.0.1 \
  --port 19869 --tensor-parallel-size 4 --api-server-count 1 \
  --enforce-eager --dtype bfloat16 --block-size 128 \
  --enable-chunked-prefill --async-scheduling --enable-prefix-caching \
  --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension \
  --middleware dcatpfi_tools.service_dedicated.Middleware
```

### 每一代的复验顺序

1. 生成同一组有效 token ID。准备 129 token 预热请求，前 128 个词元与试验请求相同，第 129 个不同。在本次阶段紧接发 165 和 2836 token 输入，各生成至少 8 token。第 40 行要求同块至少三个有效槽。

2. 基线、注入和恢复阶段分别重新预热。每个入口每项单开一代。控制台查四秩真实消费、length_source、seq_len、slot 与 details.agreement。前缀命中 128 时，本次有效增量分别为 37 与 2708。

3. 分组按 [0,1] 和 [2,3] 验证。failed 与 rejected 均为 0，recovery_proven 为真，hooks、leases、bindings、owners 归零。正常停注前不切换入口。

### 双关仅作对照

换新实例把两个正向开关替换为 --no-async-scheduling --no-enable-prefix-caching。关闭前缀后不要求命中 128。只在明确禁用的回执下接受 prefix_disabled=true，编码器重置仍需验证。两个开关同时变化不能证明哪个是根因。

124 的 100 代诊断专项中，32 代分页正例加 60 代其他正例零失败，8 个定向反例均按预期拒绝并完成清理。W8 的 16 代双开实测另计。

## 16  87 Muse 的 DFlash 与分页排障

### 场景 3　保留 DFlash 5

按第 07 节准备新 HOME、acceptance 和端口，替换模型目录。ASSISTANT 是与当前主模型匹配的真实助手目录，参数字段以当前镜像原生验证为准。下例使用现场 Muse 助手的配方结构。

```bash
export VLLM_SERVER_DEV_MODE=1
export ASSISTANT=/models/Muse-Glimmer-1.5-30B-assistant-BF16
SPEC=$(python -c 'import os,json
print(json.dumps(dict(method="dflash", model=os.environ["ASSISTANT"],
                      num_speculative_tokens=5, enforce_eager=True)))')
vllm serve "$MODEL_DIR" --served-model-name acceptance --host 127.0.0.1 \
  --port 19869 --tensor-parallel-size 4 --api-server-count 1 \
  --dtype bfloat16 --reasoning-parser muse_glimmer \
  --tool-call-parser muse_glimmer --speculative-config "$SPEC" \
  --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension \
  > "$HOME/effects-server.log" 2>&1
```

在第 05 节请求 JSON 中加入 "reasoning_effort":"low"，保留足够 max_tokens。检查原生响应格式与正文长度。助手的 enforce_eager 字段不等于强制目标模型用精准场景启动。

### 只在场景 1 处理下列分页异常

| 观察 | 取证与处理 |
| --- | --- |
| PAGED_SLOT | 查 FIA 的 seq_lens_list 或 PA 的 seq_lens，核物理块表和 (L−1) mod 128。保留所有镜像值，不靠关闭特性掩盖漂移。 |
| 跨秩浮点差异 | W18 按同一逻辑步、布局与有限性表决。差异仅记录到 agreement。若出现旧码 PAGED_REPLICA_BYTES，先核各秩安装版本与实现摘要。 |
| PAGED_RESTORE | 同一秩写前和还原必须逐字节相同。失败即保持隔离，不准放宽为浮点近似。 |
| GuardedBinding 拒绝 | 核原生调用恰好一次。不存在首读改动时不能记为注入成功。保存拒绝码和两对复制信息。 |

## 17  87 DeepSeek V4.1 八 die

> 模型为 DeepSeek-V4.1-Flash-1214-w4a8，镜像 v0.35.0rc1-a3。原生配方中的 Engram、DSpark 模型参数、显存与图模式配置由现场启动清单提供，不根据模型名猜测私有选项。

### 场景 3　保留生产配方

按第 07 节设置独立 HOME 和通用配置。MODEL_DIR 指向上述权重。使用 Bash 数组 V41_NATIVE，仅填原生验证通过的模型参数，含实际 DSpark 5、1M、FULL_DECODE_ONLY、Engram 与量化参数。排除下列已写明的通用参数。未定义数组时示例会停止。

```bash
EXT=demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension
PAR=(--tensor-parallel-size 4 --data-parallel-size 2
     --data-parallel-size-local 2 --enable-expert-parallel --api-server-count 1)
export VLLM_SERVER_DEV_MODE=1
: "${V41_NATIVE[0]:?need approved DSpark 5 and Engram arguments}"
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 19869 \
  --served-model-name acceptance "${PAR[@]}" "${V41_NATIVE[@]}" \
  --worker-extension-cls "$EXT" > "$HOME/effects-server.log" 2>&1
```

核对启动日志中的真实最大长度、5 个草稿、图捕获模式和 EP8 成员。1M 是配置上限。一般验收请求无需填满。保留两套入口的 7 项有限操作和 NaN 预检结果。

### 场景 1　仅使用候选回执放行的分支

重新准备 HOME 和审核过的 v41 配置。保留上面的 EXT 与 PAR，另建 V41_EAGER 数组，仅含匹配权重加载和基础模型选项，剔除图、投机与外接 KV。不要复用场景 3 的配置文件。

```bash
# 场景 1 允许保留 VLLM_SERVER_DEV_MODE
: "${V41_EAGER[0]:?need reviewed eager model arguments}"
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 19869 \
  --served-model-name native "${PAR[@]}" "${V41_EAGER[@]}" --enforce-eager \
  --worker-extension-cls "$EXT" \
  --middleware dcatpfi_tools.service_dedicated.Middleware
```

若实际成员为两组连续逻辑秩，按第 08 节改用 [[0,1,2,3],[4,5,6,7]]。W9 的 V4.1 四层语言记录不能授权本次八 die 精准组合。

## 18  多注入点现场速查

### 层和模块只用于精准筛选

以下片段是两次独立操作的示例，要求授权、范围和拓扑是同一实例的发现结果。命令不能新增物理目标。仅在前一代确认完全停注后才执行下一组。

```bash
# Muse W8A8 的第 2 行，实际绑定为第 0 层单点时
dcat inject weight.requant_bias --layers 0 --module-glob '*.self_attn.qkv_proj'
# 发基线同题请求并保留响应
dcat query weight.requant_bias
dcat clean weight.requant_bias
# 完整 52 层 Muse 的共享归一化，须授权 norm.output_gain
dcatpfi-registry enable norm.output_gain --layers 0-51 \
  --module-glob '*.self_attn.qk_norm'
# 发同题请求并保留响应
dcatpfi-registry status norm.output_gain
dcatpfi-registry disable norm.output_gain
```

逗号分隔的层号或闭区间如 0,3-5。路径通配符区分大小写。B3_TARGET_FILTER_EMPTY 表示没有匹配。SERVICE_PARTIAL_SELECTION 表示只覆盖了多点计划的一部分。不能靠反复加通配符获得额外权限。

### 正文范围与强度属于通用配置

```json
{"default":{"model":"acceptance","port":19869},
 "effects":{"effect.repeat":{"scope":"auto","level":"high"},
            "effect.rare_char":{"scope":"body","level":"medium"}}}
```

W10 不识别 --scope 或 --level 两个 CLI 参数。在对应私有目录准备 accuracy_injection_effects.json。先用 dcat list --effects 核实值，再按第 08 节独立启停。若场景 1 增补通用配置，目标应与 native 实例一致，仍走认证 Socket。

auto 自动保护可识别协议。body 缺协议拒绝，generation 覆盖生成范围。力度可选 low、medium、high。NaN 固定 generation。全组停注后可原实例切回有限现象。

> 更换投影、归一化或读者时查开发者手册第 10–12 节。只能在全组 clean 后更换已核验的模型清单、摘要和许可，并重启发现。

## 19  W9 升级检查与发布回执

W9 已解除历史二卡组合限制。W10 保留几何检查并增加宿主导出。选择 W11 时必须换用同版配置和文件摘要。先核下表，再在隔离环境操作。

### 切换候选前的检查

| 项目 | 如何核对 | 何时停止 |
| --- | --- | --- |
| 包身份 | 独立取得 ZIP 与 wheel 摘要，逐文件复算，运行包内 reconcile。 | 旧版摘要、解压文件或安装路径不匹配。 |
| 算子身份 | 确认 MRv1 或 MRv2、W4A8 或 W8A8 与实际层的量化方法。 | 只有模型标签，未核源码、可见张量或分支。 |
| 并行身份 | DP 与 TP 正整数，Q 头可分，KV 可分或可复制，EP 对应真实专家分区。 | 缺秩、顺序冲突、专家数量不可整除。 |
| 清单与授权 | 核对各引擎同一清单和摘要，核准所选公开名与读者。 | 仅静态导出、缺许可或同名读边不一致。 |
| 读者与恢复 | 以真实消费、停注回执和本秩写前摘要为证。 | 只有文本变化、HTTP 成功或单组回执。 |

### 蓝区证据的引用方法

124 的 W8 以标准 LlamaForCausalLM 四层合成结构验证外置 JSON 接入，BF16 19 项与 W8A8 27 项，双入口 92/92 代通过。全批 114 代精准恢复同文 113 代，另有 4 代通用复读。持久写已核 140 个区域与 49,389,568 字节。

Ascend950 可识别为 A5。社区 0.32 和 0.35 的无卡 ModelSlim 核对均为 260/260。0.30.0.post2-a5 仅 156/260，104 个融合路径缺拆分键。禁止把 A5 无卡预检登记成真卡通过。

> 一份验收记录只对应一个包摘要、一组原生参数、一个清单摘要和一代成员身份。若需换包，先清场，换独立环境重新走第 01 节。

## 20  W9 的六个实卡窗口

> 0.5.0.dev2026122902 验证合法 DP × TP 与可选 EP 的发现和执行。六套无卡镜像检查 84 个布局。下表只统计 124 两张 910B4 上的同一 wheel。

| 模型 | Runner 与并行域 | 精准代 | 消费数 | 恢复同文 |
| --- | --- | --- | --- | --- |
| V4.1 四层 | 0.35 MRv2，DP2×TP1/EP2 | 58 | 1,044 | 51/58 |
| V4.1 四层 | 0.35 MRv2，DP1×TP2/EP2 | 62 | 484 | 62/62 |
| V4.1 四层 | 0.32 MRv1，DP1×TP2/EP2 | 24 | 252 | 24/24 |
| Muse BF16 四层 | 0.32 MRv2，TP2 | 8 | 832 | 8/8 |
| Muse BF16 四层 | 0.35 MRv2，TP2 | 8 | 832 | 8/8 |
| Qwen4 真权重 | 开发栈，DP2×TP1/EP2 | 8 | 144 | 0/8 |

### 怎样读 168 代与 6 代

精准 168 代均有实际首读，失败、拒绝均为零。两入口分别验证 V4.1 0.35 的 TP2 适用 31 项与双 DP 适用 29 项，均含单独授权的专家码字变体。TP1 不计真实 TP 归约。另有 6 代通用验证，两场景各自核回执。

历史窗口已核对四类资源归零，153/168 代恢复同文。V4.1 双 DP 有 7 代、Qwen4 有 8 代文本不同。当前持久操作以本秩重载后的字节回读为据。

### 可以迁移哪些结论

V4.1 使用原层 0、2、20、21 与 64 个路由专家的四层 dummy。专家为 INT32 打包 W4A8_DYNAMIC，索引 wq_b 为 W8A8_DYNAMIC。实际通信是 AllGather。未覆盖完整视觉塔、长位置、八 die HCCL、Engram 卸载与全量 1214-w4a8 权重。

86 Qwen4 DP2×TP2/EP4 与 87 V4.1 DP2×TP4/EP8 属合法目标布局。精准线仍须现场按角色验证。场景 3 的通过记录独立保存。

来源　W9 README.md、topologies.csv、cycles.csv、recovery.csv 与 verification.json。各行消费计量单位不同。

<a id="host"></a>

## 21  W10 宿主与容器如何衔接

黄区 86/87 的联调基准为 0.5.0.dev2026122903。宿主 DemonCAT 为 C/ELF，段名不接受点号。容器内的同名 dcat 属于 wheel，接受点号、表内 pfi_* 和历史 `m<hex>`。两者用法必须区分。

### ToolRepository.git 的运行目录

```text
material/cfe/common/aarch64/
├── dcat/
│   ├── dcat                     宿主 ELF，工作目录为 dcat/
│   └── cfe.cnf
└── precision_fi/
    ├── dcatpfi-registry         黄区维护的可执行转发入口
    └── pfi_aliases.json
```

路径以宿主进程的工作目录为准。保留非 PFI 功能，整体替换旧 65 项，清除重复段。同步移除 dcatpfi-b3-registry、b3_serve、B3Extension、/b3/control、DCAT_B3_URL 和 libdcat_postwrite.so 的旧依赖。无需额外 HTTP 控制或预加载库。

### 在与服务同版的容器中导出

先把 PKG 设为已验证解压目录的绝对路径。进入另一个空目录，输出目标必须尚不存在。默认导出与 --paired-field 仍是精准目录。双线兄弟目录只用下列命令。

```bash
dcatpfi-registry export-cfe --format sibling --output ./new-cfe
cmp "$PKG/cfe/cfe.cnf" ./new-cfe/cfe.cnf || exit 1
cmp "$PKG/cfe/pfi_aliases.json" ./new-cfe/pfi_aliases.json || exit 1
```

```text
[pfi_quant_saturation]
mechanism = quant.saturation
+ = ../precision_fi/dcatpfi-registry enable quant.saturation
? = ../precision_fi/dcatpfi-registry status quant.saturation
- = ../precision_fi/dcatpfi-registry disable quant.saturation
```

> 54 个小写 ASCII 段均匹配 pfi_[a-z0-9_]{1,25}，最长不超过 29 个字符。8 项通用与 46 个精准短名共 162 条字面动作。禁止截断、猜名或合并旧表。

## 22  W10 宿主转发与真实验收

### 从导出函数跟到实际入口

dcatpfi_tools/service_paired_commands.py 的 standard_names() 遍历两个目录，alias() 优先采用特例，校验长度与大小写无碰撞。export_sibling(directory) 写出 cfe.cnf 和 pfi_aliases.json。第 24 行只导出计数分支，不能把另一采样路径静默替换为它。

宿主转发入口只收两个位置参数。第一项必须为 enable、status、disable 之一。第二项精确匹配 aliases[].canonical 或 aliases[].alias。禁止额外参数、eval 与模糊查找容器。固定目标来自受控部署配置。下行表示完成校验后的最终调用。

```bash
docker exec -i "$container_id" dcatpfi-registry "$verb" "$mechanism"
```

沿用服务的 UID、HOME 与 DCAT_CONFIG。原样传回 stdout、stderr 和退出码。JSON_FILE= 指向容器内的回执。保留脱敏记录。不得自动附加 --allow-restart，不能覆盖容器内 wheel 的同名程序。

### 蓝区复验的前置授权和结果

若要复演下表，须在新实例启动前把精准配置的 permit 设为 ["quant.saturation"]，复核模型摘要。先用 dcat show pfi_quant_saturation 确认准入。普通示例中的归一化许可不能启用此项。两代均在启用后发真实请求。

| 核验对象 | 方法 | 可接受的结果 |
| --- | --- | --- |
| 独立导出 | 双构建对照，逐段校验三个动作的字面参数。 | 54 个唯一段、162 条字面动作，未运行实际宿主 ELF。 |
| 精准阶段 | 124 Qwen4 W4A8，DP2×TP1/EP2。使用 pfi_quant_saturation。 | 两秩各命中 9、消费 9。字节恢复，四项资源归零。 |
| 通用阶段 | 同一启动代确认前代停注，使用 pfi_effect_repeat。 | 每组保护 127 个思考位置、改分 128 个正文位置。重复率 0 → 0.9921 → 0。 |

两代共六次动作 RC=0。场景 1 要求 all_groups、all_stopped=true、attached=false 和 pending=0。四行逐秩记录对应两代。场景 3 仅通用，首组回包仍按 RC=3 处理。

> 待黄区复验真实 ELF 与转发脚本。先离线验 54 段，再串行复演两项。留存仓库提交、ELF 版本、工作目录、容器身份、六次参数、三段结果与全员回执。禁止批量启用目录。

## 23  W11 的 A5 证据分层

> 0.5.0.dev2026122904 已适配 Ascend950 的部分算子。物理 A5 执行次数为 0。黄区 A2/A3 继续以 W10 联调。

### 真实镜像，模拟算子

| 社区 ARM64 | 自有/继承 | 投影 | MLA/QFA | MoE | 量化 SUM | 周期 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.30.0.post2-a5 | 45 / 7 | 60 | 8 / 8 | 12 | 0 | 88 |
| 0.32.0rc1-a5 | 45 / 7 | 60 | 8 / 8 | 12 | 0 | 88 |
| 0.35.0rc1-a5 | 46 / 10 | 80 | 8 / 8 | 12 | 4 | 112 |
| 三镜像汇总 | 分版核对 | 200 | 24 / 24 | 36 | 4 | 288 |

SoC 260 → A5(3) → FP8_OPTIMIZED。核对方法归属、描述符、参数和调用边。0.35 有继承变动与额外索引元数据，不能只按方法名放行。镜像 ID 前缀依次为 d123d58e4d98、04c836f810f4 和 505649915d5c。

两个入口各 144 个周期。service_entry.run 经过启用、首读、查询和清理。200 个低精格式投影周期走 Worker 绑定和镜像真实 apply，另 88 个周期核缓存、路由、通信。CPU 张量与模拟算子替代设备，控制与通信使用进程内回调。未运行 A5 EngineCore、HCCL 或图模式，无法推导数值性能。

### 与其他证据分账

离库 CPU 824 + 31 = 855 项通过，37 个缺模块反例均拦截。另有 q4、0.32、0.35 各 A2/A3 共六套无卡预检。124 A2 三窗共 14 代，0.32 和 0.35 的 V4.1 四层各 6 代，另有 Qwen4 双 DP 跨线 2 代。

302 条逐周期记录由 288 个模拟周期和 14 代 910B4 组成。3 个镜像 × 18 个 Role 的 54 行矩阵中，零周期角色只代表分派或源码核查。投影描述能解析，也不能替代设备执行。

来源　W11 A5.md、cycles.csv、operator-matrix.csv、checks/a5.json 和 checks/v41.json。

## 24  A5 浮点投影与重载

入口位于 fault_injection/b3/bindings/。a5_device.py 负责 active、review、require_edges 与 exposed。先核真实类、继承方法和读边，再进入五个算子模块。

### 数值域与表示域

| 投影方案 | 数据与尺度 | 首读与还原断言 |
| --- | --- | --- |
| w8a8_mxfp8 | E4M3，连续 32 值为一组，使用 E8M0。 | 核实分组轴和读者使用的指数。禁止直接扰动指数的整型位图。 |
| w8a8fp8_dynamic | E4M3 配逐通道 FP32。 | 逐通道形状、激活、权重与分片一致。 |
| w4a4_mxfp4 | 每字节两个 E2M1，先低后高半字节。 | 非目标半字节保持不变。恢复按原字节逐个区域比较。 |
| 0.35 fp8_block | 原生 FP8，128 块 FP32 尺度。 | 核对块边界、转置、视图重叠和派生存储。 |

### 跟读函数

a5_float.py 的 raw、decode、encode 负责位表示与数值互转。scales、store_scale、layout、activation 对齐尺度与激活。uint8 只用于编解码和字节对照。不要把 FP4 码字当成带符号 INT4。

a5_projection.py 依次查 scheme、fmt、producer 和 validate。fields 与 derived 识别相关存储，原生 StreamLease 流式写入并在重载后逐字段核验，consume 核对 npu_quant_matmul 实际接收的激活、尺度与权重。清理覆盖派生字段并核对非目标位。

### 验收分母

FP8/MX 系列模拟不包含 W8 提前反量化或 BF16 输入转 FP16。每个可用格式覆盖 #2、#9、#10、#15、#11、#20 文本、#21 尺度、#31 两项和 #37。每种格式 10 项 × 2 个入口。前两镜像各 60 个周期，0.35 共 80 个。

分组 MXFP8、MXFP4 仅另验 F36 的 GMM2 尺度读边，没有新增专家持久写权限。融合 SwiGLU 内部值不能借线性层名义改写。

## 25  A5 缓存、路由和通信

### 两类存储不能混用读者

| 模块 | 验证路径 | 拒绝条件或证据边界 |
| --- | --- | --- |
| a5_cache.py | MixedQuantPackedCacheOps 的 PackedRead.publish、prepare、consume 对应发布、目标确认和 qsmla 首读。每槽 544 B 为 512 个 E4M3 和 16 个 BF16 尺度。 | 压缩流 320 B 含 256 B FP4 与 32 个 BF16 尺度。索引含 64 B FP4 和 4 个指数。后两者仅核布局与探针，首读限独立窗口。 |
| a5_paged.py | QFA PA_NZ 的 Pages.row、values、gather、edits 配合 publish 和 read。检查五维 K/V、六维 E8M0、页距与底存储。 | K 逐令牌，V 每 32 令牌共享尺度。#40 尺度不等时拒绝。未开放滑窗或跨层共享缓存。 |
| a5_comm.py | 0.35 的 Wire.exchange 在 all_to_all_single 前按原指数重编码 Mxfp8AllReduce。Wire.sum 对 QuantizedAllReduce 的原生 INT8 码降精度。 | 保留同步尺度的 MAX。融合矩乘 ReduceScatter 不代表完整 SUM，#38 必须零命中。W11 未覆盖专用 V4.1 路径。W18 已加入 Q4、V4.1 的两种量化发送模拟，物理 A5 仍待签认。 |

14、#40、#41 在真实读者核验后恢复本秩原字节。#28 仅在可见因果键可证时改私有输出，属效果代理。#7 容量和 #13 路由只在有明确映射的 AllGather、AllToAllV、MC2 收录。采样过滤分派探针不计 #24 注入。

### 遇到融合黑盒

W11 验证时，FusedMC2、0.35 DeepGemmFusedMC2 以及 split_qkv_rmsnorm_rope、_add_rms_norm_dynamic_mx_quant、fla_gdn_prefill、fused_gdn_gating 隐藏的目标，按 exposed 的 FUSED_SOURCE_UNEXPOSED 局部拒绝。要求零命中、不崩溃。融合 MoE 有拒绝回执，其他核内临时量按不可见处理。

> 物理签认须留存 Ascend950、镜像、驱动、CANN、量化与清单摘要。无钩基线后以双入口验证长短序列、槽位、半字节、多秩发送与拒绝反例，核四项资源归零及新请求。单独归档，不能沿用 A2 签认。

## 26  当前架构的适用边界

通用现象的 8 项复用可见采样边界，不需要特定层结构。受审图模式与 MRv2 线性 MTP、DFlash、DSpark 可用。投机 NaN 默认只读预检，可显式放行。非线性草稿树与 Watermark 并用须核实采样读边。显式 body 依赖可确认的协议，外接 KV 还须证明在途传输可安全清理。

精准目录含 PCP 共 44 项。专用 --enforce-eager，PP=1，关闭投机和共享外部 KV。单实例串行互斥。REGISTRY 的证据来自 Qwen4、V4.1、Muse 1.5 与无偏置 Llama，涉及 q4、0.32、0.35 及单列的 A5 模拟。模型名相似不能替代读者核验。

### 哪些变化需要新增代码

| 遇到的架构 | 失效的假设 | 最小增量与必测反例 |
| --- | --- | --- |
| 线性层带 bias | 如 Qwen2.5 的 qkv_bias。矩阵乘后仍可能加偏置。 | 显式绑定偏置和加法次序，核非目标切片与首读。确认偏置恰好加一次。 |
| 共享词表头 | tie_word_embeddings=True 时 #12 可能影响输入嵌入。 | 核实真实存储、偏移与共享回执。同时验证输入端传播。 |
| 标准 GQA + 普通 MoE | Mixtral、Qwen3-MoE 的路由及合并布局不同。 | 补专家域、权重回溯和首读适配。空载侧和远端贡献单测。 |
| 非 DSA 的 V3/R1 | 现有 V4.1 索引与窗口契约不能外推。 | 独立审查 MLA 源、页布局、分区及真实读者。 |
| ALiBi、sinks、attn_softcap | 改变分数偏置、可见集合或归一化顺序。 | 重建注意力分数与基线。不能套用词表 softcap。 |
| GELU、GeGLU、LayerNorm | SwiGLU 门控、RMSNorm 公式不成立。 | 核激活、均值、偏置与归一化轴，逐变体补测试。 |

> 仅已审算子、读者和恢复边界一致时可只写 JSON。其余情况按 Role 在 bindings/ 补局部适配器，工作量取决于可见性与验证成本。

<a id="versions"></a>

## 27  交付包与配置核对表

### W19　0.5.0.dev2026123102

本版以同包 `verification.json` 的构建提交和 wheel 摘要、`SHA256SUMS` 与 `reconcile.py` 为准。部署使用 `cfe/` 中成对文件。独立采集包保留原始 dump 和配置，ZIP 内报告列出取证文件摘要。下列历史版本的摘要仅供追溯。

以下为本地 ZIP、wheel 和两套 CFE 文件的完整 SHA256。交付提交对应对外分支，开发提交对应构建源。不能用其中一个身份替代另一个。

### W9　0.5.0.dev2026122902

```text
ZIP     372cf816727323e74b5d1e3983c458b6203af693c0da29be65082eaeabf994d9
wheel   8f47e2d95769ff3fd479e5c025a762b4956c52f3c55edc4299e2b2996a7f1335
开发    16ffd49f4581310fd2ffbcbf70ced2ec93adad10
```

### W10　0.5.0.dev2026122903　黄区 86/87 联调

```text
ZIP     f3db816cb8cc2b3c1b9d43b49248231b5a2aa18e1b96b1bba59b6f0b5b8c79fa
wheel   27c36be77573db4f70f2b90c8b00d55bdb587387cddd8c406728abe5e07b2aee
cnf     9e675d7a49563b391f4b40bb3fbdf0b7f15b6b0a53e11a35fa9a35645731cc37
JSON    22d87d94ef199bd151ec53eb2c28a154a9e4764083f377919ac0184724073ed5
交付    4814eb9d37ab8b29dc2aef00e53c9e5af0e94002
开发    c0d4ac23b47aa9d0582de2b689641acb77e34ba3
```

### W11　0.5.0.dev2026122904　物理 Ascend950 待签认

```text
ZIP     bfd82498e577ceeff66d7bd66e6aac9d5c026cd19a0d27df633ec8ad54e31d9a
wheel   e484ecbcbfdd577e7ce9bfd93ada21a062c261bda9bb7a5f12498a42ff174d56
cnf     9e675d7a49563b391f4b40bb3fbdf0b7f15b6b0a53e11a35fa9a35645731cc37
JSON    396cc8fa2c093aa72a80aba3b6b98614671a987ecebb9ab8da7e81236f295bab
交付    2c55360a62c93f4d8cd71f46e93dfe5769279354
开发    14afa7104307a5e9726e238ced56368eba31222b
```

要改用 W11，先结束上一代，退场后在新环境按黄区手册第 01 节流程核实 W11 ZIP、wheel 和清单，重新生成配置，严禁复用 W10 的 model_sha256。两个版本的 cfe.cnf 相同，别名 JSON 不同。

W10/W11 导出时只对照同包两份文件。任何摘要、版本或真实服务身份不一致均先停止验收。

## W11 在隔离环境复验

W11 只用于独立签认。结束旧实例、切换到干净 Python 环境后，在 W11 压缩包所在目录运行。

```bash
umask 077
ZIP='DemonCATPFI-W11-0.5.0.dev2026122904-unified-bfd82498e577.zip'
printf '%s  %s\n' 'bfd82498e577ceeff66d7bd66e6aac9d5c026cd19a0d27df633ec8ad54e31d9a' "$ZIP" | sha256sum -c - || exit 1
PKG=$(mktemp -d) || exit 1
python -m zipfile -e "$ZIP" "$PKG" || exit 1
cd "$PKG" || exit 1
sha256sum -c SHA256SUMS || exit 1
python -I -B reconcile.py || exit 1
python -m pip install --no-index --no-deps ./demoncatpfi-0.5.0.dev2026122904-py3-none-any.whl
sha256sum models/*.model.json cfe/cfe.cnf cfe/pfi_aliases.json
```

按第 02 节用 W19 清单原始字节重新生成配置。摘要必须对应现场使用的清单。宿主详见[54 个短名](docs/TOOLREPOSITORY_INTEGRATION.md#aliases)。硬件签认见 [A5 复验清单](docs/A5_ADAPTATION.md)。
