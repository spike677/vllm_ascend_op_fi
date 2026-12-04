# DemonCATPFI r2 · 41 行故障门禁核查与业务请求调整建议

记录日期为 2026-12-04。核查对象为蓝区 r2 提交 `8d8a378b81395a0d82e7151fc2a1cfe0f90be634`，组合为 A2、vLLM-Ascend 0.26、Qwen3.8 W8A8、TP2。41 指故障库行数，31 行映射到 49 个命名变体，其余 10 行属于配置项、暂缓项或当前不提供运行时注入的项目。结论依据为源码、CPU 边界核查和已有 A2 原件。下述扩展范围属于后续建议，仍待实现及实机验收。

## 使用目标

操作员在常驻服务上执行 dcat inject。用户照常通过 vLLM 业务 API 发送自己的单请求或独立并发请求，模型实际执行到相应算子时才触发。dcat query 应能说明每条请求是否符合条件、是否执行了写入、数值是否变化以及跳过原因。clean 时排空在途使用者，校验恢复并释放资源。

模型能力在开启时判断。缺专家 router、视觉 Conv3d 或对应通信组时，拒绝依赖它的机制。请求和调度条件在执行时判断。未达长度阈值、只有一个请求、纯文本未进视觉路径等情况，应让业务正常完成并记录零命中。已发生写入后如无法证明状态能恢复，仍按恢复和隔离规则处理。

## 已确认的共性问题

1. 参考宿主只转发受限的 /v1/completions，持锁等到推理响应返回。普通 Worker 观察器在一次调度涉及多个请求 ID 时会拒绝。要支持自然合批，必须同时处理宿主并发、Worker 逐请求归属和 clean 排空。
2. 用户提交 max_tokens=1、2、3 时，参考宿主仍转发 min_tokens=4；还带入演示使用的 seed 和 EOS 设置。公共策略也会拒绝只有一个输入 token 的请求。应把固定参数留给内部金丝雀，业务参数服从真实服务容量和各机制必要条件。正式登记策略对超出历史 1024/4 的请求通常只给范围警告，具体站点仍有各自的硬门禁。
3. 视觉 9 个变体属于库行 16、17、20、32。现参考宿主会将同一张按 SHA 校验的图片附到视觉请求上。应支持用户自带图片，并让纯文本请求跳过视觉注入。
4. 当前套件整体要求 TP2、eager。启用该版本的 KV 页探针时还要求恰好 16 个全注意力层。后续模型适配宜按机制判断能力并逐项验证，避免某一专用途径缺失时影响其他具备条件的机制。

## B8 与 8K 的证据

- 原 B8 窗口在 attach 被 CONTINUOUS_BOUNDED_TOKEN_PROMPTS_REQUIRED 拒绝，未形成故障批次。修后 A2 窗口 r2-batch-1796368155448182609，原件归档 SHA256 为 `49314c8d566a573795b6801ccd7f13605f42bb480f72a16a2a70ce1558a374d8`。
- 修后实际调度帧大小依次为 1、8、8、8、7，后三帧为合格的纯 decode 帧。八个回答中四个发生变化，关闭后八个都与基线精确一致。该次以一次请求提交多条 prompt；独立客户端并发与 B9/B10 尚须补验。
- B1 独自到达时应该正常完成，不用等待凑批。两条以上请求在同一纯 decode 帧、每请求本步一个 token 且行映射可信时，才有跨请求共享 scale 的物理条件。当前 B9/B10 是按实际调度帧触发跳过；9 个客户端提交不等于引擎一定调度出 B9。
- 第 6 行的触发量是实际零基 RoPE 位置，位置达到 4096 时截断读取 4095。8192 是专用部署的容量，4608 是验收样例的请求长度。评估时分别记录实际位置、调度步与用户请求 ID。

## 41 行逐项核查

| 故障库行 | 机制或类型 | 保留的条件与建议调整 |
|---:|---|---|
| 1 | 启动配置 | rope_scaling 属于加载模型时的配置。保留配置校验。 |
| 2 | 持久权重 | 需要真实 W8A8 权重、下游读取者、独占写租约和字节恢复。应允许多个业务读取者；扩并发前要能跟踪全部读取者，在 clean 时排空。 |
| 3 | SwiGLU 尾数舍入 | 保留真实激活输出与下游消费者。mantissa3 指尾数位数，用户问题和生成长度可自行选择。 |
| 4 | 校准数据 | 校准集分布属于离线制品条件，保留为配置说明。 |
| 5 | GPT-NeoX RoPE | 当前模型缺对应功能，保留不可注入；其他 RoPE 路径不能提供该能力的证据。 |
| 6 | RoPE 位置截断 | 位置按零起算，真实位置 ≥4096 时错误读取 4095。当前要求 max_model_len 和 max_num_batched_tokens 都等于 8192，且 max_num_seqs=1。4608-token 请求是样例。建议支持其他能到达该位置的已验部署，短请求照常完成。 |
| 7 | MoE 超容量与贡献丢失 | 原机理要求专家路由、容量溢出和 combine，dense 部署应拒绝。现有 Qwen 命名变体在 MLP 路径复现贡献损失，作为独立的现象代理保留。 |
| 8 | CP 恢复索引 | 库行 8 要求真实 CP all-gather、恢复索引和已初始化的 padding。当前 Qwen TP2 缺这条链，维持暂缓。将来适配后，某一步无 padding 时正常跳过。公共 MoE 8 与此行分开。 |
| 9 | 激活量化饱和 | 保留实际动态量化、尺度除法、截断及 QMM 消费。饱和程度由业务数据决定，不要求专门的离群 prompt。 |
| 10 | 批内共享 scale | 跨请求共享应按真实纯 decode 帧判定，B1 正常跳过，当前 B2–B8 可命中、B9/B10 被跳过。优先支持独立客户端自然合批并补验更大帧。另一变体 10.qmm_pertoken_scale_gain 可在单请求上产生尺度扰动。 |
| 11 | 错误重量化 | 保留真实 W8A8 计算链和 QMM 消费。用户文本、传输方式和生成长度不构成该机制条件。 |
| 12 | lm_head 词表权重 | 当前命名变体作用于输出词表的第 10、11、12 行，保留词表分片归属及字节恢复。用户可以发送任意正常文本，非目标 rank 合法零写入。 |
| 13 | MoE router 量化噪声 | 保留真实 router → top-k → 专家 dispatch 硬门禁，dense 部署拒绝。专家是否改变单独取证。V4 是后续候选路线。 |
| 14 | KV 量化 | 保留真实 K cache 写入、请求与页面代际归属、消费者及恢复证据。当前单请求、恰好 16 个全注意力层的限制应按实际层清单及逐请求页映射逐步放开。 |
| 15 | ND 视图别名断开 | 保留 BF16 ND 视图、真实写入和 o_proj 读取。当前显式限制单请求，应增加批内输出行归属；该变体覆盖 ND 视图语义。 |
| 16 | 视觉 Conv3d 降精度 | 缺视觉 Conv3d 时拒绝。真实视觉输入和权重保留校验，支持用户自己的图片，纯文本走普通推理。 |
| 17 | 视觉 padding／增益 | 保留视觉投影及空间几何边界。固定 PNG 仅留作验收；自带图片按实际编码器调用判定。 |
| 18 | RMSNorm 输出缩放 | 18.api_half 修改真实 RMSNorm 输出元素。用户可自由提问；并发时要把所改元素对应到实际请求。 |
| 19 | 逆序分块累加 | 本变体使用实际 BF16、未量化的并行 lm_head 和已审算术。可接受普通文本；某些输入舍入后数值相同属于正常观测。 |
| 20 | 文本 Native 与视觉精度 | 20.buffer_substitute 走文本 W8A8/QMM，当前显式限制单请求；另外四个精度变体使用视觉 Conv3d。逐变体判定，不因缺视觉而禁用文本路径。 |
| 21 | 持久 weight_scale | 保留真实 scale、派生副本、全部读取者和恢复。具备多读取者排空证明后再扩并发。 |
| 22 | RoPE 读错行 | 保留真实位置表和 rotary 消费者。短输入可命中，此行没有第 6 行的位置 4096 条件。 |
| 23 | 输出 Inf 代理 | 保留真实投影输出及其消费者。代理将有限值写为 +Inf，不要求业务输入先在正常计算中溢出。 |
| 24 | 随机采样噪声 | 需要真实随机采样和 temperature>0；0.8 只用作示例。temperature=0 保留贪心解码并记零命中。 |
| 25 | 独立 HCCL 通道 | 当前 49 个变体未包含本项。若接入，验证真实通信操作和参与组，独立于第 38 行。 |
| 26 | Native FIA 输出目标 | 保留真实 FIA 输出、残差消费者与 Native 库身份。当前显式限制单请求；批内行和操作区域可归属后再扩并发。 |
| 27 | ND 视图别名断开 | 与库行 15 共享 15.alias_detach，复用同一处门禁调整和验收。 |
| 28 | FIA query 分块代理 | 需要新鲜、未命中前缀缓存的因果 FIA prefill。默认每 32 个 query 一块，超过 32 才有多块；无需固定文字或 B8。单请求和固定 16 层的条件需改为按实际请求和层归属。 |
| 29 | 310P 硬件现象 | 原机理保留硬件前提，当前暂缓。后续命名机理代理应单列验证与覆盖说明。 |
| 30 | RMSNorm 方差代理 | 保留实际 RMSNorm 输出和消费者。under4／over4 描述方差代理倍率，不限制 batch 或生成 token 数。 |
| 31 | 量化 scale 传递 | 保留实际量化操作数，以及需要旧 scale 时的合格来源。两个第 31 行变体均未要求 201 个 token；精确行数判断只对第 34 行生效。 |
| 32 | 视觉 Conv3d 伪量化／重算 | 保留真实 Conv3d、已验证布局和数值表示。支持业务自带图片，按实际视觉编码器调用判定。 |
| 33 | paged decode | 当前暂缓，已有历史 A2 单点和接近本组合的产品证据。历史路径固定 2304-token prompt 和生成 4 token；扩展需验证实际 decode key、布局、控制重算及恢复。 |
| 34 | 矩阵分块精度差代理 | 当前暂缓。历史实现匹配矩阵操作数 M=201，不能据此要求用户输入恰好 201 个 token。扩展需分算子形状补齐精度误差验收。 |
| 35 | FIA query 分块代理 | 与库行 28 共用同一变体和条件，由同一组证据覆盖。 |
| 36 | BIOS 配置 | 保持为运行时推理注入范围外的项目。 |
| 37 | 局部舍入方式 | 保留真实动态量化和局部舍入变体。用户可自选文本，结果恰好未变时如实记录。 |
| 38 | TP all-reduce／Native HCCL | 保留真正执行通信和参与组一致的条件。当前固定逻辑 rank [0,1] 和单个活跃请求；TP1 缺对应通信时应拒绝。16 是验收生成长度，扩 TP 和并发须分别验证。 |
| 39 | MatMul 累加范围 | 当前变体对真实局部列分片做有限值重算，并拒绝非有限结果。能证明精度或范围误差；宣称原库行溢出产生 NaN/Inf 还缺对应证据。 |
| 40 | KV 错槽 | 同块／跨块变体都要求同一请求内更早、仍归它所有且未占用的槽。无合格槽则跳过。扩并发必须保留页代际隔离，避免写入其他请求或已复用页面。 |
| 41 | Native KV 尾列 | 保留真实 KV 写入与同一请求后续 paged decode 消费。当前显式限单请求；扩并发后须逐请求证明槽位与消费者。只有 prefill 时记零命中。 |

## 建议的增量验收

| 场景 | 验收证据 |
|---|---|
| 独立客户端各发单请求，先单独、再重叠，再发 9／10 个并发请求 | 保存请求 ID、真实帧大小、prefill／decode、按请求命中或跳过原因、真实消费者和恢复；单请求不等待凑批。 |
| 用户参数透传 | 生成上限分别取 1、3、4、16，核对实际转发的 min_tokens、EOS 和采样参数。记录一个输入 token 的请求能否正常推理及其逐项适用性。 |
| 第 6 行位置边界 | 各记录位置 4095 和 4096 的实际算子行为，覆盖用户自选的长 prompt、后续 decode 跨阈值，以及已适配的不同容量部署。 |
| 视觉与 MoE | 同一多模态服务交替发送用户图片及纯文本。无视觉模型拒绝对应能力，独立文本能力照常。dense 拒绝真实 MoE 故障；在合格 MoE 部署核对 router、选择器和 dispatch。 |
| 并发中的持久区和 Native 路径 | 按请求核对输出行、KV 槽／页代际、组内 rank、在途读取者和字节恢复；clean 后资源与审计归零。 |
| 效果报告 | 分别报告算子命中、实际写入、数值变化和最终回答变化；使用真实请求 ID 关联，保留未命中的原因。 |

## 可复核的源码与原件索引

链接指向本次核查的蓝区工作树；上述提交号固定源码身份。

- [41 行交付台账](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/releases/blue-q38-a2-v1-p5-b-20261203/registration/41-row-ledger.json>)
- [参考宿主请求入口](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/dcatpfi_tools/serving.py:116>)
- [图片与生成参数](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/dcatpfi_tools/serving_start.py:73>)
- [五组部署的命名变体](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/dcatpfi_tools/serving_config.py:39>)
- [正式请求范围](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/fault_injection/product_contract.py:18>)
- [普通 Worker 单请求断言](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/src/demoncat/runtime/vllm_ascend/worker_extension/product_observer.py:59>)
- [Batch 逐帧判定](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/src/demoncat/runtime/vllm_ascend/worker_extension/product_batch.py:12>)
- [B8 修复与实机原件索引](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/docs/worker_core_v1/q38_a2_full_20261201/b1-r2-product-20261204/batch-routing-fix.md>)
- [第 6 行 8K 部署门禁](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/src/demoncat/runtime/vllm_ascend/worker_extension/external_context_range.py:14>)
- [套件 TP2 门禁](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/bootstrap.py:76>)
- [KV 探针层数检查](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/kv_engine.py:19>)
- [库行 8、13、33、34 的范围依据](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/docs/worker_core_v1/q38_a2_full_20261201/v1-scope-and-recovery-clarification.md>)
- [第 28 行查询分块](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/fault_injection/sites/fia28_query_partition.py:76>)
- [第 31、34 行形状判定](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/fault_injection/quant_rows_contract.py:41>)
- [第 38 行 TP2 单请求判定](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/fault_injection/sites/collective38.py:40>)
- [第 39 行非有限值约束](<D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-p5-b1-r2-20261204/fault_injection/sites/matmul39.py:82>)