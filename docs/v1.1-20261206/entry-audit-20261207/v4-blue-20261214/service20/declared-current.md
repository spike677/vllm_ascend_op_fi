# Qwen4 精准机理 · 四成员离线验收候选 R4

本次更换产品与验收客户端。R3 冻结版的 11 个蓝区窗口完成了 29/33 个操作，覆盖 24 个主归属行。R3 结果独立列在 `prior-r3.json`，不计入 R4 实测。R4 目前只完成离库安装、命令及 CPU 验证，不能混用 R3 的许可、旧会话、导出文件或客户端。

本包只用于 .84 独立专用实例的验收准备。本包不含写入授权或黄区放行结论。同版蓝区实机证据单独登记，须按 wheel、模型清单、拓扑和公开名核对。保留原 8181、8182 服务。审阅通过的实例使用单 API、两个 EngineCore、每组两个 Worker、EP4、eager、前缀缓存和业务 AnomalyMiddleware。图模式、MTP、外接 KV 和共享业务流量留待另验。包内没有模型权重、许可文件、现场 ELF、业务中间件、重启脚本或插件安装程序。

|范围|本版边界|
|---|---|
|41 行需求|28 行静态可导出，2 行联合只读，11 行未开放。按 `scope-41.csv` 逐项看部署条件和缺口|
|33 个公开操作|命令顺序、原语、版本、协议、ELF 别名与真实注册表参数见 `operations-33.csv`。每个入口 99 个静态动作。全数适用时最多 66 个独立启停周期|
|操作归属|按公开名、原语、语义版本与协议逐项核对。7、10、20、30、31 行各有两个操作。视觉计算精度主归属 16，关联 20、32 的来源只计一次。两种部署的静态范围单列|
|历史实机| `history.json` 关联 9 个 wheel、10 个窗口、24 行、28 个公开操作。仅供查证历史范围，未授予本版或黄区资格|
|本地复核| `offline.json` 记录同版安装、清单、导出、负例和回退。`kit.json` 记录产品和工具提交、文件摘要、批预算以及 CPU 回归集合|

本次沿用唯一产品 wheel 的精准入口。请勿与通用现象包在同一环境重复安装，也不要在本实例使用现象版 Worker、开发模式或旧任务选择器。即使同名动作在另一部署曾有实测，仍需核对本次计划、组成员、读者、恢复和实效。

## 核验与安装

使用已核准的 Linux / ARM64 目标镜像、现有 CANN、Torch、vLLM、vLLM-Ascend、Qwen4 W4A8、业务中间件和对应的本地专用环境。保留环境原有硬件映射和业务依赖。不要在现用服务环境覆盖安装。记录原镜像、旧 wheel 和配置，确保能回退。在隔离的 Bash 终端进入解包目录，先用独立提供的 SHA256 核对归档，再执行以下操作。请勿启用命令跟踪或打印完整环境。

```bash
set -euo pipefail
umask 077
sha256sum -c SHA256SUMS
python -I -m pip install --no-index --no-deps ./demoncatpfi-*.whl
python -I -m pip show demoncatpfi
command -v vllm dcat dcatpfi-registry
```

三个命令必须来自本次专用环境。需要复制环境时使用同版镜像内独立环境或容器。不要设置仓库 PYTHONPATH。若已安装冲突版本，先停止本次验收并在独立环境中处理。产品安装文件摘要、wheel 摘要、清单摘要和验收客户端摘要的含义不同，详见 `kit.json`。保留 `field/commands.json` 与 `field/paired.cfe` 原字节。

## 专用实例准备

先检查独立专用实例的模型路径、端口空闲、四卡健康与排他性、磁盘、共享内存、余量、超时和释放办法。由现场设置环境变量 MODEL 为已授权本地模型的绝对路径，PORT 为本机空闲专用端口，APPROVED_MODEL_SHA256 为独立核准的单模型文件摘要。默认批预算为 4096。若验收条件明确要求 8192，准备时追加 `--max-num-batched-tokens 8192`。必须与全部四个 Worker 的实测配置一致。此参数单独适配，不开启 8182 的外接 KV。预检会读取配置、量化描述和量化权重索引。若文件或语义不符，保留首错并按模型及版本差异复核。不要禁用 QSA、替换业务中间件或改并行参数求通过。

```bash
Q4_RUN=$(python -I -B prepare.py --model "$MODEL" --port "$PORT" --model-sha256 "$APPROVED_MODEL_SHA256")
printf '%s\n' "$Q4_RUN"
source "$Q4_RUN/session.env"
client=(python -I -B "$Q4_KIT/paired-accept.pyz")
common=(--installed "$Q4_INSTALLED" --export "$Q4_KIT/field")
"${client[@]}" check "${common[@]}" --output "$Q4_RUN/checked.json"
dcatpfi-registry export-cfe --paired-field --output "$Q4_RUN/export"
cmp "$Q4_RUN/export/commands.json" "$Q4_KIT/field/commands.json"
cmp "$Q4_RUN/export/paired.cfe" "$Q4_KIT/field/paired.cfe"
```

`prepare.py` 仅生成新的私有目录和启动参数，清单中的 `read_only` 只描述声明本身。目录中的 `session.env` 包含本机测试密钥，不上传、不进归档。单独保全服务运行目录、原始 JSON、独立期望摘要和同版本安装，直到整个实例退窗。另开终端先进入同一环境并从同一目录加载 `session.env`。不得再次运行 prepare 来访问旧代。指定文件缺失、摘要不符、启动身份漂移或旧代回执均应停止后续动作，按原始版本和原件对账，不能热换或回退到内置声明继续清理。

## 原生启动与四成员预检

核对生成的 `serve-argv.json`。命令只使用回环地址，单 API、双 EngineCore、DP2×TP2/EP4、容量 32、批 token 上限 4096 或 8192、前缀缓存开启、eager、无 MTP。业务 AnomalyMiddleware 在参数中排第一，专用 Middleware 排最后，在运行时由外层控制准入。实际异步状态、共享专家分片、FlashComm、SP 和通信路径以现场回执为准。不启用旧插件或旧启动器，不设置 DCAT_DEDICATED_TASK。确认批准的窗口有效后，由现场在第一个终端前台执行原生命令。

```bash
vllm serve "${serve_args[@]}"
```

服务就绪后在第二个 Bash 终端设置 Q4_RUN 为第一终端打印的准确目录，使用同一个用户、同一安装环境和同一挂载。

```bash
set -euo pipefail
source "$Q4_RUN/session.env"
client=(python -I -B "$Q4_KIT/paired-accept.pyz")
common=(--installed "$Q4_INSTALLED" --export "$Q4_KIT/field" --serve-argv "$Q4_RUN/serve-argv.json" --run "$DCAT_DISCOVERY_RUN_ID")
"${client[@]}" startup "${common[@]}" --receipts "$Q4_RUN/start-0" --output "$Q4_RUN/startup-review.json"
```

比对进程实际参数、业务中间件类及顺序、安装身份、启动代际、四个不同 Worker 与 boot、两个有序 TP 组和 EP 的物理所有者。启动检查读取回执，不测试真实执行、签发许可或保证实时状态。确认现场的正常、异常、流式和取消请求、在途归零及真实业务中间件行为。缺成员、重复、错组、旧回执、目标布局或绑定冲突须先处理。不能拿 124 双卡替代。

## 冷启动、可用范围与许可

查看 `startup-review.json` 的 `result.entries`。整个启动视图仍须含全部 33 项、全部四成员及同代身份。每项的 `ready` 仅表示可提交授权审查。检查各成员证据、预期分支和 `missing`。词表通路明确缺标准汇聚时该项为 `not_applicable`，无见证，不执行。未知错误、成员或布局不一致须先查明。保留失败原件。

启动报告中的 `persistent_startup` 单列第 2、21 行。核对服务、API 代际、安装摘要、外置清单和四名成员。旧记录缺少此节时显示 `STARTUP_NOT_RECORDED`。有绑定也不进入 `ready`，不授予持久写入或重启权限。

若第 15 行出现 `warmup_pending`，仅在无许可、无注入、获准的专用实例内执行一次下列命令。它会发真实无注入请求，检查调度与缓存，并以 `dcat list` 重新发现延迟加载的 GDN 读者。若该项已就绪则跳过。使用只读权限管理输出文件。

```bash
"${client[@]}" collect "${common[@]}" --public attention.alias_write_loss --program gdn-preflight --output "$Q4_RUN/gdn-preflight.json"
```

预热结果的 `result[0]` 保存更新的启动视图，`result[1]` 列出仍不可用的缓存项。保留 start-0 和 text-checks 下的原件，不能改写启动视图。对第 15 行仅在更新后四成员都具备实际读者、目标和同代见证时使用更新后的结果。若仍不可用，则不准入该项。其他项仍按原启动视图核对。授权流程必须在首项注入前完成。

## 词表分片与实收

准备脚本仅在专用验收环境设置 `DCAT_HEAD_DELIVERY_SAMPLE=1`。普通产品环境默认关闭。启动审查的 `result.entries[公开名].vocabulary_groups` 按引擎列出有序成员、boot、逻辑词表列区间（左闭右开）、补齐和权重形状。应是标准词表并行与 all_gather。独立 LM Head 并行、分批分片采样、TP1 或绕过该路径的实现不能套用本检查。不得修改现场调度或屏蔽约束求通过。

|行|公开操作|另外核对|
|---|---|---|
|12|`lm_head.vocabulary_collapse`|每组一个目标列持有者，核对词元 10–12、碰撞、两份原址恢复和逐字节证明。非持有者不写，仍参与汇聚和清理|
|19|`lm_head.accumulation_precision`|两个组各自有同一次调用的次序差异和输出差异。仅分段或输出变化不足|
|23|`projection.nonfinite`|核对每个分片首列的 +Inf 到达本组采样入口。保留输出代理定级|
|39|`matmul.accumulation_range`|核对实际分片存储和私有副本余量。含未完成预填的混批会整步跳过，另需全有效波次。记录数值传播，不能证明硬件内部首次溢出|

逐项按下节执行两个入口。审计报告的 `result.vocabulary` 列出分组和缺证。每组每次开启仅在首个适用采样步核对至多两行，发送摘要取自实际变体交给汇聚的非补齐列，接收摘要取自采样器对应列。每个接收者都应与本组每个发送者相符。若原生掩码或其他变换改变了采样输入，保留差异并排查，不能归因为通信故障。`required_entries_observed` 为真只说明两个入口已分别取得持续消费、两组交付抽样和恢复证据。检查 `missing` 与 `full_replay`，不能凭退出码授予现场资格。旧回执的 `unobserved`、单组的 `partial` 均不补签。第 12 行不要以 `changed_all_workers` 衡量覆盖。

## 授权后的逐项验收

由现场独立审批按本代全员见证、范围和有效期签发专用实例的 `permit.json`。未获许可时停止在只读阶段。许可覆盖本次已批准的操作，一次验收固定一份原始许可。刷新许可、模型文件或服务代际时分别留档，不能在原目录混用。测试器独占业务流和维护通道。第 2、21 行联合只读，完整范围需预声明整服重启，包内不开放持久写入和重启。

按 `operations-33.csv` 的顺序选取已获许可的名称。首组为量化饱和、归一化增益、前驱输入借用和激活重量化。每项依次完成 dcat、注册表和审计。每次执行后检查退出状态、四成员清理、缓存、状态回读、健康推理及隔离标记，再手动执行下一条。结果路径只能新建，禁止故障时自动重放写操作或自动批量续窗。以下示例仅在首项已获许可时适用。

```bash
NAME=quant.saturation
"${client[@]}" collect "${common[@]}" --public "$NAME" --program dcat --output "$Q4_RUN/$NAME.dcat.json"
"${client[@]}" collect "${common[@]}" --public "$NAME" --program dcatpfi-registry --output "$Q4_RUN/$NAME.registry.json"
"${client[@]}" audit "${common[@]}" --public "$NAME" --receipts "$Q4_RUN/text-checks" --output "$Q4_RUN/$NAME.audit.json"
```

collect 会真实发送测试请求并执行一次完整周期。它采集基线、开启、业务波次、具名查询、关闭、恢复请求及审计。不要在同一轮再手动注入。若单独演示正式客户端，独立授权后使用 `dcat list`、`dcat show "$NAME"`、`dcat inject "$NAME"`、`dcat query "$NAME"` 和 `dcat clean "$NAME"`，在注入前、期间及清理后发送受控同条件业务。命令示例不产生采集器原件。注册表按 CFE 中完整字面参数执行，pfi_ 为 ELF 别名。注册表成功不能代签现场 ELF，还要核对 ELF 实际展开、返回、原件和同代身份。

## 判读和回退

- 依据原始有效行和每个有序 TP 组分别核对调度、物理补位和读者。双组均要有真实消费用例。组内 TP 复制按同一逻辑请求计，组间允许不同请求。EP 按实际所有者、派发、合并和回传核验，空载成员可能接收远端业务。视觉需有真实图像和卷积调用，缓存命中单列。
- 第 9、11 行按实际生产者和读者验收。W13 融合未暴露 W2 浮点量化源时记 `FUSED_SOURCE_UNEXPOSED`。第 10 行批共享限同一编码事件中不同有效请求。第 20 行文本、视觉变体分开。第 31 行保留 F36 固定倍率，31-A 图退化未开放。
- 31-B 使用 `quant.previous_token_scale`。只对独立分离且共享量化包的主投影实参借用同一请求、同代、同生产者在前一连续位置的原始尺度。索引前缀和本次码保持不变。未暴露、未共享的位置单列。全部不适用时不发放该项许可。两组分别检查无供体、无效、等值、改值和跨步实收，逐秩检查清理时历史释放。两份 TP 分片只计一份调度。dev225 的 qprod225a 和修复算子复采 qprod225bfix31 是历史单引擎 TP2 的 dcat 专项，R3 同版蓝区双入口以独立窗口索引为准。真实四成员的双入口与 ELF 均待现场验证。
- 词表 12、19、23、39 按真实分片、汇聚和采样实收判定。19 需同一调用的次序敏感差异及交付变化。第 38 行是分秩完整缓冲的 INT8 往返后 BF16 SUM。64 个抽样列、真实组和首读只证明已留存调用的相应事实，不能代签 Native 符号、整数传输或三值实现。
- [31-C 专家 W13 融合量化流水同步缺陷](operator-cases.json) 限 910B4 单卡、合成输入和指定 A8W4 内核。原版留档 288 行中 254 行尺度与编码同错，完整回移和仅补写后等待分别为 0 行。没有运行时命令或黄区资格。W2 改参、篡改返回值、单见 −128 都不能替代原生竞态证据。历史 L0 W13 差异先于 L3 的 31-B 目标，成因仍待独立确认。
- 每次 query 核对同一代际、全组身份、累计执行与实际读者。文本、缓存、词表、局部角色和注意力按 TP 组分列累计业务步 completed_steps、留样步 retained_steps、省略步 omitted_total。当波的 wave_steps 和 schedule_omitted 单列。一个 TP 组的两份分片只计一份调度。缓存每成员按 min(512, floor(2048 / 位置数)) 保留请求关联，其他局部角色、词表与注意力最多 512 条，调度最多 96 步。大批次未留样后，小批次可能重新留下记录。不能根据留样下标推定连续位置。
- 省略后的累计计数仅用于核实持续执行及读者。具体槽位、供体、归属、同次调用和请求输出只能按实际明细认定。MLP 和注意力的 changed_by_shard 为留样内的改动，未留样的命中调用另列。第 24 行还需同一请求不同位置实际复用计数，部分交付仅能核对保留位置。
- 组合量化和专家路由分别列出每个成员的明细长度和共同可回放步数。独立核对每步明细和各层累计、目标归属、实际分派与回传。明细封顶的 7/13 只记已核的前缀和持续运行计数，不能认作全程逐槽复核。缺失首步证据、版本或代际不符、早于容量省略、读者缺失、清理失败均需处理。视觉按真实卷积、后继和缓存核实，不能从样例数量推断实际调用数。
- [第 34 行形状补件](matmul-shape34.json) 来自 310P 盘古 7B 的历史报告。输入只有 X 和 W，独立加数按实际计算图取证。核对原张量、布局、编译方式、实际融合与转换位置前保持未开放。
- 视觉 `image_delivery` 按组去重。分列 `projection_calls` 和 `images_read`，同图内配对总数与有留样的配对另计。第 16 行只验卷积操作数截尾，第 17 行只验普通卷积补边，第 32 行只验输入 E4M3FN 往返。
- 第 26、28 行均为代理。按波次、层与分片查看 `proxy`。第 26 行只改首个合并读者的私有残差参数。第 28 行的 `above_128_visible` 仅计已留样且有交付的逻辑键数超过 128 的位置，不代表跨过 GBSA 物理块边界。未留样不推断。
- 第 38 行按真实增量计有效改值并实收的步数。每层保留前 32 份数值明细，调度另有 96 步与 512 条请求边的上限。核对累计与省略数，`full_replay=false` 不能认作完整回放，`schedule_complete=false` 也不能认作所有请求均已核对。清理状态、文本逐位一致、业务效果和独立评分分开报告。缺分不得填零。
- `raw_verified` 只表示原始凭据复核。需独立确认现场 ELF 的别名、实际展开、返回码、JSON、全员身份与代际。采样次数或启动时发现数量不能代替实机验收。

失败、超时、未知状态、未清除标记或结果分歧时保持入口隔离。不得自动重发写操作、移除隔离标记、强行放流或恢复其他维护者的暂停。先保存首错和所有成员状态。可证明是本代本会话时按现行流程核对具名 query 与 clean。若未证实恢复，停止后续验证，交由现场授权人员对账。重启需另批，不能记为在线恢复。

保留原始启动参数、清单和摘要、版本、start-0、预检与各操作回执、text-checks、实际库与 ELF、恢复和退出记录。许可、测试流量和运行凭据留在受控位置，外送前另审。退窗按原有服务管理规范仅结束本次专用实例，核实四卡和端口释放。先确认无运行实例依赖本环境再执行 `python -I -m pip uninstall demoncatpfi`。按记录恢复原专用镜像或用保留的原版 wheel 离线安装，核对入口和正常推理。不得影响原业务、覆盖原发布包或修改 LATEST。
