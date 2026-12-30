# 新增模型配置与新增故障接入指南

本规范适用于 Precision。先用[分类总表](PRECISION_41_TAXONOMY.md)确定首个错误对象。现有计算边界能表达的变化走外置清单或张量边界 Contract。只有核内可见的生产与消费关系另走独立 Native Provider 评审。任何静态通过都不授予现场注入权限。

## 一、新模型能否只增加一份 JSON

**判断标准**　当投影的物理布局、分片和首读者可以由现有适配器表达，所需 Role 的生产者到首读者也落在[已审核注册表](../fault_injection/b3/bindings/registry.py)内时，只需增加一份 `models/<profile>.model.json`。同一份清单服务于不同镜像和硬件。模型名只作身份或展示标签。W9 有 54 条注册记录，展开 `names` 为 65 个候选。以实际安装的表为准。

### 生成、核对

在源码根执行[离线工具](../tools/model_manifest/__main__.py)。用与源码匹配的已核验 wheel，安装在隔离环境或独立空目录。下面的 `--site` 指向后者，普通虚拟环境按其已安装路径解析时可省略。预先建好独立的审核目录。输出文件必须尚不存在。

```sh
python -m pip install --no-index --no-deps --target /review/site "$APPROVED_WHEEL"
python -I -B tools/model_manifest --site /review/site draft /models/fifth \
  --profile custom_hybrid --output /review/fifth.model.json --report /review/draft.json
# 人工核实并定稿后，用独立审核记录中的原始文件 SHA256 复验
python -I -B tools/model_manifest --site /review/site check /review/fifth.model.json \
  --expected-sha256 "$APPROVED_SHA256" --metadata /models/fifth --report /review/check.json
```

- 输入必需 `config.json`，可独立提供 `quant_model_description.json`、`model.safetensors.index.json` 或 `quant_model_weights.safetensors.index.json`。两个索引共存时映射须相同。独立线性布局的清单只接受标准索引名，另一种索引的真实摘要单列在 `evidence` 内。工具不打开分片，不执行模型目录代码，不连服务、不读现场许可。元数据只读，报告写到新文件和标准输出。
- 先按结构证据识别独立线性、独立索引或联合索引布局，再从[受审清单](../models/README.md)取得 ABI 候选，重算层区间、组件及物理投影分组。多份同类参考并存时可以给 `draft` 加 `--reference /review/reviewed.model.json` 缩小选择。未知布局保留不完整草稿和 TODO，不猜测调用关系。
- 两个子命令可加 `--modules /review/modules.json`。在**可信镜像已构造的 CPU 模型**上，用 `tools.model_manifest.draft.module_tree(model)` 取得完整的模块路径到类名映射，用 JSON 保存。保留别名，使用与清单一致的顶层对象。工具据此核对路径、建议唯一解码层根和同叶路径。runner 的采样分支仍需现场核实。
- 返回 0 表示静态检查通过。检查 `validation.Selection`、`validation.validate_roles`、`roles`、`errors`、`todo` 及 `qualification_granted=false`。每个 Role 列出已登记的 `candidates`，`proposal` 给出本次建议。逐一复核 `review` 和候选缺口。返回 2 表示失败，读入或写出错误见标准错误，不能使用不完整草稿启动。

### 定稿核对单

1. 核实 `identity` 的外层、文本类型、架构和配置类。复核 `projection.geometry` 的层数、维度、头数、逐层数组及索引共享。按清单的 `layer_roles.layer_types` 解释层型。同名 `full_attention` 在 Muse 是全局 NoPE，在 Qwen4 是索引注意力。
2. 核对 `families`、`binding_groups`、分片顺序、路径后缀、实际 dtype 和权重伴随字段。打包 QKV 必须分查 Q/K/V 描述及各自 weight、scale、offset。检查副本和真实零偏移。索引只列键，不能证明张量值。`paths.capabilities` 始终引用物理投影族。
3. 声明全部 18 个 Role 的位置和状态。可用项指定 scope、path、reader、adapters 及适用层族，读者须与 `readers` 一致。缺结构用 `null` 或带原因的 `not_applicable`，证据不足用 `blocked`。检查 MoE、视觉、旋转、共享权重的实际存在性。对合成混合架构，不能从专家数量推断真实通信分支。
4. 标准 Dense 如无滑窗、QK 特殊倍率、输出倍率或 softcap，可以省略对应的可选几何值或写 null。全局 RoPE 的层类型映射为 `full_attention → rotary`。无门控的四个投影族选择 `direct_attention_denominator`，单次带权归一化选择 `weighted_rms_norm`，残差由后续 RMSNorm 合并时选 `fused_residual_norm`。独立词表的无截断首读选 `nonfinite_head`。共享词表记录真实同存储引用，核验输入与输出两侧的传播。真实模型与草稿不符时应改清单或补经审核的分支。

五份标准清单均在 `layer_roles.pcp` 声明 #8，与 #26 复用 `residual_destination` 角色。`ReplicaDiscovery` 按 DP 引擎、TP 与 PCP 实际有序成员核验二维分组，组内独立验证汇聚和恢复索引。`PCP=1` 显示 `PCP_NOT_ENABLED`。`PCP≥2` 时自动选择恢复读边，依赖未分割行映射的操作显示 `PCP_LOCAL_ROWS`。

线性投影按实际调用解释 `x2_offset` 和偏置。反量化使用 `(w.float() - offset) * weight_scale`，按原输出语义加一次偏置。#34 有浮点偏置时比较乘积与偏置相加前后的 BF16 转换，无偏置时用分段乘积。只交付晚转对齐原值、早转相差 1 ULP 的结果。
5. 保留 `dcat.model.1`、`revision=2` 和 `projection.metadata_policy="audit_only"`。`metadata_audit` 的 matched、diff、missing 只作溯源。身份、几何、真实张量、清单自身摘要、安装归属、许可和恢复字节仍强校验。外置文件经审核后用其原始字节摘要配置 `model_sha256`。

按[原生服务配置](../models/README.md)用 `~/.config/dcat/accuracy_injection_precision.json` 选清单。先省略 `permit` 做只读发现，通过后只授权评审过的操作。并发实例用 `DCAT_CONFIG` 和独立私有 socket。沿用原生 `vllm serve`、eager、DedicatedWorker 与 Middleware，不写框架的 `--additional-config`。当前精准线阻断投机和外部共享 KV。

**需要扩展 Python 的条件**　新算子调用边或新物理 ABI 超出现有定义时，先保留缺口。在 [bindings/](../fault_injection/b3/bindings/) 内实现小型适配器，登记 BranchAdapter 的作用域、叶路径、层族、读者和候选名。新 ABI 还需补布局探测、几何与投影校验、实际挂载和恢复。补齐同名异义层、改名架构、未命中和错读反例。禁止按模型名分叉或让 JSON 指定可执行回调。

## 二、新增算子张量边界 Contract 的四步流程

1. **定义契约**　在 [service_catalogue.py](../fault_injection/b3/service_catalogue.py) 描述行号、对象、数学扰动、保持量、消费和恢复，复用唯一匹配的语义 Role。同步[公开名称](../dcatpfi_tools/b3_public_names.py)、版本与台账不变量。新增变体先判断是否共用行号。批次、标签或扫描槽不能派生第 19 个 Role。
2. **绑定与实证**　在注册表复用或新增受审分支。四维分别核对模型制品、镜像签名和 AST（含 [patch 覆写链](../tools/framework_analysis/patches.py)及 MRv1/MRv2）、HardwareProfile 与运行时算子、ReplicaDiscovery 的有序并行组及复制关系。启动时可共绑多分支，首调核实真实 callable、形状、首读和旁读。按实际分支计数，未暴露融合源报 `FUSED_SOURCE_UNEXPOSED`。由 `CompositePlan.resolve()` 去重，单个 `CompositeSession` 负责全员启停与回滚。
3. **声明与验收**　更新清单、引用、摘要和许可。复核两套 CLI 与 CFE 导出。用独立入口分代跑基线、注入、消费、停注、恢复和自然波动对照。持久操作获本轮许可后按 64 KiB 分块原址写入，`snapshot_bytes=0`。停注在当前 vLLM 配置中调用 `reload_weights()`，按本秩流式 SHA256 核对原始字段及派生副本。全部恢复后重新开流。原生重载失败、无盘 dummy 或还原未证实时保持全前端 HTTP 503 隔离，按 `RESTART_REQUIRED` 重新拉起实例。
4. **溯源与构建**　对齐 [contract_trace.product](../tools/service_validation/contract_trace.py) 与 [implementation_map](../tools/service_validation/implementation_map.py) 的 PRIMARY、SECONDARY、`locations()`、绑定输入和入口读者。核对实际实现符号，更新分类表、正反例与动态导入清单。对已提交代码运行以下门禁。

```sh
python -B -m tools.service_release.build /review/new-build --commit HEAD \
  --inventory docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20/modules.tsv
```

[build.py](../tools/service_release/build.py) 从提交归档独立构建两次，比较字节，核对模块、依赖、RECORD 与[机理溯源](../tools/service_release/mechanism_check.py)。检查 `build.json`、`modules.tsv`、`mechanisms.json` 和 `working-copy.json`。当前机理表覆盖 q4、v41，新增模型须另做清单与真实分支测试。补离库安装、升级回退、删除模块反例、全量 CPU、目标镜像无卡预检与隔离实卡验证，分别记录范围。

## 三、核内故障的 Native Provider 接入规范

**适用边界**　[31-C 隔离案例](v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20/operator-cases.json) 的对象是 A2 上 A8W4 MSD 的 W13 融合算子 `torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2`。SwiGLU 写回后，首读是同一行绝对值归约，错误可同时改变 INT8 编码和 FP32 尺度。已有证据限于固定路由和合成输入的隔离算子对照，未证明设备逐周期时序、历史根因或在线命中。31-A、31-B、固定倍率各自单列。以下是新增 Provider 的验收要求，31-C 当前未开放在线命令。

| 阶段 | 必须证明的事实 |
|---|---|
| 受控制品 | 在目标 CANN、SoC、编译器、算子 ABI 与 tiling 约束下分别编译参考版和受控试验版 Custom OPP/DSO。固定源码差异、构建参数、布局与对照输入。独立交付和加载，不替换现场 CANN，不把二进制或全局预加载塞入通用 wheel。 |
| 启动 S2 | 每秩对照批准记录核验实际加载路径、build-id、SHA256、导出符号、签名、设备内核和真实分派。只读发现不得武装。错误库、缺符号、错版本或未暴露目标边时拒绝对应能力。 |
| 会话门禁 | 私有 SHM 限本方访问，存放 owner、generation、rank、hit_budget 及会话状态。TLS 只传当前调用上下文。所有成员 prepare 验证后才共同启用。四项匹配、分支与输入符合时才原子预留一次预算，未授权、跨代、重入、预算耗尽均走原始路径。 |
| 异步消费 | 把不可变代号和预留号绑定到实际流与完成事件，禁止异步回调重读易变 TLS。分别记候选、预留、提交、完成、真实首读、失配及失败。只凭入口调用数不能结算命中。并发总量不得超预算，完成不明不得复用额度。 |
| 停注与归档 | CompositeSession 先关新预留，排空在途工作再解除绑定。逐秩对账代号、命中、在途、原址恢复以及缓存，回收 SHM/TLS。超时或无法证明恢复时关流隔离，按契约要求重启。重复 clean 幂等，旧代迟到事件不得记到新代。 |

验收须同时有未武装基线、受控故障、修复对照、超额与跨代反例、全员停注后复验。保存生产者到真实首读的核内证据、保持量和输出差异。未取得该证据只能标为核内离线诊断。禁止用 Python 改输出、替换尺度或伪造命中冒充核内同步竞态。
