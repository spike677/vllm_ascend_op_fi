# 契约维度与事前影响报告

本页落实 2026-12-08 的 d77d02e6 补充。只改文档目录与离线工具；ca63、ca64 安装包不包含这些改动。标注用于确定下一次审查范围，不生成绑定，不替代消费或恢复证明。

## 数据边界

- `entry-contract-catalog.json` 记录经源码核对的 `depends_on`、具体依据、生命周期说明和开启期间的影响范围。后两者是说明，不是可执行恢复策略。
- 源码结构审查仍使用由原件生成的 `reviewed_source_contracts*.py`；不另建手写 JSON 白名单。
- ABI、符号、设备型号、CANN、驱动和固件是每次部署的采集事实。版本字符串或同属 A2 均不等于 ABI 兼容；910B3 与 910B4 的具体型号差异仍须保留。
- 语义等价、算子配对、参数角色、alias、恢复和准入仍由代码及当次运行证据判断。JSON 不包含这些判断的开关。
- 不建 `profiles/`，不预建 Generic/Model/Runtime/Backend/Hardware/Deployment 六级继承。

## 工具与输入

`tools/deployment_impact_report.py LEFT.json RIGHT.json --catalog entry-contract-catalog.json --output REPORT.json` 只读三个输入；输出必须是新文件。输入如位于原件的嵌套对象，可用 `--left-at`、`--right-at` 指定 RFC 6901 JSON Pointer；不默认取第一个 rank。

比较以下事实字段。字段不存在、为空或明确标记 UNKNOWN/NOT_OBSERVED 时保留为未知，不用版本号推导源码、schema 或 ABI。这里列的是工具读取的字段，不是要求维护的新配置档案。现有原件没有的字段先报告缺口，后续由只读采集工具输出事实，不能人工填“兼容”。

| 维度 | 记录字段 |
|---|---|
| model_structure | model_class、model_config_sha256、observed_model_config_sha256、module_structure_sha256 |
| quant_scheme | quantization_config_sha256、actual_quant_methods_sha256 |
| runtime_source | software.vllm、software.vllm-ascend、runtime_source_manifest_sha256、observed_runtime_sources_sha256 |
| torch_npu_schema | software.torch、software.torch-npu、operator_schema_manifest_sha256 |
| cann_acl | cann_version、driver_version、cann_binary_manifest_sha256 |
| native_abi | native_library_manifest_sha256、native_abi_observation_sha256 |
| hardware | hardware.soc、hardware.sku、hardware.firmware |
| topology | topology.tp、topology.ep、topology.pp、topology.pcp、topology.dcp |
| exec_mode | launch.enforce_eager、compilation_config、enable_chunked_prefill、max_num_seqs、max_num_batched_tokens、plugins |

`source_manifest_sha256` 是产品身份，不能冒充 vLLM 源码清单。`model_artifact_manifest_sha256` 是制品身份，不能冒充模型结构。镜像、产品、模型制品的变化另列在 `identity_changes`，不能静默忽略。

报告分为已知变化、变化但字段不全、证据不足、已记录事实相同四类。即使最后一类也不代表兼容。报告输出字段摘要 SHA，不输出设备地址、用户名或身份字段原值；保留输入文件 SHA 和对象选择路径供追溯。

依据目录中的依赖关系传播影响：C20 改变会影响依赖它的 KV 契约；公共底座的变化覆盖引用它的公开项。由目录的内部配方归并公开名，`vision.compute_precision` 不重复计数。新增维度或缺少审查依据时工具拒绝生成报告。

## 现场验证后的衡量

事前报告不填写复用率。收到 .86 原件后，按公开名逐项记录“直接复用 / 只改数据 / 改代码 / 不可用 / 证据不足”，同时保留 `fixed_layer`、实际变更文件、原件 SHA 和实际人工耗时；人工耗时未知则留空，不用机器运行时长代替。

将预测需要审查的契约与现场变化、拒绝、成功绑定逐项对照，单列漏报和过度预测。只有实际绑定、消费、恢复通过，才计跨环境直接复用。目前 .86 原件尚未到达，不用文字回执生成现场通过数。

## 将来确有模型族档案需求时

先由缺口报告说明需求，再实施：封闭格式与 `schema_version`，有限谓词、禁止 eval/地址/执行层；JSON SHA 进入身份，变化使已有绑定失效；随候选编号发布并回归，解释语义改变升 schema；用归档普查原件回放且逐项核对目标；按维度以 SHA 组合引用，不继承。工具起草后人工审查，被检查部署不生成自己的放行规则。

模型角色路径的数据化等待第二模型或 .87 的实际缺口；同一个 Qwen 模型的 .86 试验不能单独证明模型泛化。

现有 `dcat.contract-survey.v1`（显式选择某个 rank）和 `dcat.model-capabilities.v1` 可直接读取：先验证记录自身 SHA，再从实际模块树、类型、量化类和已知组事实提取摘要。`observed_*` 只覆盖原件已记录的字段/函数，不冒充完整 config 文件或安装源码清单；EP 未知时不能由 `enable_expert_parallel=false` 补造 EP 组。字段状态 `known/unknown` 按原件保留。

## 当前交付状态

38 项源码标注由 `tools/review_ca63_catalog_annotations.py` 固定核对 ca63 的 465 个文件及所引用的基础 wheel 原件；Native HCCL 和 postwrite 区域 ABI 分别引用各自实现，不混用。ca63 已完成 61/61 独立复核，正式目录与自动总表已更新，32 个契约有实际绑定观测，其余保留未观测/阻塞状态。`tools/generate_injection_point_map.py` 用独立复核通过的窗口和逐文件 SHA 提取实际 binding 位置；归档 ca05 的只读算子另列，不能当作 ca63 可开启位置。

影响工具 16 项检查、总表生成器 3 项检查均通过。ca05 实物普查记录已回放，未采集字段仍列为缺口；当前没有 .86 原件，因此不报跨环境复用率。

正式目录 SHA 为 `efe056c1753c17e35a0f4a4096ac30767212452ac9f56d864ce58197cf6c6db8`。已用该正式目录重放 ca05 rank0 原件，以及 ca63/0.26 安装身份对 0.30 无设备部分事实的比较；输入选择路径与全部 SHA 在两份 `deployment-impact-*-final-replay.json` 中保留。后者仍是工具验证，不是 ca65 的正式事前预测，更不是 0.30 实机通过证明。
