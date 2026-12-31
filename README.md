# DemonCATPFI

DemonCATPFI `0.5.0.dev2026123105` 在隔离的 vLLM-Ascend 服务上复现输出异常，验证一次前向计算中哪些张量发生变化、哪一个算子首先读到变化，以及停注后服务是否恢复。两条执行路径使用同一份纯 Python wheel 和唯一的 `DemonCATWorkerExtension`。

[部署与操作](MANUAL.md) · [架构与张量数据流](docs/ARCHITECTURE_AND_41_MECHANISMS.md) · [41 条标准机理](docs/PRECISION_41_TAXONOMY.md) · [开发者手册](docs/DEVELOPER_GUIDE.md) · [ToolRepository 对接](docs/TOOLREPOSITORY_INTEGRATION.md) · [演示PPTX与Word交付件](docs/deliverables/README.md)

## 选择部署方式

| 需求 | 启动方式 | 控制与恢复 |
| --- | --- | --- |
| 场景 1，核对算子读写、切换精准机理与通用现象 | 原生 `vllm serve`、`--enforce-eager`、统一 Worker 扩展及 `dcatpfi_tools.service_dedicated.Middleware`。支持 `--api-server-count` 为 1 至 N。 | 多前端共用一个主控和 0600 的 `control.sock`。全体 EngineCore 在步边界排空，默认 90 秒。清理确认后可在同一实例双向切换。 |
| 场景 3，复现通用输出异常 | 只加载统一扩展。支持 ACLGraph 和适用的 MTP、DFlash、DSpark 线性投机路径。 | 隔离回环开发接口。`scope=auto` 保护可识别的思考与工具调用。仅见首组时合并同一启动代全组回执。 |

在产品解压目录执行以下命令。目标镜像应已具备原生推理栈。部署方按批准的产品摘要核对制品。

```bash
sha256sum -c SHA256SUMS || exit 1
python -I -B reconcile.py || exit 1
python -m pip install --no-index --no-deps ./demoncatpfi-0.5.0.dev2026123105-py3-none-any.whl
```

场景 1 的 `permit` 可填单项、按需子集或全部 46 个精准规范名。双采样器可以同列。启动只为当前适用且全秩证据齐备的已授权目标签发凭证。显式调用跨模型项时，`show` 给出不适用原因，启用返回 `SERVICE_ITEM_INAPPLICABLE`。采样器错配返回 `SERVICE_SAMPLER_MISMATCH` 和 `applicable_command`。两类拒绝均返回 `RC=4` 与 `state_unchanged=true`。

当前 wheel 的 SHA-256 为 `4fe21704d6ead756e60626dc82f4b175e363747f3e47a8d02db3ed5b30a2a5a8`。

`model_sha256` 可省略。启动时按实际加载的清单字节计算摘要，显式提供时逐值校验。原生服务可以和业务中间件共存，控制中间件只声明一次。精度命令遇到本地连接失败时，请查看 `JSON_FILE` 中的 `control_transport_error`。只读请求或变更请求尚未发完时返回 `RC=4` 和 `state_unchanged=true`。变更已发出但未获完整回执时返回 `RC=5` 和 `status_unknown=true`，先查询同一实例的状态。

在 V4.1 的 DP 与 TP 并行部署中，注意力的有效词元数可以小于外层张量的物理行数。第 26 行仅改私有残差的有效前缀，第 38 行按发送缓冲区量化且分开计数，第 39 行只在有效行构造全 K 抵消输入。三项按本秩核验原始张量与停注结果。

按[操作手册](MANUAL.md)选择清单、配置 `permit`、启动服务。在相同服务账户、容器和 HOME 中执行 `dcat list`、`dcat show norm.output_gain` 与 `dcat list --effects`。以下示例要求场景 1 已授权归一化增益，且基线请求正常。逐步核对回执，中途失败也要确认同代清理。

```bash
dcat inject norm.output_gain
# 发送真实的同题请求并保留响应
dcat query norm.output_gain
dcat clean norm.output_gain
dcat query norm.output_gain
```

确认全组停注、挂钩归零与相关数据恢复后，复发基线请求。可另起一代验证 `effect.repeat`。另一命令入口为 `dcatpfi-registry enable/status/disable`。一次只运行一项操作。

## 机理、角色与命令

* **41 条标准行**中，35/35 条在线推理主行可验证。第 1、4、5、25、29、36 行属于部署、制品、异构硬件或独立通信任务。
* **45 个精准操作**对应 46 个静态精准段。第 24 行由实例在 `sampling.exponential_noise` 和 `sampling.repeat_counter` 中择一。加上 8 项通用现象，宿主有 **54 段、162 条动作**。7 个 CLI 兼容输入映射到规范名。
* **18 个 Role**将模型位置映射到真实张量和首读者。`prepare_inputs` 依据请求身份、调度量和本地布局建立有效行 `spans`，排除填充。投影、标准分页 KV、576 维 MLA 联合 KV、GDN 状态、路由和反排列合并分别核验。
* **视觉补丁**支持 2D Linear、单批三维线性输入、4D Conv2d 和 5D Conv3d。按真实几何处理空间填充。私有操作数进入真实计算，持久参数保持原值。可与 msProbe 的 L0、L1 和 mix 配合。
* **恢复**按离散结构核对参与秩。原址还原要求本秩 0 ULP 并逐字节一致。第 2、12、21 行用 64 KiB 分块流式写入，原始权重快照为零。原生 `reload_weights()` 无法验证恢复时全前端 HTTP 503 隔离，并报告 `RESTART_REQUIRED`。

## 模型与验证范围

[正式清单](models/)涵盖 `q4`、`q4_bf16`、`v41`、`muse15_bf16` 和 `muse15_w8a8`。对兼容的分支可用 [draft 与 check](tools/model_manifest/) 生成、复核自建清单。实际可用操作取决于子层格式、运行时签名、并行布局、授权和读者可见性。

| 环境 | 实测或核验结果 |
| --- | --- |
| 黄区 87，DeepSeek V4.1-Flash-1214-w4a8 | v0.35.0rc1-a3，DP2×TP4 / EP8。融合 MegaMoE 通过 34/34，含容量源不可见与双前端隔离的预期行为。非融合 AlltoAllV 与 MC2 两分支全部通过，失败和拒绝均为 0。 |
| 黄区 87，Muse Glimmer 1.5 30B BF16 | v0.32.0rc1-a3，52 层 TP4。30/30 项通过。长请求覆盖 13/13 个全局 FIA 层，词表在线重载成功。 |
| 黄区 87，ToolRepository 打包态 | 54 段和 162 个动作对账通过。`norm.output_gain` 命中 1,664 次，`effect.repeat` 复读生效并清理恢复。 |
| 124 多模态服务 | Qwen4 W4A8 全权重与 Muse BF16 八层样板完成 20 个精准闭环。128 次逐秩命中，134 次聊天 HTTP 200，失败、拒绝和清理后残钩均为 0。四维 Conv2d 在 CPU 另行验证。 |
| 无卡预检与模拟 | 0.32、0.35 及 Qwen4 专用镜像共 6 组 A2/A3 预检。A5 模拟通过 296 例，物理 A5 验收待设备到货。 |

黄区结果采用 87 实机正式签认，原始回执保存在黄区隔离验收机。详细场景、层号、命中与调用分母见[实机对照](docs/ARCHITECTURE_AND_41_MECHANISMS.md)。
