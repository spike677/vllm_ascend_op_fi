# 精准注入的原生服务配置

W17 接受完整的 10 项、12 项历史投影引用或同包的 13 项引用，混合清单被拒绝。升级时建议按同包文件重新计算摘要。

五份外置清单均为 `dcat.model.1` revision 2。部署时只选一份，用本机模型文件、源码接口和并行组的实际信息完成绑定。清单的静态候选数不代表授权或实测数量。

| 模型 | 清单 | 主要读者 |
| --- | --- | --- |
| Qwen4 BF16 | [q4_bf16](q4_bf16.model.json) | QSA 浮点输入、线性注意力、未量化 MoE。31 个常规候选，10 个整数操作、2 个标准 FIA 操作不适用 |
| Qwen4 W4A8 | [q4](q4.model.json) | QSA、线性注意力、MoE |
| Muse 1.5 W8A8 | [muse15_w8a8](muse15_w8a8.model.json) | 逐词元动态量化、Dense SwiGLU |
| Muse 1.5 BF16 | [muse15_bf16](muse15_bf16.model.json) | BF16 私有输入与输出投影 |
| DeepSeek V4.1 | [v41](v41.model.json) | MLA 联合 KV、索引查询、MoE 与指数噪声采样 |

在同一用户的 `~/.config/dcat/` 下放置 [q4.model.json](q4.model.json) 和以下 `accuracy_injection_precision.json`。示例只授权同一隔离测试实例上的两个局部权重操作。去掉 `permit` 即为只读。配置文件不能允许组或其他用户写入。

```json
{
  "model": "q4.model.json",
  "model_sha256": "57e116b02d846aea61987e4f3d1615b079d3a41d1fca4f66fa7a99ee91236f4d",
  "permit": ["weight.requant_bias", "weight.scale_corruption"]
}
```

清单摘要绑定文件原始字节。修改 `profile` 等字段后，需重新计算摘要并重启服务。保留 `paths.capabilities` 的物理投影族引用。旧版 Qwen4 清单在内存补齐角色，原始文件和摘要不变。每个操作只绑定选定角色。共享 `lm_head` 由当前操作独占。

### 模型发现与审计

五份清单都使用 [BranchAdapter 注册表](../fault_injection/b3/bindings/registry.py)。每个角色声明作用域、相对路径、首读者和可选分支。以清单自己的 `layer_types` 映射判定层族。无对应物理角色时填 `null` 或带原因的 `not_applicable`，未证明的分支填 `blocked`。路径只能选取已注册的算子边界，不能指定可执行代码。物理投影布局、实际张量类型、形状、分片和首读者仍须匹配。

`projection.metadata_policy` 为 `audit_only`。模型目录中的元数据只产生 `metadata_audit` 的 `matched`、`diff` 或 `missing`。模型加载器需要的文件仍由框架读取。模型身份、几何、清单自身的 `model_sha256`、安装归属、许可和恢复摘要照常强校验。

## 启动与控制

在装有精准代码的环境中，沿用模型的原生加载选项。以下示例使用单 API、单引擎、TP2 的 Qwen4 W4A8。需开启 eager，不启用投机或外部共享 KV。两个扩展项均由 vLLM 原生载入，框架自己的 `--additional-config` 无需更改。

```sh
vllm serve /model --tensor-parallel-size 2 --quantization ascend --enforce-eager \
  --worker-extension-cls dcatpfi_tools.service_dedicated_worker.DedicatedWorker \
  --middleware dcatpfi_tools.service_dedicated.Middleware
```

单机多实例时分别指定 `DCAT_CONFIG` 为绝对配置路径，每份配置使用不同的私有 `socket` 路径。服务和两个命令行使用相同的配置。默认路径为配置目录下的 `precision/control.sock`，父目录权限 0700。不要向模型请求添加测试密钥。注入面向整个服务，测试时隔离业务流量。

```sh
dcatpfi-registry export-cfe --paired-field --output ./commands
dcat inject weight.scale_corruption
# 发起推理请求
dcat query weight.scale_corruption
dcat clean weight.scale_corruption
```

`commands.json` 给出两套命令，每次使用同一入口完成一代。先确认当前代已清理，再切换操作。在线导出反映实际采样分支，离线导出仅描述候选。授权 #27 后，正常解码或按需 show / inject 可完成冷启动加载。查看状态时核实两秩读者和命中次数，不能仅凭启用成功认定命中。

## 恢复范围

Qwen4 的第 2、21 行绑定清单声明的 W8 投影。持久操作获本轮许可后按 64 KiB 分块原址写入，`snapshot_bytes=0`。停注在当前 vLLM 配置中调用 `reload_weights()`，按本秩流式 SHA256 核对原始字段及派生副本。全部恢复后重新开流。原生重载失败、无盘 dummy 或还原未证实时保持全前端 HTTP 503 隔离，按 `RESTART_REQUIRED` 重新拉起实例。

A3 融合投影不得假定存在独立的索引尺度。缺少可验证的专家返回映射或未暴露中间量的完全融合路径会报告局部缺口。第 26、28 行保留代理语义。模型发现、静态命令导出和单引擎实测均不能替代四成员验收。

## Muse 1.5 Dense

| 52 层清单 | 文件 SHA256 | 静态候选 | 投影 |
|---|---|---:|---|
| [W8A8](muse15_w8a8.model.json) | `c3abee647e3aba137d9f0bd7f9b424a8d49506ea1369030ecac2151536f1c1f9` | 37 | 13 个投影操作 |
| [BF16](muse15_bf16.model.json) | `b2c483b3c6cc8ff398c587f9a43452f2cd43ed9588a59bdca1c24080b0d2dbad` | 28 | 3 个浮点投影操作 |

将配置的 `model` 与 `model_sha256` 换成同一行的值，按导出结果逐项授权。BF16 启动去掉 `--quantization ascend`。清单是外置输入，`profile` 只作标签。52 层有 260 个物理模块，416 个逻辑投影。词表单独绑定。四层合成夹具需另写清单，调整层数、分层数组和投影层号，并重新绑定派生清单摘要。

`full_attention` 对应全局 NoPE，只有 39 个滑窗层绑定 RoPE。32 个 Q 头和 2 个 KV 头在 TP4 下每秩为 8Q、1KV，按有序 TP 组内的序号 0/1、2/3 各复制一个 KV 头。Dense 不申请 EP 组。空角色和不适用的操作不导出。第 14、40、41 行使用 `standard_paged_kv`，在单请求、单有效解码词元下核实写后槽位和真实读者，当步原址逐字节还原。第 40 行需同一页有可区分的连续历史槽。第 28 行 `standard_attention_denominator` 按可见因果键重算，滑窗含至多 2048 个历史词元和当前词元，全局层读全部前缀。只替换门控前的私有输出，核对乘法结果与输出投影首读。无偏置 Linear 只支持第 20 图像支路和第 32 行。

W8A8 第 2 行由 `projection.weight_target` 指定物理模块，第 21 行逐一核验全部所选尺度。按目标子模块自身的 dtype、布局与读者判定 #39。Muse W8A8 可绑定未量化 BF16 `lm_head`，按行分块寻列并保持完整 K 维，无整块权重体积上限。 第 23 行按实际选列和符号核对汇聚与软截断。四层实测与 52 层现场验收分列。

## Qwen4 的两个可选分支

默认 Qwen4 W4A8 清单在普通拓扑导出 41 项。五份标准清单均在 `layer_roles.pcp` 声明 #8，与 #26 复用 `residual_destination` 角色。`ReplicaDiscovery` 按 DP 引擎、TP 与 PCP 实际有序成员核验二维分组，组内独立验证汇聚和恢复索引。`PCP=1` 显示 `PCP_NOT_ENABLED`。`PCP≥2` 时自动选择恢复读边，依赖未分割行映射的操作显示 `PCP_LOCAL_ROWS`。 另选下表 #19 门控分支时，更新对应角色、读者和清单摘要。

| 场景 | 角色及完整替换值 | 同步修改的读者 |
|---|---|---|
| #19 选择门控归约 | `head_reduction` → `{"scope":"decoder","family":"decoder","path":"mlp","adapters":["router_reduction"],"reader":"router._compute_routing"}` | `gather_vocab_shards` → `router._compute_routing` |

第 8 行在 MRv2、DP1、TP1、无 EP 下增加原生 `--prefill-context-parallel-size 2 --no-enable-prefix-caching`。仅单请求预填有真实填充行时生效。汇聚后复制索引与缓冲，初始化所选填充行并验证恢复结果。第 19 行沿用 `lm_head.accumulation_precision` 命令，默认读词表，门控变体改为核对逆序 BF16 的选择器实参、专家派发与合并。分数变化不保证最终专家集合不同。

## 双引擎专家并行

原生单 API 或多 API 均从实测并行组选择跨引擎控制。启动核对路由、容量和投影读者。持久操作由各秩记录本地摘要，停注同步清理各引擎缓存。

## DeepSeek V4.1

完整清单保留 40 层几何和 18 个角色。索引投影与联合缓存分别绑定，各自核对生产者和读者。MRv1 的 `sampling.exponential_noise` 从实际采样器识别。以启动发现、全员权限和能力结果为准，不能据静态导出推断某层一定可写。

实验中用 `bindings.joint.project` 从完整清单选取原层 0、2、20、21，重映射压缩比、KV 与索引来源层和候选层。该派生清单限定 `reduced_validation`、`--load-format dummy`、仅语言模型，夹具在实验编排中按原始字节核验。服务发现只记录元数据差异。视觉角色在这个实例上不适用。严禁把其结果外推到完整权重。
