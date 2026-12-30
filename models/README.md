# 精准注入的原生服务配置

W16 接受完整的 10 项、12 项历史投影引用或同包的 13 项引用，混合清单被拒绝。升级时建议按同包文件重新计算摘要。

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
  "model_sha256": "7cdef4ddb94d6d8f18fce837d075253e939b68a74a56a49eed42d86544b67b58",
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

Qwen4 的第 2、21 行绑定清单中首个受审 W8 投影。按物理分配独立预算，尺度同时核验 BF16 及其 FP32 副本。在线恢复要求所有成员原址字节一致、挂钩归零并完成缓存清理。超预算时默认拒绝，确需终止式测试时手动为启用命令添加 `--allow-restart`。出现 `RESTART_REQUIRED` 后不恢复流量，须单独重启并核实新实例。没有推理请求会触发自动重启。

A3 融合投影不得假定存在独立的索引尺度。缺少可验证的专家返回映射或未暴露中间量的完全融合路径会报告局部缺口。第 26、28 行保留代理语义。模型发现、静态命令导出和单引擎实测均不能替代四成员验收。

## Muse 1.5 Dense

| 52 层清单 | 文件 SHA256 | 静态候选 | 投影 |
|---|---|---:|---|
| [W8A8](muse15_w8a8.model.json) | `7bc99000e741ddfb99c440c8775931caadb4c425743b70c836975739ef23d5ac` | 37 | 13 个投影操作 |
| [BF16](muse15_bf16.model.json) | `185c3b528ec2bad5995183ae62c1199275b559b30922c458a17c1efa6a7833d5` | 28 | 3 个浮点投影操作 |

将配置的 `model` 与 `model_sha256` 换成同一行的值，按导出结果逐项授权。BF16 启动去掉 `--quantization ascend`。清单是外置输入，`profile` 只作标签。52 层有 260 个物理模块，416 个逻辑投影。词表单独绑定。四层合成夹具需另写清单，调整层数、分层数组和投影层号，并重新绑定派生清单摘要。

`full_attention` 对应全局 NoPE，只有 39 个滑窗层绑定 RoPE。32 个 Q 头和 2 个 KV 头在 TP4 下每秩为 8Q、1KV，按有序 TP 组内的序号 0/1、2/3 各复制一个 KV 头。Dense 不申请 EP 组。空角色和不适用的操作不导出。第 14、40、41 行使用 `standard_paged_kv`，在单请求、单有效解码词元下核实写后槽位和真实读者，当步原址逐字节还原。第 40 行需同一页有可区分的连续历史槽。第 28 行 `standard_attention_denominator` 按可见因果键重算，滑窗含至多 2048 个历史词元和当前词元，全局层读全部前缀。只替换门控前的私有输出，核对乘法结果与输出投影首读。无偏置 Linear 只支持第 20 图像支路和第 32 行。

W8A8 第 2 行按 `projection.weight_target` 选择一个物理模块，默认第 0 层 QKV。第 21 行申请所选清单全部尺度的总预算，任一秩超限都会拒绝默认在线方案。四层 TP2 的在线结果不外推到完整 52 层。第 39 行只在 BF16 绑定末层 `self_attn.o_proj`。第 23 行查看本地投影、汇聚和软截断三段计数，最终值应为 +20。所有启用都需真实运行时发现和本次服务的许可。

## Qwen4 的两个可选分支

默认 TP2 清单保留 41 个操作。以下是分别从原清单派生的独立配置。每次替换对应 `layer_roles.roles` 子项和 `readers` 值，重新计算清单摘要并授权所选操作。

| 场景 | 角色及完整替换值 | 同步修改的读者 |
|---|---|---|
| #8 仅导出 `pcp.restore_padding` | `residual_destination` → `{"scope":"runner","path":"pcp_manager","adapters":["pcp_restore"],"reader":"pcp.restore_hidden_states"}` | `read_attention_residual` → `pcp.restore_hidden_states` |
| #19 选择门控归约 | `head_reduction` → `{"scope":"decoder","family":"decoder","path":"mlp","adapters":["router_reduction"],"reader":"router._compute_routing"}` | `gather_vocab_shards` → `router._compute_routing` |

第 8 行在 MRv2、DP1、TP1、无 EP 下增加原生 `--prefill-context-parallel-size 2 --no-enable-prefix-caching`。仅单请求预填有真实填充行时生效。汇聚后复制索引与缓冲，初始化所选填充行并验证恢复结果。第 19 行沿用 `lm_head.accumulation_precision` 命令，默认读词表，门控变体改为核对逆序 BF16 的选择器实参、专家派发与合并。分数变化不保证最终专家集合不同。

## 双引擎专家并行

Qwen4 单 API 的 DP2×TP1、EP2 服务从实测并行组选择跨引擎控制。当前按 8 个序列、异步调度、启用前缀缓存和内部均衡核验。启动时按组核对路由、容量和投影读者。启用前须有本轮全员授权，停止后同步清理两个引擎的缓存。全层 W4 专家代码按每秩物理占用预估下限，超预算拒绝在线改写。单独传入 `--allow-restart` 也不能解锁未经审核的写入路径。

## DeepSeek V4.1

完整清单保留 40 层几何和 18 个角色。索引投影与联合缓存分别绑定，各自核对生产者和读者。MRv1 的 `sampling.exponential_noise` 从实际采样器识别。以启动发现、全员权限和能力结果为准，不能据静态导出推断某层一定可写。

实验中用 `bindings.joint.project` 从完整清单选取原层 0、2、20、21，重映射压缩比、KV 与索引来源层和候选层。该派生清单限定 `reduced_validation`、`--load-format dummy`、仅语言模型，夹具在实验编排中按原始字节核验。服务发现只记录元数据差异。视觉角色在这个实例上不适用。严禁把其结果外推到完整权重。
