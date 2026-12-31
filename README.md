# DemonCATPFI

DemonCATPFI 在 vLLM-Ascend 的隔离推理实例上复现输出异常，或验证某个计算环节出错后，下一算子实际读到了什么。两条路径共用一个 Python wheel 和一个 Worker 扩展。服务空闲时不挂故障钩子。

[部署手册](MANUAL.md) · [开发者指南](docs/DEVELOPER_GUIDE.md) · [架构与 41 条机理](docs/ARCHITECTURE_AND_41_MECHANISMS.md) · [宿主 CFE](docs/TOOLREPOSITORY_INTEGRATION.md) · [Ascend950](docs/A5_ADAPTATION.md)

> **W19　35 条推理算子行在线覆盖**　[下载 dev3102](https://github.com/spike677/vllm_ascend_op_fi/tree/codex/yellow-unified-dev3102/release/unified-dev3102) · [现场复验](MANUAL.md#w19) · [41 行母表和保真度](docs/PRECISION_41_TAXONOMY.md)。普通清单并集覆盖 34 个主行、44 个精准操作。PCP2 另加第 8 行，合计 35/35 行、45 个精准操作。第 24 行按实例择一，宿主静态表同时保留两个采样名。46 个精准短名与 8 个通用短名合计 54 个别名、162 个动作。

> **版本沿革**　86/87 的 A2/A3 联调基准为 W10 `0.5.0.dev2026122903`。W11 `0.5.0.dev2026122904` 增加 A5 算子适配，物理 Ascend950 执行次数为 0。只在授权的隔离环境使用合成流量。

W19 将视觉入口统一到 `image_patches`。`vision.operand_quant` 分别量化输入、权重和可选偏置，`vision.input_quant` 只改变输入。普通 Linear 与卷积都在原模块内调用真实 Functional，保留模块外部的原始输入。参见 [视觉验收](MANUAL.md#w19)。

W18 修正了非融合 MoE 返回槽的置换方向。分页切分按全局层独立记录，推荐在 Muse TP4 上用至少 4608 token 做长对照。Q4 和 V4.1 的量化通信沿用 Muse 的 A5 发送路径。实卡与镜像模拟分别列证。

## 下载与查阅

[W19 交付目录](https://github.com/spike677/vllm_ascend_op_fi/tree/codex/yellow-unified-dev3102/release/unified-dev3102) · [版本与摘要](MANUAL.md#versions)

[宿主配置](cfe/cfe.cnf)和 [54 项别名表](cfe/pfi_aliases.json)均由已安装的 wheel 导出。W19 保持所有 CLI 名及别名兼容。五份标准清单按运行中的 PCP 拓扑选择第 8 行。请按交付包核对配置、别名和清单摘要。

下列 12 月演示材料按生成时版本归档。当前行号、原名与操作映射以 [8 月母表](docs/PRECISION_41_TAXONOMY.md) 和同包别名表为准。

- [演示文稿（深色）](docs/deliverables/DemonCAT_跨模型故障注入方案_v5.1_终版全解与A5版.pptx) · [演示文稿（浅色）](docs/deliverables/DemonCAT_跨模型故障注入方案_v5.1_终版全解与A5版_浅色版.pptx) · [逐页讲解](docs/deliverables/DemonCAT_逐页讲解_v5.1.md)
- [开发者手册](docs/deliverables/DemonCAT_开发者上手与源码走读及多注入点手册_v1.1_20261229.docx) · [双线架构与机理手册](docs/deliverables/DemonCAT_双线架构与41条机理逐条说明_v3.1_20261229.docx) · [黄区操作手册](docs/deliverables/DemonCAT_黄区技术说明与操作手册_v3.1_双线统一版_20261229.docx)
- 历史交付附件保留当时编号，现行行号见 [8 月母表](docs/PRECISION_41_TAXONOMY.md)。[故障实现与注入点总表](docs/deliverables/故障实现与注入点总表.csv) · [宿主 44 项与 A5 模拟速查](docs/deliverables/宿主44项与A5模拟速查.csv)

## 两条路径怎样共用一个入口

```mermaid
flowchart TD
    Host["宿主 ELF / 54 个 pfi_* 段"] --> Proxy["precision_fi 转发入口"]
    Proxy --> CLI["容器内 dcatpfi-registry"]
    User["容器内 dcat"] --> Route{"实例类型"}
    CLI --> Route
    Route -->|场景 1| Local["0600 Unix Socket / 全组控制"]
    Route -->|场景 3| Loop["回环 HTTP / collective_rpc"]
    Local --> Lock["DemonCATWorkerExtension / 互斥控制"]
    Loop --> Lock
    Lock -->|两种场景| E["Effects / 采样边界 / 8 项"]
    Lock -->|仅场景 1| P["Precision / 18 个 Role / 45 个主操作"]
    E --> R["停止、卸钩、核对全员回执"]
    P --> S["写者和首读、还原与缓存清理"]
    S --> R
```

**通用现象**适合检查告警、监控和业务降级。7 种有限现象修改采样分布，另有可在停注后切换的 NaN 诊断。**精准机理**适合检查误差传播。8 月 41 行中，35 条进程内推理算子行有在线变体。另 6 行属于部署配置或独立工具范围。

## 快速上手

准备匹配版本的解压包，先按[安装说明](MANUAL.md#install)比对外部 ZIP 摘要。在已有 vLLM 与 vLLM Ascend 的容器中使用 Bash。下列命令以 W19 和量化 Qwen4 TP2 为例。

```bash
umask 077
sha256sum -c SHA256SUMS || exit 1
python -I -B reconcile.py || exit 1
python -m pip install --no-index --no-deps ./demoncatpfi-0.5.0.dev2026123102-py3-none-any.whl
export MODEL_DIR=/models/Qwen4-35B-A3B
export EXT=demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension
```

### 场景 1　验证内部机理并按需切换通用现象

在同一终端先按[最小授权示例](MANUAL.md#precision)准备私有 HOME、外置 `q4.model.json`、清单 SHA256 和 `permit`。API 数可取默认值或指定框架支持的正整数，PP=1，关闭图、投机和共享外部 KV。业务监听与控制面分离，不需要开发模式。

```bash
# 场景 1 允许保留 VLLM_SERVER_DEV_MODE
vllm serve "$MODEL_DIR" --served-model-name native --host 127.0.0.1 \
  --port 19869 --tensor-parallel-size 2 --api-server-count 1 \
  --enforce-eager --dtype bfloat16 --quantization ascend --reasoning-parser qwen4 \
  --worker-extension-cls "$EXT" --middleware dcatpfi_tools.service_dedicated.Middleware
```

另开同 UID、相同 HOME 和配置的容器终端，用 `dcat list`、`dcat list --effects` 核对目标。每次先采基线，再按[操作示例](MANUAL.md#cycle)启用、发请求、查询、清理、复发。核齐全组停注后才可切换线路。

### 场景 3　保留原生推理配置

在独立环境重新设置上面的 MODEL_DIR 与 EXT。按[轻量实例](MANUAL.md#effects)创建仅含通用配置的新 HOME，配置目标为 `acceptance` 和端口 19869。下例不加载 Middleware 和精准清单。

```bash
export VLLM_SERVER_DEV_MODE=1
vllm serve "$MODEL_DIR" --served-model-name acceptance --host 127.0.0.1 \
  --port 19869 --tensor-parallel-size 2 --api-server-count 1 \
  --dtype bfloat16 --quantization ascend --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --worker-extension-cls "$EXT"
```

仅经回环 HTTP 控制。遇到 `first_group_only` 保留 RC=3，先完成本代停注，收齐各秩日志再按[回执步骤](MANUAL.md#receipts)解锁。不要用单组成功替代全员确认。

## 运行范围

| 模型与布局 | 有哪些证据 | 哪些仍须核实 |
| --- | --- | --- |
| [Qwen4 BF16](models/q4_bf16.model.json) | 31 个常规候选，排除 10 个整数操作和 2 个标准 FIA 操作。#8 由实测 PCP 拓扑激活 | 86 全尺寸 DP2×TP2/EP4 复验 |
| [Qwen4 W4A8](models/q4.model.json) | 124 真权重。W10 单 API、DP2×TP1/EP2 两代跨线，六次动作均返回 0 | 86 的 DP2×TP2/EP4 精准全量、真实 ELF 转发 |
| [Muse 1.5 W8A8](models/muse15_w8a8.model.json) | W6 四层 29/36 个适用操作通过。动态量化投影按生产者和首读配对 | 52 层权重的原生重载与本秩布局 |
| [Muse 1.5 BF16](models/muse15_bf16.model.json) | W6 四层 21/36。87 完整 52 层 TP4 首轮 17/21，分页另有双卡复制对复验 | 87 双对复制头与修复后的全量结果 |
| [DeepSeek V4.1](models/v41.model.json) | W9 四层，0.32 MRv1 与 0.35 MRv2，W4A8 专家和 W8A8 索引。MRv2 TP2、双 DP 分别完成 31、29 个适用项 | 87 的 1214-w4a8 全权重 DP2×TP4/EP8 与 Engram 精准实测 |
| 无偏置 LlamaForCausalLM | 标准四层 BF16 19 项、W8A8 27 项，双入口共 92 代，仅新增外置清单 | 检查偏置读者和共享词表回执 |
| Ascend950 / A5 | W11 三套 ARM64 镜像模拟 288 周期。另有 124 A2 三窗 14 代 | 物理 A5、真实通信、流同步及性能均待签认 |

通用现象不依赖特定模型层名，仍需可识别的采样边界。支持受审图模式和 MRv2 线性 MTP、DFlash、DSpark。投机 `effect.nan` 默认只读预检，服务端可显式设置 `allow_speculative_nan`。非线性草稿树和 Watermark 并用须另核读边。显式正文范围需要可判定的协议。

精准机理按实际并行组及头、投影、专家分区接入合法的 DP ≥ 1 × TP ≥ 1 × PCP ≥ 1 和可选 EP。单实例串行互斥。当前登记的边来自四类骨架和 q4、0.32、0.35 栈。共享词表记录实际同存储引用。投影支持偏置及非对称偏移。普通 GQA 加 MoE、非 DSA 的 V3/R1、ALiBi、sinks、注意力 softcap、GELU、GeGLU、LayerNorm 都需要针对受影响的读者补适配或独立证明。见[能力边界](docs/ARCHITECTURE_AND_41_MECHANISMS.md#limits)。

## CLI 与宿主短名

| 意图 | 容器 dcat | 容器 dcatpfi-registry | 宿主段动作 |
| --- | --- | --- | --- |
| 启用 | `inject` | `enable` | `+` |
| 查询 | `query` | `status` | `?` |
| 停注 | `clean` | `disable` | `-` |

宿主 ELF 使用纯下划线短名段。容器两入口另接受点号名和历史编码名。例为 `pfi_quant_saturation` 对应 `quant.saturation`，`pfi_effect_repeat` 对应 `effect.repeat`。查看[全部 52 个段与 162 条动作](docs/TOOLREPOSITORY_INTEGRATION.md#aliases)。正式操作须以实际发现和授权为准。

```bash
dcat list --effects
dcatpfi-registry show pfi_effect_repeat
# 到包外的空目录执行，new-cfe 必须尚不存在
dcatpfi-registry export-cfe --format sibling --output ./new-cfe
```

<details>
<summary>查看 54 条短名与容器规范名</summary>

| 宿主段名 | 容器规范名 | Role / 类型 |
| --- | --- | --- |
| `pfi_effect_repeat` | `effect.repeat` | finite |
| `pfi_effect_garbled` | `effect.garbled` | finite |
| `pfi_effect_rare_char` | `effect.rare_char` | finite |
| `pfi_effect_output_degrade` | `effect.output_degrade` | finite |
| `pfi_effect_script_mix` | `effect.script_mix` | finite |
| `pfi_effect_script_hangul` | `effect.script_mix.hangul` | finite |
| `pfi_effect_script_cyrillic` | `effect.script_mix.cyrillic` | finite |
| `pfi_effect_nan` | `effect.nan` | diagnostic |
| `pfi_activation_swigl_614edeaf` | `activation.swiglu_precision` | shared_gate |
| `pfi_attn_alias_write_loss` | `attention.alias_write_loss` | alias |
| `pfi_attn_denom_proxy` | `attention.denominator_proxy` | attention_key_mass |
| `pfi_attention_destin_fdc252f5` | `attention.destination_misdirect` | residual_destination |
| `pfi_comm_allreduce_q_fbda6ca2` | `comm.allreduce_quant.entry` | tp_local_quant_sum |
| `pfi_kv_key_quant_int4_8e7b7d` | `kv.key_quant.int4.token_post` | main_cache |
| `pfi_kv_misdirect_in_block` | `kv.misdirect.in_block` | main_cache |
| `pfi_kv_tail_corrupt` | `kv.tail_corruption` | main_cache |
| `pfi_lm_head_accumula_be1655f3` | `lm_head.accumulation_precision` | head_reduction |
| `pfi_lm_head_vocabula_b585f578` | `lm_head.vocabulary_collapse` | vocabulary |
| `pfi_matmul_accumulation_range` | `matmul.accumulation_range` | matmul_inputs |
| `pfi_mlp_contribution_loss` | `mlp.contribution_loss` | mlp_output |
| `pfi_moe_expert_overflow` | `moe.expert_overflow` | expert_capacity |
| `pfi_moe_router_round` | `moe.router_round` | expert_routing |
| `pfi_norm_output_gain` | `norm.output_gain` | norm |
| `pfi_norm_split_reduce` | `norm.split_reduce` | norm |
| `pfi_norm_variance_over` | `norm.variance_over` | norm |
| `pfi_norm_variance_under` | `norm.variance_under` | norm |
| `pfi_pcp_restore_padding` | `pcp.restore_padding` | residual_destination |
| `pfi_proj_in_buffer_swap` | `projection.input_buffer_swap` | projection |
| `pfi_proj_in_fp16_cast` | `projection.input_fp16_cast` | projection |
| `pfi_projection_nonfinite` | `projection.nonfinite` | projection_output |
| `pfi_quant_activation_requant` | `quant.activation_requant` | projection |
| `pfi_quant_batch_scal_8de01d8b` | `quant.batch_scale_crowding` | projection |
| `pfi_rope_offset_wraparound` | `rope.offset_wraparound` | rotary |
| `pfi_proj_fp16_overflow` | `projection.fp16_overflow` | projection_output |
| `pfi_attn_blocksize_tiling` | `attention.paged_blocksize_tiling` | attention_key_mass |
| `pfi_matmul_fused_cast` | `matmul.fused_cast_boundary` | projection |
| `pfi_attn_query_shape_tiling` | `attention.query_shape_tiling` | attention_key_mass |
| `pfi_quant_early_dequant` | `quant.early_dequant` | projection |
| `pfi_quant_previous_t_61a16aae` | `quant.previous_token_scale` | projection |
| `pfi_quant_rounding_bias` | `quant.rounding_bias` | projection |
| `pfi_quant_saturation` | `quant.saturation` | projection |
| `pfi_quant_scale_overestimate` | `quant.scale_overestimate` | projection |
| `pfi_quant_scale_tran_3e4f6207` | `quant.scale_transfer_corruption` | projection |
| `pfi_rope_position_clip` | `rope.position_clip` | rotary |
| `pfi_rope_position_row_swap` | `rope.position_row_swap` | rotary |
| `pfi_sampling_exp_noise` | `sampling.exponential_noise` | sampler |
| `pfi_sampling_repeat_counter` | `sampling.repeat_counter` | sampler |
| `pfi_vision_compute_precision` | `vision.compute_precision` | image_patches |
| `pfi_vision_image_previous` | `vision.image_previous` | image_patches |
| `pfi_vision_input_quant` | `vision.input_quant` | image_patches |
| `pfi_vision_operand_quant` | `vision.operand_quant` | image_patches |
| `pfi_vision_spatial_padding` | `vision.spatial_padding` | image_patches |
| `pfi_weight_rq_bias` | `weight.requant_bias` | projection |
| `pfi_weight_scale_corruption` | `weight.scale_corruption` | projection |

</details>

## 从源码开始

读[命令入口](dcatpfi_tools/service_entry.py)与[统一扩展](src/demoncat/runtime/vllm_ascend/worker_extension/__init__.py)，再按目标跟到 [RuntimeBridge](dcatpfi_tools/effects/runtime.py) 或 [Role 目录](fault_injection/b3/service_catalogue.py)。新增模型先用[清单工具](tools/model_manifest/)做静态核对。新增算子从[语义校验](fault_injection/b3/bindings/interfaces.py)和[分支注册](fault_injection/b3/bindings/registry.py)开始。
