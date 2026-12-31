# ToolRepository 宿主部署与操作对照

## ToolRepository 的同级目录部署

产品 0.5.0.dev2026123105 的宿主入口是 DemonCAT ELF。在 dcat/ 目录运行，按 pfi_* 短名选段。容器里的 dcat 和 dcatpfi-registry 由同一个 wheel 提供。

```text
material/cfe/common/aarch64/
  dcat/
    dcat
    cfe.cnf
  precision_fi/
    dcatpfi-registry
    pfi_aliases.json
```

宿主转发程序由部署方维护，固定指向指定服务容器。将核验过的 PFI 段并入宿主配置，保留其他业务段，确保每个 PFI 段仅出现一次。将同版别名表放在转发入口旁。

### 验证静态文件与运行时导出

```bash
OUT=$(mktemp -d) || exit 1
dcatpfi-registry export-cfe --format sibling --output "$OUT/new-cfe"
cmp "$PKG/cfe/cfe.cnf" "$OUT/new-cfe/cfe.cnf" || exit 1
cmp "$PKG/cfe/pfi_aliases.json" "$OUT/new-cfe/pfi_aliases.json" || exit 1
# 另在已连接场景 1 实例的环境核对实际精准目录
dcatpfi-registry export-cfe --paired-field --output "$OUT/commands"
```

PKG 是已验证的产品解压目录绝对路径。静态 sibling 输出两条线的 54 段。--paired-field 按当前实例生成精准目录，第 24 行选择实际采样器。

> 宿主段名匹配 pfi_[a-z0-9_]{1,25}，全长最多 29 字符。按别名表逐字使用，保留摘要后缀。

### 宿主如何区分命令、适用性和授权

静态宿主段描述命令语法。场景 1 的 `permit` 可列出单项、子集或全部 46 个精准规范名，允许同时列出两个采样器。宿主应透传规范名、退出码与完整的 `JSON_FILE=` 行。不要把 `pfi_*` 短名、兼容别名或 8 个 `effect.*` 名称写进精准授权列表。

| 现场操作 | 应核对的回执 |
| --- | --- |
| 查询清单中缺少的角色或当前拓扑不适用的正式项 | `show` 返回 `supported=false` 和 `reason`，例如 `PCP_NOT_ENABLED`。 |
| 对该项执行 `inject / enable` | `RC=4`，`SERVICE_ITEM_INAPPLICABLE`。查看 `reason`，核对清单与并行配置。 |
| 显式指定与实例不符的采样器 | `RC=4`，`SERVICE_SAMPLER_MISMATCH`。`applicable_command` 给出当前采样命令，仍需核对授权。 |
| 对未激活且名称不匹配的普通项执行 `query / status` 或 `clean / disable` | `RC=4`，`B3_NAMED_ACTIVE_RECIPE_MISMATCH`。保留当前活动项与代号。 |

以上拒绝均带 `state_unchanged=true`。未知拼写返回 `RC=4` 和 `B3_UNKNOWN_PUBLIC_NAME`。在终端交互时回执路径显示为“详情”，由脚本捕获标准输出时显示为 `JSON_FILE=`。

### 控制通道失败时如何处理

传输错误的回执含 `control_transport_error=true`。在 `JSON_FILE` 中先看传输阶段，再决定能否重试。

| 实际请求阶段 | 回执 | 现场操作 |
|---|---|---|
| `list`、`show`、`query / status` 读取失败，包括命名停注的状态预查 | `RC=4`，`state_unchanged=true` | 核对原服务的用户、HOME、配置路径及套接字。静态校验旧命令时，`SERVICE_LOCAL_SOCKET_REQUIRED` 表示缺少服务地址。 |
| `inject / enable` 或 `clean / disable` 在 `sendall` 完成前失败 | `RC=4`，`state_unchanged=true` | 检查私有目录权限、套接字属主、请求长度及连接。修正后再执行。 |
| 变更请求已发送，回包截断、格式无效或连接中断 | `RC=5`，`status_unknown=true` | 保留回执，先运行 `dcatpfi-registry status` 核对同一启动代、目标和活动状态，再决定后续操作。不要盲目重复变更。 |

`state_unchanged=true` 只说明本次请求未改变状态。若服务明确返回 `RESTART_REQUIRED`，按权重恢复流程保持隔离并重启实例。

## 宿主动作如何进入服务容器

以下是可直接从 cfe.cnf 对照的一个段。相对路径以宿主 dcat/ 为工作目录。

```ini
[pfi_norm_output_gain]
mechanism = norm.output_gain
+ = ../precision_fi/dcatpfi-registry enable norm.output_gain
? = ../precision_fi/dcatpfi-registry status norm.output_gain
- = ../precision_fi/dcatpfi-registry disable norm.output_gain
```

### 转发程序的调用约定

只接受两个位置参数。verb 必须为 enable、status、disable 三者之一。第二个参数与 pfi_aliases.json 中的 canonical 或 alias 精确匹配，转为规范名。容器标识来自受控配置。

```bash
docker exec -i "$container_id" dcatpfi-registry "$verb" "$mechanism"
```

示例要求容器默认环境与服务的 UID、HOME 和 DCAT_CONFIG 相符。透传 stdout、stderr 和退出码。JSON_FILE 指向容器内记录，按现场归档要求留存。禁止拼接 shell 命令、模糊匹配实例或吞掉非零退出码。

### 宿主验收

在同一实例确认精准许可包含 norm.output_gain。分别给归一化与 effect.repeat 执行 +、业务请求、?、- 和停止查询。前一项完全清理后再开始下一项。核对基线、活动、恢复与容器命令的返回值。

> 黄区 87 打包态实机签认通过。54 段、162 条动作及 export-cfe 对账一致，归一化命中 1,664 次，复读生效并在 clean 后恢复。冒烟命令均为 RC=0。

## 宿主动作与 CLI 兼容输入

| 计量对象 | 数量 | 怎样使用 |
| --- | --- | --- |
| 标准机理 | 41 行 | 在线推理覆盖 35/35 行。第 1、4、5、25、29、36 行由独立任务验证。 |
| 精准操作 | 45 个 | 同一机理可有多个实现。按模型的实际子层和首读者选择。 |
| 精准宿主段 | 46 个 | 第 24 行在静态表保留两种采样算法的名称。每个实例择一。 |
| 通用现象 | 8 个 | 7 项有限操作与 1 项 NaN 诊断，共享采样边界。 |
| 宿主命令 | 54 段 | 每段有启用、查询和停注动作，共 162 条。7 个兼容输入只在 CLI 解析。 |

### 宿主别名与容器命令如何解析

cfe.cnf 的每段使用一个精确的 pfi_* 名称，动作参数使用规范名。dcatpfi-registry 可直接解析下列兼容输入，服务许可、RPC 与回执仍使用规范名。

| 可接受的 CLI 输入 | 规范操作 |
| --- | --- |
| pfi_op_input_precision | vision.operand_quant |
| pfi_act_fake_requant | quant.activation_requant |
| pfi_act_faulty_requant | quant.activation_requant |
| pfi_w_faulty_requant | weight.requant_bias |
| pfi_kv_rope_quant_loss | kv.key_quant.int4.token_post |
| pfi_kv_update_misdirect | kv.misdirect.in_block |
| pfi_op_exponential | sampling.exponential_noise |

> 第 24 行只有一个运行槽位。静态导出给出两种名称，按实例导出根据当前采样器择一。兼容输入不单独建段。

## 宿主命令表　1 至 18

按静态配置顺序列出。操作列为发往容器的精确参数，段名中的摘要后缀必须完整保留。

| 归属 | 宿主段名 | 规范操作 |
| --- | --- | --- |
| 通用 | pfi_effect_repeat | effect.repeat |
| 通用 | pfi_effect_garbled | effect.garbled |
| 通用 | pfi_effect_rare_char | effect.rare_char |
| 通用 | pfi_effect_output_degrade | effect.output_degrade |
| 通用 | pfi_effect_script_mix | effect.script_mix |
| 通用 | pfi_effect_script_hangul | effect.script_mix.hangul |
| 通用 | pfi_effect_script_cyrillic | effect.script_mix.cyrillic |
| 通用 | pfi_effect_nan | effect.nan |
| 3 | pfi_activation_swigl_614edeaf | activation.swiglu_precision |
| 27 | pfi_attn_alias_write_loss | attention.alias_write_loss |
| 28 | pfi_attn_denom_proxy | attention.denominator_proxy |
| 26 | pfi_attention_destin_fdc252f5 | attention.destination_misdirect |
| 33 | pfi_attn_blocksize_tiling | attention.paged_blocksize_tiling |
| 35 | pfi_attn_query_shape_tiling | attention.query_shape_tiling |
| 38 | pfi_comm_allreduce_q_fbda6ca2 | comm.allreduce_quant.entry |
| 14 | pfi_kv_key_quant_int4_8e7b7d | kv.key_quant.int4.token_post |
| 40 | pfi_kv_misdirect_in_block | kv.misdirect.in_block |
| 41 | pfi_kv_tail_corrupt | kv.tail_corruption |

每段的 +、?、- 分别调用 enable、status、disable。三条动作的完整参数见《宿主54项与A5模拟速查.csv》。

## 宿主命令表　19 至 36

按静态配置顺序列出。操作列为发往容器的精确参数，段名中的摘要后缀必须完整保留。

| 归属 | 宿主段名 | 规范操作 |
| --- | --- | --- |
| 19 | pfi_lm_head_accumula_be1655f3 | lm_head.accumulation_precision |
| 12 | pfi_lm_head_vocabula_b585f578 | lm_head.vocabulary_collapse |
| 39 | pfi_matmul_accumulation_range | matmul.accumulation_range |
| 34 | pfi_matmul_fused_cast | matmul.fused_cast_boundary |
| 7 | pfi_mlp_contribution_loss | mlp.contribution_loss |
| 7 | pfi_moe_expert_overflow | moe.expert_overflow |
| 13 | pfi_moe_router_round | moe.router_round |
| 18 | pfi_norm_output_gain | norm.output_gain |
| 18 | pfi_norm_split_reduce | norm.split_reduce |
| 30 | pfi_norm_variance_over | norm.variance_over |
| 30 | pfi_norm_variance_under | norm.variance_under |
| 8 | pfi_pcp_restore_padding | pcp.restore_padding |
| 23 | pfi_proj_fp16_overflow | projection.fp16_overflow |
| 20 | pfi_proj_in_buffer_swap | projection.input_buffer_swap |
| 20 | pfi_proj_in_fp16_cast | projection.input_fp16_cast |
| 23 | pfi_projection_nonfinite | projection.nonfinite |
| 11 | pfi_quant_activation_requant | quant.activation_requant |
| 15 | pfi_quant_batch_scal_8de01d8b | quant.batch_scale_crowding |

每段的 +、?、- 分别调用 enable、status、disable。三条动作的完整参数见《宿主54项与A5模拟速查.csv》。

## 宿主命令表　37 至 54

按静态配置顺序列出。操作列为发往容器的精确参数，段名中的摘要后缀必须完整保留。

| 归属 | 宿主段名 | 规范操作 |
| --- | --- | --- |
| 31 | pfi_quant_early_dequant | quant.early_dequant |
| 31 | pfi_quant_previous_t_61a16aae | quant.previous_token_scale |
| 37 | pfi_quant_rounding_bias | quant.rounding_bias |
| 9 | pfi_quant_saturation | quant.saturation |
| 10 | pfi_quant_scale_overestimate | quant.scale_overestimate |
| 31 | pfi_quant_scale_tran_3e4f6207 | quant.scale_transfer_corruption |
| 22 | pfi_rope_offset_wraparound | rope.offset_wraparound |
| 6 | pfi_rope_position_clip | rope.position_clip |
| 22 | pfi_rope_position_row_swap | rope.position_row_swap |
| 24 | pfi_sampling_exp_noise | sampling.exponential_noise |
| 24 | pfi_sampling_repeat_counter | sampling.repeat_counter |
| 16 | pfi_vision_compute_precision | vision.compute_precision |
| 20 | pfi_vision_image_previous | vision.image_previous |
| 32 | pfi_vision_input_quant | vision.input_quant |
| 20 | pfi_vision_operand_quant | vision.operand_quant |
| 17 | pfi_vision_spatial_padding | vision.spatial_padding |
| 2 | pfi_weight_rq_bias | weight.requant_bias |
| 21 | pfi_weight_scale_corruption | weight.scale_corruption |

每段的 +、?、- 分别调用 enable、status、disable。三条动作的完整参数见《宿主54项与A5模拟速查.csv》。
