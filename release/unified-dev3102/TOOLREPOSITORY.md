# ToolRepository.git 宿主接入

> 同名开发版本也要核对安装实现摘要。当前 main 的 [cfe.cnf](cfe/cfe.cnf) 保留 W18 的全部 52 个宿主段，扩展到 54 个，[映射 JSON](cfe/pfi_aliases.json) 由清理后的源码构建导出。部署冻结包时请始终取自该包的 `cfe/`，不要混用不同构建的 JSON。下文的开发提交号仅用于追溯各冻结包。

[首页](unpacked/README.md) · [部署](unpacked/MANUAL.md) · [A5](unpacked/A5.md)

## W19 对接与复测

静态 `pfi_sampling_exp_noise` 解析为 `sampling.exponential_noise`，与 `pfi_sampling_repeat_counter` 共用第 24 行。`dcatpfi-registry export-cfe --paired-field` 按该实例真实采样器仅选一个。`pfi_vision_operand_quant` 对应 `vision.operand_quant`，默认 4 位，需真实图像触发。

下表仅供旧脚本直接调用 `dcatpfi-registry`。兼容映射发生在 CLI 选择器，不增加 CFE 段，也不改写 RPC 或许可。

| 旧参数 | 标准名 |
| --- | --- |
| `pfi_op_input_precision` | `vision.operand_quant` |
| `pfi_act_fake_requant`、`pfi_act_faulty_requant` | `quant.activation_requant` |
| `pfi_w_faulty_requant` | `weight.requant_bias` |
| `pfi_kv_rope_quant_loss` | `kv.key_quant.int4.token_post` |
| `pfi_kv_update_misdirect` | `kv.misdirect.in_block` |
| `pfi_op_exponential` | `sampling.exponential_noise` |


复验第 7 行时，按分支核对实际加权读者和非自逆置换样本。复验第 33 行时，Muse TP4 请准备至少 4608 token 的长请求并保留逐层详情。第 38 行区分普通求和与 A5 首次量化发送。

W19 保留原 52 个短名，新增两个短名，每个短名均支持启用、查询和停注，共 162 条入口。精准项按 `rows[0]`、`title` 和 `fidelity` 核对 8 月母表。批内共享归 #15，视图别名归 #27。按随包导出的 canonical 传参。

使用 `0.5.0.dev2026123102` 同包的 `cfe/cfe.cnf` 与 `cfe/pfi_aliases.json`。宿主使用 54 个 `pfi_*` 段、162 条动作及兄弟目录 `../precision_fi/dcatpfi-registry`。升级时保持实例停注，先替换控制端与服务端，再按新清单原始字节重算 `model_sha256`。历史 W10 与 W11 回执单独归档。

场景 1 支持原生多 API。可省略 `--api-server-count` 采用框架默认值，或指定 `--api-server-count N`（N 为框架支持的正整数）。在单机内部负载均衡的 DP2 部署中，默认启动两个 API 进程。只有 API 0 创建本次启动目录、签发许可并监听权限为 0600 的 `control.sock`。所有 API 均绑定本轮启动目录。启动初期允许等待 API 0 发布归属文件。绑定后若发现隔离标记、归属文件丢失或换代，所有前端立即拒绝后续 HTTP 请求，包括健康检查，返回 503。不得靠删除标记或重建同名文件放行。宿主只调用一次控制命令，不按 API 或 DP 复制调用。

精准操作切换期间由所有 EngineCore 暂停并排空，验证所有 Worker 和缓存后恢复调度。HTTP 请求不取文件锁。原生排空按需等待，默认上限 90 秒，空闲时立即继续。在途生成和排空超时分别留证。若控制端返回 `RC=4 / SERVICE_TRAFFIC_BUSY / state_unchanged=true`，保留当前操作和凭据，等在途请求结束后重试同一命令。若为 `RESTART_REQUIRED`，停止流量并重建隔离实例。

持久操作获本轮许可后按 64 KiB 分块原址写入，`snapshot_bytes=0`。停注在当前 vLLM 配置中调用 `reload_weights()`，按本秩流式 SHA256 核对原始字段及派生副本。全部恢复后重新开流。原生重载失败、无盘 dummy 或还原未证实时保持全前端 HTTP 503 隔离，按 `RESTART_REQUIRED` 重新拉起实例。
在场景 1，确认 `permit` 含对应点号操作，再在容器外执行。每代发真实请求，查询后用同一入口清理。保留宿主原始返回码、全员消费及清理回执。

```bash
container_id=${container_id:?set container_id}
item=pfi_moe_router_round
docker exec -i "$container_id" dcatpfi-registry enable "$item"
# 在该实例发送已批准的推理请求，再查询与清理
docker exec -i "$container_id" dcatpfi-registry status "$item"
docker exec -i "$container_id" dcatpfi-registry disable "$item"
```

86 BF16 可另测 `pfi_proj_in_buffer_swap` 与 `pfi_moe_expert_overflow`。87 的 V4.1 融合分支可核 #13，#7b 需先确认非融合合并边界。Muse 的 `pfi_kv_key_quant_int4_8e7b7d` 等四项按手册核验本秩恢复，跨秩差异只用于诊断。

## W10 宿主与容器如何衔接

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

## W10 宿主转发与真实验收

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
    
## 固定参数与故障处理

[导出代码](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/dcatpfi_tools/service_paired_commands.py)的 `alias` 对保留拼写和两个异文子类先取显式定义，其他名字可能带摘要后缀。宿主使用冻结文件，禁止在转发层重新推导。规范名只出现在动作参数及容器协议中。源程序可从 [service_entry.run](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/dcatpfi_tools/service_entry.py) 和 [records.py](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/dcatpfi_tools/records.py) 跟踪。

1. 先在受控目录做静态解析。核验相对路径、点号机制、三种动词与安装权限。宿主必须能拒绝额外参数、未知名、路径越界、缺失容器和多个候选容器。
2. 绑定同一服务启动身份。先用 `pfi_quant_saturation` 验证专用实例的两秩消费者，再确认停注与恢复。下一代才允许 `pfi_effect_repeat`。两代都要执行基线、真实请求、查询、停注和恢复请求。
3. RC=3 保留代号并按[全员回执](unpacked/MANUAL.md#receipts)处理。RC=4 查明确拒绝原因和是否已发送。未知状态隔离，不得删除回执。出现 `RESTART_REQUIRED` 先停止流量再分级处理，严禁在转发层默认接受重启。
4. 交接时保留 ELF 版本、宿主工作目录、容器 ID 与服务启动身份、wheel 和两份 CFE 摘要、六条 argv 与返回码、两组恢复证据。不要把密钥、模型或用户输入写入仓库。

<a id="aliases"></a>

## 54 个宿主段的精确拼写

对下表每行，分别调用 `../precision_fi/dcatpfi-registry enable <canonical>`、`status <canonical>` 与 `disable <canonical>`。三个动作均使用同一入口。段名和点号名必须按整行配对。诊断与持久操作仍受实例隔离、预算和显式授权限制。

### 通用现象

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

### 精准机理

| 宿主段名 | 容器规范名 | Role / 类型 |
| --- | --- | --- |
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

## 交付包与配置核对表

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
