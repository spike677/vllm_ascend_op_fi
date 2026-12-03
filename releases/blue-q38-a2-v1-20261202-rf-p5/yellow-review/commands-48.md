# P5-A：48项逐项命令（自动生成）

只供黄区用自己的dcat ELF审视命令格式、CFE和返回码。全部48项的FORMAL_PASS是蓝区A2验收与RF证据状态；当前只验证了验收许可运行路径，不能据此声明黄区A3或正式免许可运行通过。registered.cfe和l3.json目前仅看格式；正式运行等P5-B。

## 接入步骤（所有机制共用）

1. 校验P5-A主包及本审视包SHA，再按manifest核对逐文件。用同一Python环境安装主包三个wheel：`python -m pip install --no-index --no-deps --no-compile ./candidate/wheels/*.whl`。
2. 把本包acceptance.cfe、acceptance-l3.json放到部署只读目录；设置 `DCAT_L3=/可信目录/acceptance-l3.json`、`DCAT_SOCKET=/可信会话/session.sock`。将acceptance.cfe交给黄区现有ELF配置加载入口；这里不虚构ELF的启动选项。
3. 可信Worker初始化在模型加载后、Worker执行线程上建立authority及部署鉴权回调，配置固定profile、实际census和Native身份；详见README.md。只有受权部署可安装本轮验收permit；CLI不能自建信任。
4. 真实服务profile与下表匹配后，逐rank核对capabilities。在黄区dcat命令输入位置执行本文件四条命令，中间真实推理；clean后核对恢复、audit=0，再移除许可。名称不可改写成库行号或任意数值参数。
5. 后续P5-B切换正式L3与registered.cfe，语法保持；若有变化更新审视包。当前不要把格式样例当成免许可接入完成。

公共列举命令：`list fault`、`list fault (all) values (true)`、`list fault (class) values (<class>)`；全会话查询：`query fault`。class请使用实际列表返回值。

提示口径：除B8外均为串行验证，需要提示“该机制只验证过串行请求；并发请求可能触发守卫，使服务进入C隔离，需要重建服务。”P5-A尚未统一自动输出此句，本文件是审视说明，R7补齐show/inject。B8已验证2–8请求同一decode批次，不套用只验证串行的提示。

## text_1024_batch8_tokens4（1项）

服务配置：max_model_len=1024；max_num_batched_tokens=8192；max_num_seqs=8；生成4 token；TP2/eager/BF16。图片：不需要，文本profile；本轮验收为single_chunk=true。上下文包含prompt和生成token。

### 1. `quant.batch_shared_scale`

CFE section：`m7175616e742e62617463685f7368617265645f7363616c65`；class：`A.quant`；profile：`text_1024_batch8_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；验收使用 B8；同一实际 decode 批次至少两个请求，单请求批不注入并记录原因 同decode批次DynamicQuant共享scale。 必须有2–8个真实用户请求同时进入同一decode批次；prefill和B1跳过，保留原因。

串行提示：否；B8已有并发decode验证，仍受真实批次触发条件约束。

```text
show quant.batch_shared_scale
inject quant.batch_shared_scale
query quant.batch_shared_scale
clean quant.batch_shared_scale
```

## text_1024_tokens16（2项）

服务配置：max_model_len=1024；max_num_batched_tokens=1024；max_num_seqs=1；生成16 token；TP2/eager/BF16。图片：不需要，文本profile；本轮验收为single_chunk=true。上下文包含prompt和生成token。

### 2. `external.row38_entry_int8`

CFE section：`m65787465726e616c2e726f7733385f656e7472795f696e7438`；class：`C.comm`；profile：`text_1024_tokens16`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 TP通信入口。 真实TP2通信入口，全rank一致执行；原生hccl变体另核对匹配的拦截库SHA。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row38_entry_int8
inject external.row38_entry_int8
query external.row38_entry_int8
clean external.row38_entry_int8
```

### 3. `external.row38_hccl_int8`

CFE section：`m65787465726e616c2e726f7733385f6863636c5f696e7438`；class：`C.comm`；profile：`text_1024_tokens16`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 原生HCCL归约边界。 真实TP2通信入口，全rank一致执行；原生hccl变体另核对匹配的拦截库SHA。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row38_hccl_int8
inject external.row38_hccl_int8
query external.row38_hccl_int8
clean external.row38_hccl_int8
```

## text_1024_tokens4（35项）

服务配置：max_model_len=1024；max_num_batched_tokens=1024；max_num_seqs=1；生成4 token；TP2/eager/BF16。图片：不需要，文本profile；本轮验收为single_chunk=true。上下文包含prompt和生成token。

### 4. `10.qmm_pertoken_scale_gain`

CFE section：`m31302e716d6d5f706572746f6b656e5f7363616c655f6761696e`；class：`A.quant`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 W8A8投影DynamicQuant/QMM输入。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 10.qmm_pertoken_scale_gain
inject 10.qmm_pertoken_scale_gain
query 10.qmm_pertoken_scale_gain
clean 10.qmm_pertoken_scale_gain
```

### 5. `11.faulty_requant_half`

CFE section：`m31312e6661756c74795f72657175616e745f68616c66`；class：`A.quant`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 W8A8投影DynamicQuant/QMM输入。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 11.faulty_requant_half
inject 11.faulty_requant_half
query 11.faulty_requant_half
clean 11.faulty_requant_half
```

### 6. `18.api_half`

CFE section：`m31382e6170695f68616c66`；class：`A.perturb`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 真实RMSNorm返回。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 18.api_half
inject 18.api_half
query 18.api_half
clean 18.api_half
```

### 7. `18.variance_over4`

CFE section：`m31382e76617269616e63655f6f76657234`；class：`A.perturb`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 真实RMSNorm返回。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 18.variance_over4
inject 18.variance_over4
query 18.variance_over4
clean 18.variance_over4
```

### 8. `18.variance_under4`

CFE section：`m31382e76617269616e63655f756e64657234`；class：`A.perturb`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 真实RMSNorm返回。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 18.variance_under4
inject 18.variance_under4
query 18.variance_under4
clean 18.variance_under4
```

### 9. `20.buffer_substitute`

CFE section：`m32302e6275666665725f73756273746974757465`；class：`M.storage`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 DynamicQuant真实输入缓冲。 须匹配Native库/sidecar SHA、真实活跃对象与独占消费窗口；恢复不明时不注入。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 20.buffer_substitute
inject 20.buffer_substitute
query 20.buffer_substitute
clean 20.buffer_substitute
```

### 10. `22.wrong_row`

CFE section：`m32322e77726f6e675f726f77`；class：`I.address`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 融合mRoPE的Q/K行。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 22.wrong_row
inject 22.wrong_row
query 22.wrong_row
clean 22.wrong_row
```

### 11. `26.fia_destination`

CFE section：`m32362e6669615f64657374696e6174696f6e`；class：`M.storage`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 FIA真实residual目的缓冲。 须匹配Native库/sidecar SHA、真实活跃对象与独占消费窗口；恢复不明时不注入。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 26.fia_destination
inject 26.fia_destination
query 26.fia_destination
clean 26.fia_destination
```

### 12. `28.fia.query_partition_proxy`

CFE section：`m32382e6669612e71756572795f706172746974696f6e5f70726f7879`；class：`O.accumulate`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须命中 full-attention 的 fresh prefill；decode 和复用前缀不作为该变体命中证据 full-attention query分区。 只在fresh prefill注入；decode和cached prefix跳过，不是原硬件tiling变更。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 28.fia.query_partition_proxy
inject 28.fia.query_partition_proxy
query 28.fia.query_partition_proxy
clean 28.fia.query_partition_proxy
```

### 13. `3.act_fn_output_mantissa3_round`

CFE section：`m332e6163745f666e5f6f75747075745f6d616e7469737361335f726f756e64`；class：`A.precision`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入且满足已登记部署范围的真实调用；全 rank 持续触发；尚无最终身份资格 融合SwiGLU输出。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 3.act_fn_output_mantissa3_round
inject 3.act_fn_output_mantissa3_round
query 3.act_fn_output_mantissa3_round
clean 3.act_fn_output_mantissa3_round
```

### 14. `31.dequant_requant_path`

CFE section：`m33312e64657175616e745f72657175616e745f70617468`；class：`A.quant`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 量化投影scale或反量化重算边界。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 31.dequant_requant_path
inject 31.dequant_requant_path
query 31.dequant_requant_path
clean 31.dequant_requant_path
```

### 15. `31.scale_transfer_break`

CFE section：`m33312e7363616c655f7472616e736665725f627265616b`；class：`A.quant`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 量化投影scale或反量化重算边界。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 31.scale_transfer_break
inject 31.scale_transfer_break
query 31.scale_transfer_break
clean 31.scale_transfer_break
```

### 16. `39.matmul_range`

CFE section：`m33392e6d61746d756c5f72616e6765`；class：`O.accumulate`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 投影累加输出。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 39.matmul_range
inject 39.matmul_range
query 39.matmul_range
clean 39.matmul_range
```

### 17. `39.output_proxy`

CFE section：`m33392e6f75747075745f70726f7879`；class：`O.perturb`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 投影BF16 ND输出。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 39.output_proxy
inject 39.output_proxy
query 39.output_proxy
clean 39.output_proxy
```

### 18. `41.tail_column`

CFE section：`m34312e7461696c5f636f6c756d6e`；class：`K.storage`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 真实KV写入区域。 只在合法paged decode读取cache的路径注入；prefill直接KV路径跳过；必须装载匹配CANN9.1.0的已审Native库。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 41.tail_column
inject 41.tail_column
query 41.tail_column
clean 41.tail_column
```

### 19. `external.mlp_output_rows`

CFE section：`m65787465726e616c2e6d6c705f6f75747075745f726f7773`；class：`O.perturb`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 MLP输出行。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.mlp_output_rows
inject external.mlp_output_rows
query external.mlp_output_rows
clean external.mlp_output_rows
```

### 20. `external.module_input_gain`

CFE section：`m65787465726e616c2e6d6f64756c655f696e7075745f6761696e`；class：`A.perturb`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 投影模块输入。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.module_input_gain
inject external.module_input_gain
query external.module_input_gain
clean external.module_input_gain
```

### 21. `external.quant_result_saturation`

CFE section：`m65787465726e616c2e7175616e745f726573756c745f73617475726174696f6e`；class：`A.quant`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 W8A8投影DynamicQuant/QMM输入。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.quant_result_saturation
inject external.quant_result_saturation
query external.quant_result_saturation
clean external.quant_result_saturation
```

### 22. `external.row12_lm_head_weight`

CFE section：`m65787465726e616c2e726f7731325f6c6d5f686561645f776569676874`；class：`W.perturb`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；仅命中指定词表权重行的实际所属 rank；其它 rank 守卫，不制造调用 lm_head词表权重行。 只在目标词表行所属rank写入；非目标rank合法零写入并提供归属证明。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row12_lm_head_weight
inject external.row12_lm_head_weight
query external.row12_lm_head_weight
clean external.row12_lm_head_weight
```

### 23. `external.row14_fp8_head_post`

CFE section：`m65787465726e616c2e726f7731345f6670385f686561645f706f7374`；class：`K.precision`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 full-attention的真实K/V cache。 必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row14_fp8_head_post
inject external.row14_fp8_head_post
query external.row14_fp8_head_post
clean external.row14_fp8_head_post
```

### 24. `external.row14_fp8_head_pre_saturating`

CFE section：`m65787465726e616c2e726f7731345f6670385f686561645f7072655f73617475726174696e67`；class：`K.precision`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 full-attention的真实K/V cache。 必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row14_fp8_head_pre_saturating
inject external.row14_fp8_head_pre_saturating
query external.row14_fp8_head_pre_saturating
clean external.row14_fp8_head_pre_saturating
```

### 25. `external.row14_fp8_token_post`

CFE section：`m65787465726e616c2e726f7731345f6670385f746f6b656e5f706f7374`；class：`K.precision`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 full-attention的真实K/V cache。 必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row14_fp8_token_post
inject external.row14_fp8_token_post
query external.row14_fp8_token_post
clean external.row14_fp8_token_post
```

### 26. `external.row14_fp8_token_pre_saturating`

CFE section：`m65787465726e616c2e726f7731345f6670385f746f6b656e5f7072655f73617475726174696e67`；class：`K.precision`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 full-attention的真实K/V cache。 必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row14_fp8_token_pre_saturating
inject external.row14_fp8_token_pre_saturating
query external.row14_fp8_token_pre_saturating
clean external.row14_fp8_token_pre_saturating
```

### 27. `external.row14_int8_head_post`

CFE section：`m65787465726e616c2e726f7731345f696e74385f686561645f706f7374`；class：`K.precision`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 full-attention的真实K/V cache。 必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row14_int8_head_post
inject external.row14_int8_head_post
query external.row14_int8_head_post
clean external.row14_int8_head_post
```

### 28. `external.row14_int8_head_pre_saturating`

CFE section：`m65787465726e616c2e726f7731345f696e74385f686561645f7072655f73617475726174696e67`；class：`K.precision`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 full-attention的真实K/V cache。 必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row14_int8_head_pre_saturating
inject external.row14_int8_head_pre_saturating
query external.row14_int8_head_pre_saturating
clean external.row14_int8_head_pre_saturating
```

### 29. `external.row14_int8_token_post`

CFE section：`m65787465726e616c2e726f7731345f696e74385f746f6b656e5f706f7374`；class：`K.precision`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 full-attention的真实K/V cache。 必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row14_int8_token_post
inject external.row14_int8_token_post
query external.row14_int8_token_post
clean external.row14_int8_token_post
```

### 30. `external.row14_int8_token_pre_saturating`

CFE section：`m65787465726e616c2e726f7731345f696e74385f746f6b656e5f7072655f73617475726174696e67`；class：`K.precision`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 full-attention的真实K/V cache。 必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row14_int8_token_pre_saturating
inject external.row14_int8_token_pre_saturating
query external.row14_int8_token_pre_saturating
clean external.row14_int8_token_pre_saturating
```

### 31. `external.row19_bf16_reverse_splitk`

CFE section：`m65787465726e616c2e726f7731395f626631365f726576657273655f73706c69746b`；class：`O.accumulate`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 非量化词表投影。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row19_bf16_reverse_splitk
inject external.row19_bf16_reverse_splitk
query external.row19_bf16_reverse_splitk
clean external.row19_bf16_reverse_splitk
```

### 32. `external.row21_param_perturb`

CFE section：`m65787465726e616c2e726f7732315f706172616d5f70657274757262`；class：`W.perturb`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 量化投影持久weight_scale。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row21_param_perturb
inject external.row21_param_perturb
query external.row21_param_perturb
clean external.row21_param_perturb
```

### 33. `external.row24_exponential_noise`

CFE section：`m65787465726e616c2e726f7732345f6578706f6e656e7469616c5f6e6f697365`；class：`R.perturb`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须进入实际非贪心采样路径；temperature=0 不触发 采样器指数噪声除法。 实际非贪心采样，temperature>0；每rank32次中29次采样得分变化，模型logits与4token文本未变，NLL/PPL为空。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row24_exponential_noise
inject external.row24_exponential_noise
query external.row24_exponential_noise
clean external.row24_exponential_noise
```

### 34. `external.row2_faulty_requant`

CFE section：`m65787465726e616c2e726f77325f6661756c74795f72657175616e74`；class：`W.quant`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 量化投影int8权重主体。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row2_faulty_requant
inject external.row2_faulty_requant
query external.row2_faulty_requant
clean external.row2_faulty_requant
```

### 35. `external.row2_param_perturb`

CFE section：`m65787465726e616c2e726f77325f706172616d5f70657274757262`；class：`W.perturb`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 量化投影int8权重主体。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row2_param_perturb
inject external.row2_param_perturb
query external.row2_param_perturb
clean external.row2_param_perturb
```

### 36. `external.row37_rounding_trunc`

CFE section：`m65787465726e616c2e726f7733375f726f756e64696e675f7472756e63`；class：`A.quant`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；实际目标及精确参数范围以当前部署 L3/census 为准；未登记或越界请求不注入 W8A8投影DynamicQuant/QMM输入。 

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row37_rounding_trunc
inject external.row37_rounding_trunc
query external.row37_rounding_trunc
clean external.row37_rounding_trunc
```

### 37. `external.row40_cross_block`

CFE section：`m65787465726e616c2e726f7734305f63726f73735f626c6f636b`；class：`K.address`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 full-attention的真实K/V cache。 必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row40_cross_block
inject external.row40_cross_block
query external.row40_cross_block
clean external.row40_cross_block
```

### 38. `external.row40_in_block`

CFE section：`m65787465726e616c2e726f7734305f696e5f626c6f636b`；class：`K.address`；profile：`text_1024_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须具备真实 KV 布局、请求槽位归属和安全恢复边界；不适用时拒绝并给出具体原因 full-attention的真实K/V cache。 必须有真实请求槽位/页面代际与可证明恢复边界；prefix cache关闭，安全检查不绕过。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row40_in_block
inject external.row40_in_block
query external.row40_in_block
clean external.row40_in_block
```

## text_8192_tokens4（1项）

服务配置：max_model_len=8192；max_num_batched_tokens=8192；max_num_seqs=1；生成4 token；TP2/eager/BF16。图片：不需要，文本profile；本轮验收为single_chunk=true。上下文包含prompt和生成token。

### 39. `external.row6_rope_clip4096`

CFE section：`m65787465726e616c2e726f77365f726f70655f636c697034303936`；class：`I.address`；profile：`text_8192_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须使用已审查的 8K 档，实际 position ≥4096；短请求无效果须记录原因 RoPE实际position输入。 实际RoPE位置必须达到4096；短输入负例不注入；实测prompt4608、生成4。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.row6_rope_clip4096
inject external.row6_rope_clip4096
query external.row6_rope_clip4096
clean external.row6_rope_clip4096
```

## vision_deterministic_64_tokens4（9项）

服务配置：max_model_len=1024；max_num_batched_tokens=1024；max_num_seqs=1；生成4 token；TP2/eager/BF16。图片：需要真实64×64图片，grid=[1,4,4]；本轮验收为single_chunk=true。上下文包含prompt和生成token。

### 40. `17.spatial_padding`

CFE section：`m31372e7370617469616c5f70616464696e67`；class：`O.param`；profile：`vision_deterministic_64_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须由用户真实图片进入视觉 Conv3d；文本请求不触发；验收使用固定 64x64 图，输出 4 token 视觉真实Conv3d输入/输出。 仅真实视觉encoder消费链；请求须带图片，不能用文本代替或伪造视觉调用。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 17.spatial_padding
inject 17.spatial_padding
query 17.spatial_padding
clean 17.spatial_padding
```

### 41. `20.operator_input_precision_transform`

CFE section：`m32302e6f70657261746f725f696e7075745f707265636973696f6e5f7472616e73666f726d`；class：`A.precision`；profile：`vision_deterministic_64_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须由用户真实图片进入视觉 Conv3d；文本请求不触发；验收使用固定 64x64 图，输出 4 token 视觉真实Conv3d输入/输出。 仅真实视觉encoder消费链；请求须带图片，不能用文本代替或伪造视觉调用。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 20.operator_input_precision_transform
inject 20.operator_input_precision_transform
query 20.operator_input_precision_transform
clean 20.operator_input_precision_transform
```

### 42. `20.operator_input_precision_transform.bits2`

CFE section：`m32302e6f70657261746f725f696e7075745f707265636973696f6e5f7472616e73666f726d2e6269747332`；class：`A.precision`；profile：`vision_deterministic_64_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须由用户真实图片进入视觉 Conv3d；文本请求不触发；验收使用固定 64x64 图，输出 4 token 视觉真实Conv3d输入/输出。 仅真实视觉encoder消费链；请求须带图片，不能用文本代替或伪造视觉调用。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 20.operator_input_precision_transform.bits2
inject 20.operator_input_precision_transform.bits2
query 20.operator_input_precision_transform.bits2
clean 20.operator_input_precision_transform.bits2
```

### 43. `20.operator_input_precision_transform.bits4`

CFE section：`m32302e6f70657261746f725f696e7075745f707265636973696f6e5f7472616e73666f726d2e6269747334`；class：`A.precision`；profile：`vision_deterministic_64_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须由用户真实图片进入视觉 Conv3d；文本请求不触发；验收使用固定 64x64 图，输出 4 token 视觉真实Conv3d输入/输出。 仅真实视觉encoder消费链；请求须带图片，不能用文本代替或伪造视觉调用。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 20.operator_input_precision_transform.bits4
inject 20.operator_input_precision_transform.bits4
query 20.operator_input_precision_transform.bits4
clean 20.operator_input_precision_transform.bits4
```

### 44. `20.operator_input_precision_transform.to_fp16`

CFE section：`m32302e6f70657261746f725f696e7075745f707265636973696f6e5f7472616e73666f726d2e746f5f66703136`；class：`A.precision`；profile：`vision_deterministic_64_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须由用户真实图片进入视觉 Conv3d；文本请求不触发；验收使用固定 64x64 图，输出 4 token 视觉真实Conv3d输入/输出。 仅真实视觉encoder消费链；请求须带图片，不能用文本代替或伪造视觉调用。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 20.operator_input_precision_transform.to_fp16
inject 20.operator_input_precision_transform.to_fp16
query 20.operator_input_precision_transform.to_fp16
clean 20.operator_input_precision_transform.to_fp16
```

### 45. `32.conv3d_input_e4m3range_fakequant`

CFE section：`m33322e636f6e7633645f696e7075745f65346d3372616e67655f66616b657175616e74`；class：`A.precision`；profile：`vision_deterministic_64_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须由用户真实图片进入视觉 Conv3d；文本请求不触发；验收使用固定 64x64 图，输出 4 token 视觉真实Conv3d输入/输出。 仅真实视觉encoder消费链；请求须带图片，不能用文本代替或伪造视觉调用。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show 32.conv3d_input_e4m3range_fakequant
inject 32.conv3d_input_e4m3range_fakequant
query 32.conv3d_input_e4m3range_fakequant
clean 32.conv3d_input_e4m3range_fakequant
```

### 46. `external.conv3d_compute_downcast`

CFE section：`m65787465726e616c2e636f6e7633645f636f6d707574655f646f776e63617374`；class：`O.precision`；profile：`vision_deterministic_64_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须由用户真实图片进入视觉 Conv3d；文本请求不触发；验收使用固定 64x64 图，输出 4 token 视觉真实Conv3d输入/输出。 仅真实视觉encoder消费链；请求须带图片，不能用文本代替或伪造视觉调用。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.conv3d_compute_downcast
inject external.conv3d_compute_downcast
query external.conv3d_compute_downcast
clean external.conv3d_compute_downcast
```

### 47. `external.conv3d_internal_recompute`

CFE section：`m65787465726e616c2e636f6e7633645f696e7465726e616c5f7265636f6d70757465`；class：`O.precision`；profile：`vision_deterministic_64_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须由用户真实图片进入视觉 Conv3d；文本请求不触发；验收使用固定 64x64 图，输出 4 token 视觉真实Conv3d输入/输出。 仅真实视觉encoder消费链；请求须带图片，不能用文本代替或伪造视觉调用。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.conv3d_internal_recompute
inject external.conv3d_internal_recompute
query external.conv3d_internal_recompute
clean external.conv3d_internal_recompute
```

### 48. `external.conv3d_output_gain`

CFE section：`m65787465726e616c2e636f6e7633645f6f75747075745f6761696e`；class：`O.perturb`；profile：`vision_deterministic_64_tokens4`。

触发条件：开启期间新进入、满足当前 L3 部署范围的真实请求；全 rank 每次合格调用持续触发；须由用户真实图片进入视觉 Conv3d；文本请求不触发；验收使用固定 64x64 图，输出 4 token 视觉真实Conv3d输入/输出。 仅真实视觉encoder消费链；请求须带图片，不能用文本代替或伪造视觉调用。

串行提示：需要；P5-A以本说明提示，R7计划在show/inject自动输出。

```text
show external.conv3d_output_gain
inject external.conv3d_output_gain
query external.conv3d_output_gain
clean external.conv3d_output_gain
```

## 第15行

`15.alias_detach`：v1关闭，待重新验收。P5-A不导出其可执行CFE；不生成inject/clean命令冒充已通过。新三循环及跨进程按非确定性故障口径复核，命中位置/消费者/OFF与health恢复仍须严格通过。

生成依据：冻结acceptance.cfe + FORMAL_PASS L3精确集合 + 每项release_chain所引用的final_environment原件；不是从历史机制名手工拼接。生成器和输入SHA见commands-48-provenance.json。
