# P5-B：49 项正式路径命令审视

本包供黄区用自己的 dcat ELF 确认命令格式、CFE、提示和返回码。蓝区已验证的是包内精确 A2 / vLLM 0.26 / Qwen3.8 W8A8 / TP2 组合；不能把 A3 或 V4 当成已登记，不能改硬件/模型字段借用登记。

## 取件和接入

1. 先校验最终 P5-B 交付索引、ZIP 和 manifest，再安装同包三个 wheel；不混入另一份源码目录。
2. 可信部署初始化器按主包 r7-formal-integration.md 安装固定 SHA 的 formal-registry.json。宿主保留鉴权；CLI 不创建信任、不能安装验收许可或登记。
3. 设置 `DCAT_L3=/可信目录/l3.json`、`DCAT_SOCKET=/可信会话/session.sock`，将 registered.cfe 放在补丁旧版入口同目录，使用宿主绝对路径 `/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "<cmd>"`。不覆盖 /usr/local/bin/dcat；宿主 registry 通过可信 Unix socket 连接容器服务。
4. 正式组合使用 PRODUCT_REGISTERED，不安装临时验收许可；身份不匹配应被拒绝。黄区六条原文及49项命令证据已收到，不再等待补命令证据；负责人演示在B.1后进行。不把这份格式审视当成 A3 验收。

同一真实服务执行：`list fault` → `show <机制>` → 基线推理 → `inject <机制>` → 故障推理 → `query <机制>` → `clean <机制>` → OFF/health 和 audit。

普通请求经过可信宿主 request() 排队；B8 保留真实并发。不得绕过宿主访问私有后端。

该机制只验证过串行请求；开启期间宿主会把并发请求排队逐个执行。绕过宿主入口的并发请求可能触发守卫，使服务进入 C 隔离，需要重建服务。

退出码：0 成功；2 参数/歧义；4 契约拒绝（保留拒绝码）；5 工具或服务异常。未知名称、重复 inject、重复 clean、未登记或身份漂移必须按实际返回记录。

## 逐项精确名称

### 1. `external.row2_faulty_requant`

profile：`text_1024_tokens4`；class：`W.quant`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row2_faulty_requant
inject external.row2_faulty_requant
query external.row2_faulty_requant
clean external.row2_faulty_requant
```

### 2. `external.row2_param_perturb`

profile：`text_1024_tokens4`；class：`W.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row2_param_perturb
inject external.row2_param_perturb
query external.row2_param_perturb
clean external.row2_param_perturb
```

### 3. `3.act_fn_output_mantissa3_round`

profile：`text_1024_tokens4`；class：`A.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 3.act_fn_output_mantissa3_round
inject 3.act_fn_output_mantissa3_round
query 3.act_fn_output_mantissa3_round
clean 3.act_fn_output_mantissa3_round
```

### 4. `external.row6_rope_clip4096`

profile：`text_8192_tokens4`；class：`I.address`。
已验证范围：`{"max_context": 8192, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row6_rope_clip4096
inject external.row6_rope_clip4096
query external.row6_rope_clip4096
clean external.row6_rope_clip4096
```

### 5. `external.module_input_gain`

profile：`text_1024_tokens4`；class：`A.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.module_input_gain
inject external.module_input_gain
query external.module_input_gain
clean external.module_input_gain
```

### 6. `external.mlp_output_rows`

profile：`text_1024_tokens4`；class：`O.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.mlp_output_rows
inject external.mlp_output_rows
query external.mlp_output_rows
clean external.mlp_output_rows
```

### 7. `external.quant_result_saturation`

profile：`text_1024_tokens4`；class：`A.quant`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.quant_result_saturation
inject external.quant_result_saturation
query external.quant_result_saturation
clean external.quant_result_saturation
```

### 8. `quant.batch_shared_scale`

profile：`text_1024_batch8_tokens4`；class：`A.quant`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 8, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show quant.batch_shared_scale
inject quant.batch_shared_scale
query quant.batch_shared_scale
clean quant.batch_shared_scale
```

### 9. `10.qmm_pertoken_scale_gain`

profile：`text_1024_tokens4`；class：`A.quant`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 10.qmm_pertoken_scale_gain
inject 10.qmm_pertoken_scale_gain
query 10.qmm_pertoken_scale_gain
clean 10.qmm_pertoken_scale_gain
```

### 10. `11.faulty_requant_half`

profile：`text_1024_tokens4`；class：`A.quant`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 11.faulty_requant_half
inject 11.faulty_requant_half
query 11.faulty_requant_half
clean 11.faulty_requant_half
```

### 11. `external.row12_lm_head_weight`

profile：`text_1024_tokens4`；class：`W.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row12_lm_head_weight
inject external.row12_lm_head_weight
query external.row12_lm_head_weight
clean external.row12_lm_head_weight
```

### 12. `external.row14_int8_token_post`

profile：`text_1024_tokens4`；class：`K.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row14_int8_token_post
inject external.row14_int8_token_post
query external.row14_int8_token_post
clean external.row14_int8_token_post
```

### 13. `external.row14_int8_head_post`

profile：`text_1024_tokens4`；class：`K.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row14_int8_head_post
inject external.row14_int8_head_post
query external.row14_int8_head_post
clean external.row14_int8_head_post
```

### 14. `external.row14_fp8_token_post`

profile：`text_1024_tokens4`；class：`K.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row14_fp8_token_post
inject external.row14_fp8_token_post
query external.row14_fp8_token_post
clean external.row14_fp8_token_post
```

### 15. `external.row14_fp8_head_post`

profile：`text_1024_tokens4`；class：`K.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row14_fp8_head_post
inject external.row14_fp8_head_post
query external.row14_fp8_head_post
clean external.row14_fp8_head_post
```

### 16. `external.row14_int8_token_pre_saturating`

profile：`text_1024_tokens4`；class：`K.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row14_int8_token_pre_saturating
inject external.row14_int8_token_pre_saturating
query external.row14_int8_token_pre_saturating
clean external.row14_int8_token_pre_saturating
```

### 17. `external.row14_int8_head_pre_saturating`

profile：`text_1024_tokens4`；class：`K.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row14_int8_head_pre_saturating
inject external.row14_int8_head_pre_saturating
query external.row14_int8_head_pre_saturating
clean external.row14_int8_head_pre_saturating
```

### 18. `external.row14_fp8_token_pre_saturating`

profile：`text_1024_tokens4`；class：`K.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row14_fp8_token_pre_saturating
inject external.row14_fp8_token_pre_saturating
query external.row14_fp8_token_pre_saturating
clean external.row14_fp8_token_pre_saturating
```

### 19. `external.row14_fp8_head_pre_saturating`

profile：`text_1024_tokens4`；class：`K.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row14_fp8_head_pre_saturating
inject external.row14_fp8_head_pre_saturating
query external.row14_fp8_head_pre_saturating
clean external.row14_fp8_head_pre_saturating
```

### 20. `15.alias_detach`

profile：`text_1024_tokens4`；class：`M.storage`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 15.alias_detach
inject 15.alias_detach
query 15.alias_detach
clean 15.alias_detach
```

### 21. `external.conv3d_compute_downcast`

profile：`vision_deterministic_64_tokens4`；class：`O.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": [1, 4, 4]}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.conv3d_compute_downcast
inject external.conv3d_compute_downcast
query external.conv3d_compute_downcast
clean external.conv3d_compute_downcast
```

### 22. `17.spatial_padding`

profile：`vision_deterministic_64_tokens4`；class：`O.param`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": [1, 4, 4]}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 17.spatial_padding
inject 17.spatial_padding
query 17.spatial_padding
clean 17.spatial_padding
```

### 23. `external.conv3d_output_gain`

profile：`vision_deterministic_64_tokens4`；class：`O.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": [1, 4, 4]}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.conv3d_output_gain
inject external.conv3d_output_gain
query external.conv3d_output_gain
clean external.conv3d_output_gain
```

### 24. `18.api_half`

profile：`text_1024_tokens4`；class：`A.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 18.api_half
inject 18.api_half
query 18.api_half
clean 18.api_half
```

### 25. `external.row19_bf16_reverse_splitk`

profile：`text_1024_tokens4`；class：`O.accumulate`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row19_bf16_reverse_splitk
inject external.row19_bf16_reverse_splitk
query external.row19_bf16_reverse_splitk
clean external.row19_bf16_reverse_splitk
```

### 26. `20.buffer_substitute`

profile：`text_1024_tokens4`；class：`M.storage`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 20.buffer_substitute
inject 20.buffer_substitute
query 20.buffer_substitute
clean 20.buffer_substitute
```

### 27. `20.operator_input_precision_transform`

profile：`vision_deterministic_64_tokens4`；class：`A.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": [1, 4, 4]}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 20.operator_input_precision_transform
inject 20.operator_input_precision_transform
query 20.operator_input_precision_transform
clean 20.operator_input_precision_transform
```

### 28. `external.row21_param_perturb`

profile：`text_1024_tokens4`；class：`W.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row21_param_perturb
inject external.row21_param_perturb
query external.row21_param_perturb
clean external.row21_param_perturb
```

### 29. `22.wrong_row`

profile：`text_1024_tokens4`；class：`I.address`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 22.wrong_row
inject 22.wrong_row
query 22.wrong_row
clean 22.wrong_row
```

### 30. `39.output_proxy`

profile：`text_1024_tokens4`；class：`O.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 39.output_proxy
inject 39.output_proxy
query 39.output_proxy
clean 39.output_proxy
```

### 31. `external.row24_exponential_noise`

profile：`text_1024_tokens4`；class：`R.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row24_exponential_noise
inject external.row24_exponential_noise
query external.row24_exponential_noise
clean external.row24_exponential_noise
```

### 32. `26.fia_destination`

profile：`text_1024_tokens4`；class：`M.storage`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 26.fia_destination
inject 26.fia_destination
query 26.fia_destination
clean 26.fia_destination
```

### 33. `28.fia.query_partition_proxy`

profile：`text_1024_tokens4`；class：`O.accumulate`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 28.fia.query_partition_proxy
inject 28.fia.query_partition_proxy
query 28.fia.query_partition_proxy
clean 28.fia.query_partition_proxy
```

### 34. `18.variance_over4`

profile：`text_1024_tokens4`；class：`A.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 18.variance_over4
inject 18.variance_over4
query 18.variance_over4
clean 18.variance_over4
```

### 35. `18.variance_under4`

profile：`text_1024_tokens4`；class：`A.perturb`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 18.variance_under4
inject 18.variance_under4
query 18.variance_under4
clean 18.variance_under4
```

### 36. `31.scale_transfer_break`

profile：`text_1024_tokens4`；class：`A.quant`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 31.scale_transfer_break
inject 31.scale_transfer_break
query 31.scale_transfer_break
clean 31.scale_transfer_break
```

### 37. `31.dequant_requant_path`

profile：`text_1024_tokens4`；class：`A.quant`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 31.dequant_requant_path
inject 31.dequant_requant_path
query 31.dequant_requant_path
clean 31.dequant_requant_path
```

### 38. `32.conv3d_input_e4m3range_fakequant`

profile：`vision_deterministic_64_tokens4`；class：`A.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": [1, 4, 4]}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 32.conv3d_input_e4m3range_fakequant
inject 32.conv3d_input_e4m3range_fakequant
query 32.conv3d_input_e4m3range_fakequant
clean 32.conv3d_input_e4m3range_fakequant
```

### 39. `external.conv3d_internal_recompute`

profile：`vision_deterministic_64_tokens4`；class：`O.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": [1, 4, 4]}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.conv3d_internal_recompute
inject external.conv3d_internal_recompute
query external.conv3d_internal_recompute
clean external.conv3d_internal_recompute
```

### 40. `external.row37_rounding_trunc`

profile：`text_1024_tokens4`；class：`A.quant`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row37_rounding_trunc
inject external.row37_rounding_trunc
query external.row37_rounding_trunc
clean external.row37_rounding_trunc
```

### 41. `external.row38_entry_int8`

profile：`text_1024_tokens16`；class：`C.comm`。
已验证范围：`{"max_context": 1024, "max_tokens": 16, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row38_entry_int8
inject external.row38_entry_int8
query external.row38_entry_int8
clean external.row38_entry_int8
```

### 42. `external.row38_hccl_int8`

profile：`text_1024_tokens16`；class：`C.comm`。
已验证范围：`{"max_context": 1024, "max_tokens": 16, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row38_hccl_int8
inject external.row38_hccl_int8
query external.row38_hccl_int8
clean external.row38_hccl_int8
```

### 43. `39.matmul_range`

profile：`text_1024_tokens4`；class：`O.accumulate`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 39.matmul_range
inject 39.matmul_range
query 39.matmul_range
clean 39.matmul_range
```

### 44. `external.row40_in_block`

profile：`text_1024_tokens4`；class：`K.address`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row40_in_block
inject external.row40_in_block
query external.row40_in_block
clean external.row40_in_block
```

### 45. `external.row40_cross_block`

profile：`text_1024_tokens4`；class：`K.address`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show external.row40_cross_block
inject external.row40_cross_block
query external.row40_cross_block
clean external.row40_cross_block
```

### 46. `41.tail_column`

profile：`text_1024_tokens4`；class：`K.storage`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": null}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 41.tail_column
inject 41.tail_column
query 41.tail_column
clean 41.tail_column
```

### 47. `20.operator_input_precision_transform.bits4`

profile：`vision_deterministic_64_tokens4`；class：`A.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": [1, 4, 4]}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 20.operator_input_precision_transform.bits4
inject 20.operator_input_precision_transform.bits4
query 20.operator_input_precision_transform.bits4
clean 20.operator_input_precision_transform.bits4
```

### 48. `20.operator_input_precision_transform.bits2`

profile：`vision_deterministic_64_tokens4`；class：`A.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": [1, 4, 4]}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 20.operator_input_precision_transform.bits2
inject 20.operator_input_precision_transform.bits2
query 20.operator_input_precision_transform.bits2
clean 20.operator_input_precision_transform.bits2
```

### 49. `20.operator_input_precision_transform.to_fp16`

profile：`vision_deterministic_64_tokens4`；class：`A.precision`。
已验证范围：`{"max_context": 1024, "max_tokens": 4, "max_num_seqs": 1, "single_chunk": true, "image_grid": [1, 4, 4]}`。正式服务策略由当前 capabilities 返回；范围放行不等于所有范围均已实测。

```text
show 20.operator_input_precision_transform.to_fp16
inject 20.operator_input_precision_transform.to_fp16
query 20.operator_input_precision_transform.to_fp16
clean 20.operator_input_precision_transform.to_fp16
```

## 特殊要求

- 15.alias_detach 已恢复为本轮 49 项之一；只免除 fault logits/hidden 可重复要求，命中指纹、消费者、每循环效果及 OFF/health 精确恢复仍保留。
- Batch 只在至少两个真实请求同处一个 decode 批次时触发；B1 跳过，恢复金丝雀必须串行。
- 视觉九项使用真实图片；已验证工作负载是确定性 64×64 图片，不能用纯文本补造视觉调用。
- 第38行两个通信变体已验证16 token；第6行需8K部署且实际位置达到4096。
- 持久权重和KV必须保留租约、页面归属、代际、排空与恢复检查；C状态拒绝正常推理和新的开启，需重建服务。
- row24 改变采样得分，不能据此声称模型 logits 或短文本必然变化。
- 33、34仍暂缓，不导出为本轮可执行正式能力。
