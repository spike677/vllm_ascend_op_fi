# B.2 截图预备（不启动服务）

先等 B.2 最终交付及负责人确认。r4 冻结文件不改；本清单只准备命令，不代表已经截图。五种 profile 分开启动，准备和停止顺序见交付 README。全部业务请求使用同一 vLLM API。

本清单从 r4 发行提交 fbfe31b42f6de63e756ee67c091ca3e1ef6aec56 的已校验清单生成，保留其行号修正。第28行仅为 query 分块弱代理，denominator_replay 不在本版；第39行有限值现象代理不能写成真实累加器溢出。

## 每行操作

先设置 `RELEASE` 为已校验的 B.2 解压路径，使用该行所属 profile 的新服务。准备 `OUT=/opt/dcatpfi-b2/evidence/manual-<本次时间>` 并 `mkdir -p "$OUT"`。将表内机制名填入 `MECHANISM`，按以下顺序保存原件：

```sh
DCAT=/opt/tool_0113_b2/dcat/dcat
"$DCAT" "show $MECHANISM" | tee "$OUT/show.txt"
# 用本 profile 请求原件向 vLLM 发送基线请求，保存完整 JSON。
"$DCAT" "inject $MECHANISM" | tee "$OUT/inject.txt"
# 向同一 vLLM 地址发送故障请求，保存完整 JSON。
"$DCAT" "query $MECHANISM" | tee "$OUT/query.txt"
npu-smi info | tee "$OUT/npu-smi.txt"
"$DCAT" "clean $MECHANISM" | tee "$OUT/clean.txt"
# 发送同一恢复请求，保存完整 JSON 后核对审计。
```

脚本通过 JSON_FILE 读取结果；不要靠终端短句判断恢复。完整自动演示命令为 `sh "$RELEASE/demo/demo.sh" <库行>`，该脚本自行执行基线→故障→clean→恢复并保存原件，**不要先手动 inject 再运行它**。默认演示输出为 `/opt/dcatpfi-b2/evidence/demo-row<行>-<时间>`。文本/视觉可另外使用独立效果工具比较原4题；B8、8K、通信按专用请求与 choice index 对齐。三行长回答演示属于独立展示，不扩大4-token登记范围。

| 库行 | 命名变体 | profile | 展示方式 |
|---|---|---|---|
| 2 | `external.row2_faulty_requant` | `text_1024_tokens4` | NLL / PPL |
| 3 | `3.act_fn_output_mantissa3_round` | `text_1024_tokens4` | NLL / PPL |
| 6 | `external.row6_rope_clip4096` | `text_8192_tokens4` | 回答对比及命中/恢复证据 |
| 7 | `external.mlp_output_rows` | `text_1024_tokens4` | NLL/PPL 与回答对比 |
| 9 | `external.quant_result_saturation` | `text_1024_tokens4` | NLL / PPL |
| 10 | `quant.batch_shared_scale` | `text_1024_batch8_tokens4` | 回答对比及命中/恢复证据 |
| 11 | `11.faulty_requant_half` | `text_1024_tokens4` | NLL / PPL |
| 12 | `external.row12_lm_head_weight` | `text_1024_tokens4` | NLL / PPL |
| 14 | `external.row14_int8_token_post` | `text_1024_tokens4` | NLL/PPL 与回答对比 |
| 15 | `15.alias_detach` | `text_1024_tokens4` | NLL / PPL |
| 16 | `external.conv3d_compute_downcast` | `vision_deterministic_64_tokens4` | NLL/PPL 与回答对比 |
| 17 | `17.spatial_padding` | `vision_deterministic_64_tokens4` | NLL/PPL 与回答对比 |
| 18 | `18.api_half` | `text_1024_tokens4` | NLL/PPL 与回答对比 |
| 19 | `external.row19_bf16_reverse_splitk` | `text_1024_tokens4` | NLL / PPL |
| 20 | `20.buffer_substitute` | `text_1024_tokens4` | NLL / PPL |
| 21 | `external.row21_param_perturb` | `text_1024_tokens4` | NLL / PPL |
| 22 | `22.wrong_row` | `text_1024_tokens4` | NLL / PPL |
| 23 | `39.output_proxy` | `text_1024_tokens4` | 非有限值与回答变化 |
| 24 | `external.row24_exponential_noise` | `text_1024_tokens4` | 采样变化 |
| 26 | `26.fia_destination` | `text_1024_tokens4` | NLL / PPL |
| 27 | `15.alias_detach` | `text_1024_tokens4` | NLL / PPL |
| 30 | `18.variance_under4` | `text_1024_tokens4` | NLL/PPL 与回答对比 |
| 31 | `31.scale_transfer_break` | `text_1024_tokens4` | NLL / PPL |
| 32 | `32.conv3d_input_e4m3range_fakequant` | `vision_deterministic_64_tokens4` | NLL/PPL 与回答对比 |
| 35 | `28.fia.query_partition_proxy` | `text_1024_tokens4` | NLL / PPL |
| 37 | `external.row37_rounding_trunc` | `text_1024_tokens4` | NLL / PPL |
| 38 | `external.row38_entry_int8` | `text_1024_tokens16` | 回答对比及命中/恢复证据 |
| 39 | `39.matmul_range` | `text_1024_tokens4` | 数值偏差 |
| 40 | `external.row40_in_block` | `text_1024_tokens4` | 非有限 logits 与回答对比 |
| 41 | `41.tail_column` | `text_1024_tokens4` | NLL / PPL |

## 日志与收尾

从新窗口 `launch.json` 核对本任务容器名和实际设备；`docker logs --timestamps <本任务容器> > "$OUT/vllm.log" 2>&1`。slog 路径以该部署实际日志配置为准，先用 `docker exec <本任务容器> sh -c 'printf "%s\n" "$ASCEND_PROCESS_LOG_PATH"; ls -ld /root/ascend/log /var/log/npu/slog 2>/dev/null'` 只读确认，再用 `docker cp <容器>:<已确认路径> "$OUT/slog"` 完整保存；不清空其他任务日志。没有该路径就记录未生成，不构造日志。

每次结束确认本项 clean、两个 rank 资源清零，再停止本任务宿主和 API 服务，撤销卡2/5隔离，保留原件。生成 SHA 时排除 SHA 文件自身：`find "$OUT" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > "$OUT/SHA256SUMS"`。截图开始时间和 LATEST 切换仍由负责人决定。
