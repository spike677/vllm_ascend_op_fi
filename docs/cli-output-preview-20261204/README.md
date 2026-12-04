# r4 五行回显样张（待确认）

[回显规范](../cli-output-style.md) · [计数核查](business-count-review.md) · [49 项归类](descriptions.md) · [映射勘误](coverage-review.md) · [第 7 行手动命令](corrected-demo/manual/row7.md) · [来源与 SHA](sample-index.json)

成功控制命令最多五行。终端末行为“详情”，脚本末行为 JSON_FILE。效果报告只保留三列指标和原 4 题回答变化。

第 14、30 行来自 r3 运行原件；第 7 行 show 来自 MLP 登记，其 inject/query/clean 为排版夹具（示例数值），待确认后实跑。旧投影增益原件仅留在回放索引中。

## 样张

### samples/row7-mlp-show.txt — REAL_ORIGINAL_FIELDS_ONLY

```text
[可用] MLP 行贡献丢失 — external.mlp_output_rows
作用：将选中 token 的 MLP 输出行置零，模拟贡献丢失。
位置：64 层 · mlp · 64 个目标
详情：D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\row7-mlp-show.json
```

### samples/fixture-row7-mlp-inject.txt — SYNTHETIC_LAYOUT_ONLY_MLP_FLOW

```text
[已开启] external.mlp_output_rows · 1.0 秒
位置：64 层 · mlp · 64 个目标
下一步：发起推理，再运行 dcat "query external.mlp_output_rows"
详情：D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-row7-mlp-inject.json
```

### samples/fixture-row7-mlp-query.txt — SYNTHETIC_LAYOUT_ONLY_MLP_FLOW

```text
[运行中] external.mlp_output_rows
已开启 3 分 12 秒
已注入 1 个请求 · 失败 0
详情：D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-row7-mlp-query.json
```

### samples/fixture-row7-mlp-clean.txt — SYNTHETIC_LAYOUT_ONLY_MLP_FLOW

```text
[已关闭] external.mlp_output_rows · 1.0 秒
已恢复，可以继续服务
详情：D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-row7-mlp-clean.json
```

### samples/r3-row14-show.txt — REAL_ORIGINAL

```text
[可用] K 缓存 INT8 逐 token 旋转后 — external.row14_int8_token_post
作用：以逐 token 尺度对写入 K 缓存的值做 INT8 量化变换。
位置：16 层 · self_attn.attn · 16 个目标
详情：/root/.local/state/dcatpfi/operations/20261204-103106-show-zfcljr_g.json
```

### samples/r3-row14-inject.txt — REAL_ORIGINAL

```text
[已开启] external.row14_int8_token_post · 50.5 秒
位置：16 层 · self_attn.attn · 16 个目标
下一步：发起推理，再运行 dcat "query external.row14_int8_token_post"
详情：/root/.local/state/dcatpfi/operations/20261204-103125-enable-r8023avm.json
```

### samples/r3-row14-query.txt — REAL_ORIGINAL

```text
[运行中] external.row14_int8_token_post
已注入 1 个请求 · 失败 0
详情：/root/.local/state/dcatpfi/operations/20261204-103412-status-son_s521.json
```

### samples/r3-row14-clean.txt — REAL_ORIGINAL

```text
[已关闭] external.row14_int8_token_post · 29.2 秒
已恢复，可以继续服务
详情：/root/.local/state/dcatpfi/operations/20261204-103412-disable-0unphzde.json
```

### samples/r3-row14-measurement-report.txt — REAL_ORIGINAL

```text
指标             基线             故障             变化
NLL              0.711201         0.631079         -0.0801225
PPL              2.03644          1.87964          × 0.923003
非有限值         0                0                0
原 4 题回答：无变化
详情：/home/dcat-q38-full-20261201/r3-text3-1796379723187166714/row-14-external_row14_int8_token_post/measurement-report.json
```

### samples/r3-row30-show.txt — REAL_ORIGINAL

```text
[可用] 归一化方差偏小代理 — 18.variance_under4
作用：按方差偏小 4 倍对应的固定增益放大归一化输出。
位置：64 层 · input_layernorm、post_attention_layernorm 等 · 161 个目标
详情：/root/.local/state/dcatpfi/operations/20261204-103459-show-ou0x9cav.json
```

### samples/r3-row30-inject.txt — REAL_ORIGINAL

```text
[已开启] 18.variance_under4 · 59.1 秒
位置：64 层 · input_layernorm、post_attention_layernorm 等 · 161 个目标
下一步：发起推理，再运行 dcat "query 18.variance_under4"
详情：/root/.local/state/dcatpfi/operations/20261204-103518-enable-0a94q6ly.json
```

### samples/r3-row30-query.txt — REAL_ORIGINAL

```text
[运行中] 18.variance_under4
已注入 1 个请求 · 失败 0
详情：/root/.local/state/dcatpfi/operations/20261204-103730-status-nv5ks79g.json
```

### samples/r3-row30-clean.txt — REAL_ORIGINAL

```text
[已关闭] 18.variance_under4 · 29.8 秒
已恢复，可以继续服务
详情：/root/.local/state/dcatpfi/operations/20261204-103730-disable-tb3k4p4g.json
```

### samples/r3-row30-measurement-report.txt — REAL_ORIGINAL

```text
指标             基线             故障             变化
NLL              1.36414          11.4061          10.0419
PPL              3.91236          89,867           × 22,970.1
非有限值         0                0                0
原 4 题回答：有变化
详情：/home/dcat-q38-full-20261201/r3-text3-1796379723187166714/row-18-18_variance_under4/measurement-report.json
```

### samples/r3-list.txt — REAL_ORIGINAL

```text
[可用] 当前部署能力
可用  external.module_input_gain
可用  18.variance_under4
可用  external.row14_int8_token_post
详情：/root/.local/state/dcatpfi/operations/20261204-102645-list-k7bq1uef.json
```

### samples/r3-startup.txt — REAL_ORIGINAL

```text
[可用] 服务就绪
下一步：dcat "list fault"
详情：/home/dcat-q38-full-20261201/r3-text3-1796379723187166714/service/ready.json
```

### samples/r3-inject-stderr.txt — REAL_PROGRESS_LOG

```text
开启中，已等待 0 秒
开启中，已等待 5 秒
开启中，已等待 10 秒
开启中，已等待 15 秒
开启中，已等待 20 秒
开启中，已等待 25 秒
开启中，已等待 30 秒
开启中，已等待 35 秒
开启中，已等待 40 秒
开启中，已等待 45 秒
开启中，已等待 50 秒
```

### samples/r3-clean-stderr.txt — REAL_PROGRESS_LOG

```text
清除中，已等待 0 秒
清除中，已等待 5 秒
清除中，已等待 10 秒
清除中，已等待 15 秒
清除中，已等待 20 秒
清除中，已等待 25 秒
```

### samples/fixture-missing-rank.txt — SYNTHETIC_LAYOUT_ONLY: 删除rank1 counters并标UNKNOWN

```text
[状态未知] external.row14_int8_token_post
已注入 1 个请求
原因：运行证据异常，改动状态待确认
处理：暂停新流量，查看详情
rank 1：状态未知
详情：D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-missing-rank.json
```

### samples/fixture-recovery-unproven.txt — SYNTHETIC_LAYOUT_ONLY: 将字节恢复证明改为缺失

```text
[恢复未证实] external.row14_int8_token_post
恢复未证实；暂停新流量，查看详情
详情：D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-recovery-unproven.json
```

### samples/fixture-snapshot-warning.txt — SYNTHETIC_LAYOUT_ONLY: 把rank0快照设为上限75%，warning为是

```text
[运行中] external.row14_int8_token_post
已注入 1 个请求 · 失败 0
警告：证据快照接近或超过上限，请先 clean
详情：D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-snapshot-warning.json
```

### samples/fixture-refused.txt — SYNTHETIC_LAYOUT_ONLY

```text
[无法开启] external.row14_int8_token_post
原因：当前配置不满足注入条件；改动状态未知
处理：暂停新流量；检查部署、许可和目标配置
详情：D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-refused.json
```

### samples/fixture-refused-no-write.txt — SYNTHETIC_LAYOUT_ONLY

```text
[无法开启] external.row14_int8_token_post
原因：当前配置不满足注入条件；未改动，服务可继续
处理：检查部署、许可和目标配置
详情：D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-refused-no-write.json
```

### samples/real-service-missing.txt — REAL_ORIGINAL_FIELDS_ONLY

```text
[操作失败] 当前部署
原因：找不到故障控制服务；改动状态未知
处理：暂停新流量；启动对应 profile 的服务后重试
详情：D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\real-service-missing.json
```

## 实施顺序

确认样张后接入 r4：原件回放 → A2 第 7（MLP）、14、30、40 行 → 截图。B.2 在截图后发布；v1.1 按 A、B、C 三包推进。
