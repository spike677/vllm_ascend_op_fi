# r4 回显样张（待确认）

[49 项三类归类](descriptions.md) · [映射勘误与统计](coverage-review.md) · [第 7 行手动命令](corrected-demo/manual/row7.md) · [来源与 SHA](sample-index.json) · [回显规范](../cli-output-style.md)

本轮使用短句说明作用与状态；效果报告显示基线、故障和变化，SHA 留在 JSON。第 7 行主变体改为 MLP 行置零，原投影增益记录作为第二变体保留。

样张来源：既有登记与运行原件。拒绝和缺证场景为标明来源的离线夹具；第 7 行 MLP 当前展示登记信息，新的演示效果尚待实跑。

## 样张

### samples/row7-mlp-show.txt — REAL_ORIGINAL_FIELDS_ONLY

```text
[OK] 可用  MLP 行贡献丢失 — external.mlp_output_rows（故障库第 7 行 · 现象代理）
  环境：            已验证 · 正式登记
  作用：            将选中 token 的 MLP 输出行置零，模拟贡献丢失。
  登记目标：        64 个；64 层（0–63）
  模块：            mlp 64
  部署：            Ascend 910B4 · vLLM-Ascend 0.26 · CANN 9.1.0 · Qwen3.8-27B W8A8 · TP2
  已验证范围：      上下文 1,024；生成 4 token；1 序列
  效果展示：        NLL/PPL 与回答对比
  下一步：          dcat "inject external.mlp_output_rows"
JSON_FILE=D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\row7-mlp-show.json
```

### samples/r3-row14-show.txt — REAL_ORIGINAL

```text
[OK] 可用  K 缓存 INT8 逐 token 旋转后 — external.row14_int8_token_post  3.0 秒
  覆盖：            故障库第 14 行 · 原机理复现
  环境：            已验证 · 正式登记
  作用：            以逐 token 尺度对写入 K 缓存的值做 INT8 量化变换。
  登记目标：        16 个；16 层（3–63，间隔 4）
  模块：            self_attn.attn 16
  部署：            Ascend 910B4 · vLLM-Ascend 0.26 · CANN 9.1.0 · Qwen3.8-27B W8A8 · TP2
  已验证范围：      上下文 1,024；生成 4 token；1 序列
  服务容量：        上下文 8,192；生成 8,190 token；1 序列
  效果展示：        NLL/PPL 与回答对比
  下一步：          dcat "inject external.row14_int8_token_post"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103106-show-zfcljr_g.json
```

### samples/r3-row14-inject.txt — REAL_ORIGINAL

```text
[OK] 已开启  external.row14_int8_token_post  50.5 秒
  会话：            owner worker-group-6dbf28a7...；代际 1
  请求：            等待符合条件的推理请求
  金丝雀基线：      2 次
  下一步：          dcat "query external.row14_int8_token_post"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103125-enable-r8023avm.json
```

### samples/r3-row14-query.txt — REAL_ORIGINAL

```text
[OK] 已开启  external.row14_int8_token_post  0.2 秒
  会话：            owner worker-group-6dbf28a7...；代际 1
  请求来源：        业务 1；测量 8；金丝雀 2
  rank 0 调用：     施加 656；改变 656；失败 0
  rank 1 调用：     施加 656；改变 656；失败 0
  合计调用：        施加 1,312；改变 1,312；失败 0
  最近请求：        #9
  快照：            rank 0：1.79 MiB / 16 MiB（11.17%）
  快照：            rank 1：1.79 MiB / 16 MiB（11.17%）
  元素级统计：      本版未提供
  下一步：          dcat "clean external.row14_int8_token_post"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103412-status-son_s521.json
```

### samples/r3-row14-clean.txt — REAL_ORIGINAL

```text
[OK] 已关闭  external.row14_int8_token_post  29.2 秒
  恢复：            字节 已恢复；金丝雀 一致
  审计：            rank 0、rank 1 资源为 0
  rank 0 调用：     施加 656；改变 656；失败 0
  rank 1 调用：     施加 656；改变 656；失败 0
  合计调用：        施加 1,312；改变 1,312；失败 0
  下一步：          可继续服务
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103412-disable-0unphzde.json
```

### samples/r3-row14-measurement-report.txt — REAL_ORIGINAL

```text
[OK] 效果报告  external.row14_int8_token_post  15.0 秒
  指标                 基线             故障             变化
  NLL                  0.711201         0.631079         -0.0801225
  PPL                  2.03644          1.87964          × 0.923003
  非有限值             0                0                0
  测量题数：        4 题
  原 4 题测量回答： 无变化
JSON_FILE=/home/dcat-q38-full-20261201/r3-text3-1796379723187166714/row-14-external_row14_int8_token_post/measurement-report.json
```

### samples/r3-row30-show.txt — REAL_ORIGINAL

```text
[OK] 可用  归一化方差偏小代理 — 18.variance_under4（故障库第 30 行 · 现象代理）  2.8 秒
  环境：            已验证 · 正式登记
  作用：            按方差偏小 4 倍对应的固定增益放大归一化输出。
  登记目标：        161 个；64 层（0–63）；层外 language_model.model.norm
  模块：            input_layernorm 64 · post_attention_layernorm 64 · self_attn.fused.k_norm 16
                    self_attn.fused.q_norm 16
  部署：            Ascend 910B4 · vLLM-Ascend 0.26 · CANN 9.1.0 · Qwen3.8-27B W8A8 · TP2
  已验证范围：      上下文 1,024；生成 4 token；1 序列
  服务容量：        上下文 8,192；生成 8,190 token；1 序列
  效果展示：        NLL/PPL 与回答对比
  下一步：          dcat "inject 18.variance_under4"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103459-show-ou0x9cav.json
```

### samples/r3-row30-inject.txt — REAL_ORIGINAL

```text
[OK] 已开启  18.variance_under4  59.1 秒
  会话：            owner worker-group-404ed481...；代际 1
  请求：            等待符合条件的推理请求
  金丝雀基线：      2 次
  下一步：          dcat "query 18.variance_under4"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103518-enable-0a94q6ly.json
```

### samples/r3-row30-query.txt — REAL_ORIGINAL

```text
[OK] 已开启  18.variance_under4  0.2 秒
  会话：            owner worker-group-404ed481...；代际 1
  请求来源：        业务 1；测量 8；金丝雀 2
  rank 0 调用：     施加 9,177；改变 9,177；失败 0
  rank 1 调用：     施加 9,177；改变 9,177；失败 0
  合计调用：        施加 18,354；改变 18,354；失败 0
  最近请求：        cmpl-844d05ba82b56a7f-0-85c3233c；施加 1,288 次
  元素级统计：      本版未提供
  下一步：          dcat "clean 18.variance_under4"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103730-status-nv5ks79g.json
```

### samples/r3-row30-clean.txt — REAL_ORIGINAL

```text
[OK] 已关闭  18.variance_under4  29.8 秒
  恢复：            字节 已恢复；金丝雀 一致
  审计：            rank 0、rank 1 资源为 0
  rank 0 调用：     施加 9,177；改变 9,177；失败 0
  rank 1 调用：     施加 9,177；改变 9,177；失败 0
  合计调用：        施加 18,354；改变 18,354；失败 0
  下一步：          可继续服务
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103730-disable-tb3k4p4g.json
```

### samples/r3-row30-measurement-report.txt — REAL_ORIGINAL

```text
[OK] 效果报告  18.variance_under4  14.6 秒
  指标                 基线             故障             变化
  NLL                  1.36414          11.4061          10.0419
  PPL                  3.91236          89,867           × 22,970.1
  非有限值             0                0                0
  测量题数：        4 题
  原 4 题测量回答： 有变化
JSON_FILE=/home/dcat-q38-full-20261201/r3-text3-1796379723187166714/row-18-18_variance_under4/measurement-report.json
```

### samples/r3-row7-show.txt — REAL_ORIGINAL

```text
[OK] 可用  投影输入增益 — external.module_input_gain（故障库第 7 行 · 现象代理）  2.8 秒
  环境：            已验证 · 正式登记
  作用：            改变投影模块输入幅值，观察下游量化与推理变化。
  登记目标：        304 个；64 层（0–63）
  模块：            mlp.down_proj 64 · mlp.gate_up_proj 64 · linear_attn.in_proj_ba 48
                    linear_attn.in_proj_qkvz 48 · linear_attn.out_proj 48 · 其他 32
  部署：            Ascend 910B4 · vLLM-Ascend 0.26 · CANN 9.1.0 · Qwen3.8-27B W8A8 · TP2
  已验证范围：      上下文 1,024；生成 4 token；1 序列
  服务容量：        上下文 8,192；生成 8,190 token；1 序列
  效果展示：        NLL/PPL 与回答对比
  下一步：          dcat "inject external.module_input_gain"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-102653-show-352xnoqx.json
```

### samples/r3-row7-inject.txt — REAL_ORIGINAL

```text
[OK] 已开启  external.module_input_gain  54.9 秒
  会话：            owner worker-group-6bf9d8a5...；代际 1
  请求：            等待符合条件的推理请求
  金丝雀基线：      2 次
  下一步：          dcat "query external.module_input_gain"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-102712-enable-fahda8no.json
```

### samples/r3-row7-query.txt — REAL_ORIGINAL

```text
[OK] 已开启  external.module_input_gain  0.2 秒
  会话：            owner worker-group-6bf9d8a5...；代际 1
  请求来源：        业务 1；测量 8；金丝雀 2
  rank 0 调用：     施加 12,464；改变 12,464；失败 0
  rank 1 调用：     施加 12,464；改变 12,464；失败 0
  合计调用：        施加 24,928；改变 24,928；失败 0
  最近请求：        cmpl-b43d0344512438b4-0-be4203c0；施加 2,432 次
  元素级统计：      本版未提供
  下一步：          dcat "clean external.module_input_gain"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103022-status-j7wsik20.json
```

### samples/r3-row7-clean.txt — REAL_ORIGINAL

```text
[OK] 已关闭  external.module_input_gain  26.9 秒
  恢复：            字节 已恢复；金丝雀 一致
  审计：            rank 0、rank 1 资源为 0
  rank 0 调用：     施加 12,464；改变 12,464；失败 0
  rank 1 调用：     施加 12,464；改变 12,464；失败 0
  合计调用：        施加 24,928；改变 24,928；失败 0
  下一步：          可继续服务
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103022-disable-2mwy_wf0.json
```

### samples/r3-row7-measurement-report.txt — REAL_ORIGINAL

```text
[OK] 效果报告  external.module_input_gain  14.5 秒
  指标                 基线             故障             变化
  NLL                  1.36414          1.39276          0.0286242
  PPL                  3.91236          4.02596          × 1.02904
  非有限值             0                0                0
  测量题数：        4 题
  原 4 题测量回答： 有变化
JSON_FILE=/home/dcat-q38-full-20261201/r3-text3-1796379723187166714/row-7-external_module_input_gain/measurement-report.json
```

### samples/r3-list.txt — REAL_ORIGINAL

```text
[OK] 可用  当前部署能力
  部署：            07a319a5366f4683939c46a8a937d53e
  概览：            text_1024_tokens4 / 可用 3 / 受限 0
  状态    机制                                         库行
  可用    external.module_input_gain                   7
  可用    18.variance_under4                           30
  可用    external.row14_int8_token_post               14
  下一步：          dcat "show <机制名>"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-102645-list-k7bq1uef.json
```

### samples/r3-startup.txt — REAL_ORIGINAL

```text
[OK] 可用  服务就绪（历史原件）
  API：             已就绪（host.log）
  故障控制：        已就绪（host.log）
  profile：         text_1024_tokens4
  已响应 rank：     0、1
  可用机制：        3 个（各机制 rank 原件见详情）
  日志：            /home/dcat-q38-full-20261201/r3-text3-1796379723187166714/service/vllm-host.log
  下一步：          dcat "list fault"
JSON_FILE=/home/dcat-q38-full-20261201/r3-text3-1796379723187166714/service/ready.json
```

### samples/r3-inject-stderr.txt — REAL_PROGRESS_LOG

```text
[进行中] 开启中，已等待 0 秒
[进行中] 开启中，已等待 5 秒
[阶段] 检查可用能力
[阶段] 选择已登记配置
[阶段] 检查可用能力
[进行中] 开启中，已等待 10 秒
[阶段] 执行金丝雀校验请求
[进行中] 开启中，已等待 15 秒
[阶段] 检查可用能力
[阶段] 准备本次注入
[进行中] 开启中，已等待 20 秒
[阶段] 检查可用能力
[进行中] 开启中，已等待 25 秒
[阶段] 准备本次注入
[进行中] 开启中，已等待 30 秒
[进行中] 开启中，已等待 35 秒
[进行中] 开启中，已等待 40 秒
[进行中] 开启中，已等待 45 秒
[阶段] 开启故障
[进行中] 开启中，已等待 50 秒
```

### samples/r3-clean-stderr.txt — REAL_PROGRESS_LOG

```text
[进行中] 清除中，已等待 0 秒
[进行中] 清除中，已等待 5 秒
[阶段] 关闭与恢复校验
[进行中] 清除中，已等待 10 秒
[进行中] 清除中，已等待 15 秒
[阶段] 解除绑定
[进行中] 清除中，已等待 20 秒
[进行中] 清除中，已等待 25 秒
```

### samples/fixture-missing-rank.txt — SYNTHETIC_LAYOUT_ONLY: 删除rank1 counters并标UNKNOWN

```text
[UNKNOWN] 状态未知  external.row14_int8_token_post
  原因：            rank 计数或合计缺失/不一致
  请求来源：        业务 1；测量 8；金丝雀 2
  rank 0 调用：     施加 656；改变 656；失败 0
  rank 1 调用：     状态未知
  合计调用：        状态未知
  最近请求：        #9
  快照：            rank 0：1.79 MiB / 16 MiB（11.17%）
  快照：            rank 1：1.79 MiB / 16 MiB（11.17%）
  元素级统计：      本版未提供
  下一步：          dcat "query external.row14_int8_token_post"
JSON_FILE=D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-missing-rank.json
```

### samples/fixture-recovery-unproven.txt — SYNTHETIC_LAYOUT_ONLY: 将字节恢复证明改为缺失

```text
[FAIL] 恢复未证实  external.row14_int8_token_post
  恢复：            字节 未证实；金丝雀 一致
  审计：            恢复证明不完整；暂停新流量，保留审计原件
  rank 0 调用：     施加 656；改变 656；失败 0
  rank 1 调用：     施加 656；改变 656；失败 0
  合计调用：        施加 1,312；改变 1,312；失败 0
  下一步：          dcat "query external.row14_int8_token_post"
JSON_FILE=D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-recovery-unproven.json
```

### samples/fixture-snapshot-warning.txt — SYNTHETIC_LAYOUT_ONLY: 把rank0快照设为上限75%，warning为是

```text
[OK] 已开启  external.row14_int8_token_post
  会话：            owner worker-group-6dbf28a7...；代际 1
  请求来源：        业务 1；测量 8；金丝雀 2
  rank 0 调用：     施加 656；改变 656；失败 0
  rank 1 调用：     施加 656；改变 656；失败 0
  合计调用：        施加 1,312；改变 1,312；失败 0
  最近请求：        #9
  警告快照：        rank 0：12.00 MiB / 16 MiB（75.00%）；先 clean
  警告快照：        rank 1：1.79 MiB / 16 MiB（11.17%）；先 clean
  元素级统计：      本版未提供
  下一步：          dcat "clean external.row14_int8_token_post"
JSON_FILE=D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-snapshot-warning.json
```

### samples/fixture-refused.txt — SYNTHETIC_LAYOUT_ONLY

```text
[FAIL] 被拒绝  external.row14_int8_token_post
  原因：            当前配置不满足注入条件
  影响：            状态未知，暂停新流量
  错误码：          PRODUCT_ATTACHMENT_CONTRACT_REJECTED
  处理：            检查部署、许可和目标配置
  下一步：          dcat "query fault"
JSON_FILE=D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-refused.json
```

### samples/fixture-refused-no-write.txt — SYNTHETIC_LAYOUT_ONLY

```text
[FAIL] 被拒绝  external.row14_int8_token_post
  原因：            当前配置不满足注入条件
  影响：            未改动状态，服务可继续
  错误码：          PRODUCT_ATTACHMENT_CONTRACT_REJECTED
  处理：            检查部署、许可和目标配置
  下一步：          dcat "query fault"
JSON_FILE=D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-refused-no-write.json
```

### samples/real-service-missing.txt — REAL_ORIGINAL_FIELDS_ONLY

```text
[UNKNOWN] 状态未知  当前部署
  原因：            找不到故障控制服务
  影响：            状态未知，暂停新流量
  错误码：          SERVICE_INDEX_FILE_MISSING
  处理：            启动对应 profile 的服务后重试
  下一步：          dcat "query fault"
JSON_FILE=D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\real-service-missing.json
```

## 实施顺序

确认归类和样张后接入 r4，再运行 CPU 与 A2 验证。
