# r4 离线样张修订版（待确认）

样张总数 88，其中 4 份为标明来源的合成失败夹具。其余来自 r2/r3 原件或真实日志；这不是已安装的 r4 输出。JSON_FILE 指向原运行 JSON 路径；旧输出或夹具没有该路径时，指向本地生成的 JSON 副本。来源和 SHA 见 sample-index.json。

[规范](../cli-output-style.md) · [49 项说明表](descriptions.md) · [逐项统计事实](facts.json) · [来源与 SHA](sample-index.json) · [行号勘误](row-number-errata.md)

## 本轮修改

- 库行 18 为 18.api_half；方差两档归库行 30。原件路径不改名，样张按正确库行命名。
- 报告标明“原 4 题测量回答”，不与截图排序题混用；报告在 clean 后执行。
- 去掉重复口径和缺失值占位；保留状态未知和恢复未证实等必要结论。
- query 保留逐 rank 调用、合计、快照；元素级统计仍写“本版未提供”。
- 绝对路径保持完整，JSON_FILE 机器尾行可超 100 列，正文仍限 100 列。

## 样张

### samples/r3-row14-show.txt — REAL_ORIGINAL

```text
[OK] 可用  external.row14_int8_token_post  3.0 秒
  作用：            以逐 token 尺度对写入 K 缓存的值做 INT8 量化变换。 复用能力；KV 量化变体
  登记目标：        16 个；16 层（3–63，间隔 4）；库行 14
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
  合计调用：        施加 1,312；改变 1,312；失败 0（调用次数，非请求数）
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
  合计调用：        施加 1,312；改变 1,312；失败 0（调用次数，非请求数）
  下一步：          可继续服务
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103412-disable-0unphzde.json
```

### samples/r3-row14-measurement-report.txt — REAL_ORIGINAL

```text
[OK] 效果报告  external.row14_int8_token_post  15.0 秒
  ΔNLL / PPL 比值： -0.0801225 / 0.923003
  非有限 logits：   0 个
  测量题数：        4 题
  原 4 题测量回答： 无变化
  说明：            变化不等于退化
  证据：            measurement-control/0002.json
  证据 SHA256：     142cb865fe7c71ecab48401fa0443ae66488b1a4b6a243e56b792a8c2ae1580d
JSON_FILE=/home/dcat-q38-full-20261201/r3-text3-1796379723187166714/row-14-external_row14_int8_token_post/measurement-report.json
```

### samples/r3-row30-show.txt — REAL_ORIGINAL

```text
[OK] 可用  18.variance_under4  2.8 秒
  作用：            按方差偏小 4 倍对应的固定增益放大归一化输出。 现象代理
  登记目标：        161 个；64 层（0–63）；库行 30
  模块：            input_layernorm 64 · post_attention_layernorm 64 · self_attn.fused.k_norm 16
                    self_attn.fused.q_norm 16
  非层目标：        language_model.model.norm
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
  合计调用：        施加 18,354；改变 18,354；失败 0（调用次数，非请求数）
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
  合计调用：        施加 18,354；改变 18,354；失败 0（调用次数，非请求数）
  下一步：          可继续服务
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103730-disable-tb3k4p4g.json
```

### samples/r3-row30-measurement-report.txt — REAL_ORIGINAL

```text
[OK] 效果报告  18.variance_under4  14.6 秒
  ΔNLL / PPL 比值： 10.0419 / 22,970.1
  非有限 logits：   0 个
  测量题数：        4 题
  原 4 题测量回答： 有变化
  证据：            measurement-control/0003.json
  证据 SHA256：     c76a448e75b0ead48b2567d29761b5795c05531367f06df2162cbab58342669e
JSON_FILE=/home/dcat-q38-full-20261201/r3-text3-1796379723187166714/row-18-18_variance_under4/measurement-report.json
```

### samples/r3-row7-show.txt — REAL_ORIGINAL

```text
[OK] 可用  external.module_input_gain  2.8 秒
  作用：            改变投影模块输入幅值，观察下游量化与推理变化。 现象代理
  登记目标：        304 个；64 层（0–63）；库行 7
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
  合计调用：        施加 24,928；改变 24,928；失败 0（调用次数，非请求数）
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
  合计调用：        施加 24,928；改变 24,928；失败 0（调用次数，非请求数）
  下一步：          可继续服务
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103022-disable-2mwy_wf0.json
```

### samples/r3-row7-measurement-report.txt — REAL_ORIGINAL

```text
[OK] 效果报告  external.module_input_gain  14.5 秒
  ΔNLL / PPL 比值： 0.0286242 / 1.02904
  非有限 logits：   0 个
  测量题数：        4 题
  原 4 题测量回答： 有变化
  证据：            measurement-control/0001.json
  证据 SHA256：     bddb7acd5ed7706e3e8cc3d8975f4c851616b5c992259721c59c40a701e719fd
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
  合计调用：        施加 1,312；改变 1,312；失败 0（调用次数，非请求数）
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
  合计调用：        施加 1,312；改变 1,312；失败 0（调用次数，非请求数）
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
  原因：            PRODUCT_ATTACHMENT_CONTRACT_REJECTED
  影响：            状态改动和服务可用性待核对
  处理：            保留原件；核对服务状态和审计，勿自动重试注入
  下一步：          dcat "query fault"
JSON_FILE=D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\fixture-refused.json
```

### samples/real-service-missing.txt — REAL_ORIGINAL_FIELDS_ONLY

```text
[UNKNOWN] 状态未知  当前部署
  原因：            SERVICE_INDEX_FILE_MISSING
  影响：            状态改动和服务可用性待核对
  处理：            保留原件；核对服务状态和审计，勿自动重试注入
  下一步：          dcat "query fault"
JSON_FILE=D:\DemonCATPFI\worktrees\fault28-native-fa-publish\demoncatpfi\.publish\blue-p5-b1-r3-20261204\docs\cli-output-preview-20261204\records\real-service-missing.json
```

## 验证边界

原件回放只验证显示字段与版式，不代表产品渲染层已接入，也不替代未来A2验证。实机窗口待样张批准后启动。旧包、黄区LATEST和截图冻结文件未改。
