# 手动截图命令：文本部分

按 2026-12-04 最新决定：你手动执行和截图。本文件不使用 helpers、jq 或一键故障脚本。32-token 请求属于研究演示，正式 4-token 资格没有扩大。原 4 题 ΔNLL/PPL 与展示回答分开记录。回答变化不自动等于错误；负 ΔNLL 不称为退化。

**交付状态：文本部分已就绪。23 个独立机制（25 个库行）全部通过真实服务的 list/show；检查服务已于北京时间 10:59 正常关闭并释放卡 2/5。session01 尚未启动，由你手动启动。**

## 一次性登录和环境

在已配置 npu-dual 的本机 PowerShell 登录（本任务的 124 服务器连接；SSH 配置为 root@123.60.231.86:2125，不在文档中披露凭据）。

```bash
ssh npu-dual
```

```bash
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8
```

## 文本服务：卡 2/5

B.1-r1 冻结产品：blue-q38-a2-v1-p5-b1-20261203-r1，发行提交 115731cc790085eed480838eef9117f517109a3d。产品 ZIP SHA256 ad60f0ae93a563ac8e83294d10808dbd167a11dbb9caa63431508e65b0aec26c。启动工具单独增加完整文本能力清单、Native 路径、同镜像 CANN 只读挂载及采样金丝雀配置；产品、Native 字节不变。

本次完整初始化约 7 分钟，建议预留 8–10 分钟。启动命令只运行服务，不执行任何 inject 或推理测试。目录预先准备；只执行一次，不要同时开第二个服务。

```bash
nohup /root/miniconda3/bin/python -S /home/dcat-q38-full-20261201/manual-text-source-v002/experiments/q38_a2_full_20261201/b1_demo_controller.py /home/dcat-q38-full-20261201/manual-text-20261204-session01 > /home/dcat-q38-full-20261201/manual-text-20261204-session01/controller.log 2>&1 &
```

查看启动日志（Ctrl-C 只退出 tail，不停服务）：

```bash
tail -f /home/dcat-q38-full-20261201/manual-text-20261204-session01/process.log
```

以下文件出现且 status 为 READY_FOR_OWNER_REAL_TERMINAL 才就绪；出现 FAILED 不继续。

```bash
cat /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/owner-demo-ready.json
```

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row7.env
```

```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "list fault"
```

服务已实测配置 25 个库行、23 个不同机制。实际产品 socket 见 [sockets.md](sockets.md)。15/27、28/35 分别共享能力，不重复登记。所有行的完整名单和操作在下面。

窗口从就绪起最多 55 分钟。**45 分钟后不再 inject**，完成当前 clean、健康请求和 audit 后停止。请联系我准备下一窗口，不要在临近截止时开启长测量。不要删除证据目录后强行复用 session01。

## 操作和失败规则

- 先按 7、14、18，再按表中顺序。每次只开启一个机制。
- 主问题看不出变化才考虑可选第 2、3 题。可选题必须在上一循环已 clean 且 audit 归零后开始；每题完整重复基线→注入→故障→clean→健康，不能把注入中的回答误标基线。最多三题，没有变化如实记录。
- inject 返回拒绝时停止该行，先 query、audit；没有成功绑定不盲目 clean。若已有本次成功绑定，则 clean 同一个名字。
- 请求返回错误或非有限值时保留原始错误，执行本行 query、clean、健康请求、audit；不继续堆积故障请求。第 40 行允许非有限 logits 异常，不伪造概率或 NLL。
- clean 失败、recovery_required=true、健康不恢复、audit 任一 rank 的 leases/owners/bindings/wrappers 不为 0：停止普通推理和后续 inject，保留服务现场并联系我；不要强写内存或清空证据。
- 返回码需现场检查时，下一条单独执行 `echo $?`，不将 dcat 输出通过过滤器。缺失测量或命令失败如实写报告。
- 持久类没有已验证的 32-token 总请求上限：本单保守限制每循环最多 **1 条 32-token 故障请求**，其余为工具原 4 题测量。每次看 query 的预算提示，达到 70% 或出现警告先 clean，不再 measure/请求。历史 4-token 容量不能当作 32-token 保证。第 40 行如首次请求失败立即 clean。
- row24 用 temperature=0.8、seed=42，保留实际采样输出和 query；NLL 测量不替代采样效果。row41 的 32 是生成上限，EOS 可能提前结束；只有 query 证明实际 decode 命中才记录成功，无命中如实记，不盲目扩大范围。

## 文本清单

| 库行 | 机制 | profile | 展示方式 | 注意 |
|---|---|---|---|---|
| 7 | external.module_input_gain | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 14 | external.row14_int8_token_post | 文本 | NLL / PPL | 持久区域；每循环仅1条32-token故障请求，检查预算 |
| 18 | 18.variance_under4 | 文本 | 推理异常与 NLL / PPL | 普通文本；回答及原4题测量 |
| 2 | external.row2_faulty_requant | 文本 | NLL / PPL | 持久区域；每循环仅1条32-token故障请求，检查预算 |
| 3 | 3.act_fn_output_mantissa3_round | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 9 | external.quant_result_saturation | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 11 | 11.faulty_requant_half | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 12 | external.row12_lm_head_weight | 文本 | NLL / PPL | 持久区域；每循环仅1条32-token故障请求，检查预算 |
| 15 | 15.alias_detach | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 19 | external.row19_bf16_reverse_splitk | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 20 | 20.buffer_substitute | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 21 | external.row21_param_perturb | 文本 | NLL / PPL | 持久区域；每循环仅1条32-token故障请求，检查预算 |
| 22 | 22.wrong_row | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 23 | 39.output_proxy | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 24 | external.row24_exponential_noise | 文本 | 采样变化 | 采样 temperature=0.8、seed=42；NLL不是采样命中证明 |
| 26 | 26.fia_destination | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 27 | 15.alias_detach | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 28 | 28.fia.query_partition_proxy | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 30 | 18.variance_over4 | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 31 | 31.scale_transfer_break | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 35 | 28.fia.query_partition_proxy | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 37 | external.row37_rounding_trunc | 文本 | NLL / PPL | 普通文本；回答及原4题测量 |
| 39 | 39.matmul_range | 文本 | 非有限值与回答变化 | 普通文本；回答及原4题测量 |
| 40 | external.row40_in_block | 文本 | 非有限值与回答变化 | 持久区域；每循环仅1条32-token故障请求，检查预算 |
| 41 | 41.tail_column | 文本 | NLL / PPL | 32-token上限不保证decode次数；核对真实命中 |

## 第 7 行：external.module_input_gain

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row7.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row7-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.module_input_gain"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.module_input_gain --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row7-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.module_input_gain"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.module_input_gain --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row7-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.module_input_gain"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean external.module_input_gain"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.module_input_gain --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row7-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row7-optional.md](row7-optional.md)。

## 第 14 行：external.row14_int8_token_post

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row14.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.row14_int8_token_post"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.row14_int8_token_post --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.row14_int8_token_post"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
持久区域先检查预算；出现警告、超限或请求错误时跳过 measure，直接执行下方 clean 和健康/审计。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row14_int8_token_post"
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.row14_int8_token_post --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row14_int8_token_post"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean external.row14_int8_token_post"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.row14_int8_token_post --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row14-optional.md](row14-optional.md)。

## 第 18 行：18.variance_under4

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row18.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row18-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 18.variance_under4"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 18.variance_under4 --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row18-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 18.variance_under4"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 18.variance_under4 --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row18-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 18.variance_under4"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 18.variance_under4"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 18.variance_under4 --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row18-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row18-optional.md](row18-optional.md)。

## 第 2 行：external.row2_faulty_requant

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row2.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row2-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.row2_faulty_requant"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.row2_faulty_requant --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row2-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.row2_faulty_requant"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
持久区域先检查预算；出现警告、超限或请求错误时跳过 measure，直接执行下方 clean 和健康/审计。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row2_faulty_requant"
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.row2_faulty_requant --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row2-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row2_faulty_requant"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean external.row2_faulty_requant"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.row2_faulty_requant --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row2-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row2-optional.md](row2-optional.md)。

## 第 3 行：3.act_fn_output_mantissa3_round

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row3.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row3-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 3.act_fn_output_mantissa3_round"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 3.act_fn_output_mantissa3_round --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row3-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 3.act_fn_output_mantissa3_round"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 3.act_fn_output_mantissa3_round --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row3-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 3.act_fn_output_mantissa3_round"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 3.act_fn_output_mantissa3_round"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 3.act_fn_output_mantissa3_round --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row3-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row3-optional.md](row3-optional.md)。

## 第 9 行：external.quant_result_saturation

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row9.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row9-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.quant_result_saturation"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.quant_result_saturation --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row9-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.quant_result_saturation"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.quant_result_saturation --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row9-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.quant_result_saturation"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean external.quant_result_saturation"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.quant_result_saturation --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row9-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row9-optional.md](row9-optional.md)。

## 第 11 行：11.faulty_requant_half

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row11.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row11-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 11.faulty_requant_half"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 11.faulty_requant_half --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row11-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 11.faulty_requant_half"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 11.faulty_requant_half --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row11-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 11.faulty_requant_half"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 11.faulty_requant_half"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 11.faulty_requant_half --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row11-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row11-optional.md](row11-optional.md)。

## 第 12 行：external.row12_lm_head_weight

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row12.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row12-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.row12_lm_head_weight"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.row12_lm_head_weight --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row12-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.row12_lm_head_weight"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
持久区域先检查预算；出现警告、超限或请求错误时跳过 measure，直接执行下方 clean 和健康/审计。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row12_lm_head_weight"
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.row12_lm_head_weight --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row12-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row12_lm_head_weight"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean external.row12_lm_head_weight"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.row12_lm_head_weight --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row12-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row12-optional.md](row12-optional.md)。

## 第 15 行：15.alias_detach

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row15.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row15-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 15.alias_detach"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 15.alias_detach --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row15-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 15.alias_detach"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 15.alias_detach --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row15-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 15.alias_detach"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 15.alias_detach"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 15.alias_detach --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row15-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row15-optional.md](row15-optional.md)。

## 第 19 行：external.row19_bf16_reverse_splitk

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row19.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row19-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.row19_bf16_reverse_splitk"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.row19_bf16_reverse_splitk --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row19-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.row19_bf16_reverse_splitk"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.row19_bf16_reverse_splitk --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row19-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row19_bf16_reverse_splitk"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean external.row19_bf16_reverse_splitk"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.row19_bf16_reverse_splitk --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row19-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row19-optional.md](row19-optional.md)。

## 第 20 行：20.buffer_substitute

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row20.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row20-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 20.buffer_substitute"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 20.buffer_substitute --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row20-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 20.buffer_substitute"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 20.buffer_substitute --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row20-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 20.buffer_substitute"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 20.buffer_substitute"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 20.buffer_substitute --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row20-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row20-optional.md](row20-optional.md)。

## 第 21 行：external.row21_param_perturb

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row21.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row21-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.row21_param_perturb"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.row21_param_perturb --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row21-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.row21_param_perturb"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
持久区域先检查预算；出现警告、超限或请求错误时跳过 measure，直接执行下方 clean 和健康/审计。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row21_param_perturb"
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.row21_param_perturb --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row21-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row21_param_perturb"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean external.row21_param_perturb"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.row21_param_perturb --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row21-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row21-optional.md](row21-optional.md)。

## 第 22 行：22.wrong_row

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row22.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row22-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 22.wrong_row"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 22.wrong_row --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row22-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 22.wrong_row"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 22.wrong_row --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row22-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 22.wrong_row"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 22.wrong_row"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 22.wrong_row --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row22-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row22-optional.md](row22-optional.md)。

## 第 23 行：39.output_proxy

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row23.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row23-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 39.output_proxy"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 39.output_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row23-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 39.output_proxy"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 39.output_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row23-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 39.output_proxy"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 39.output_proxy"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 39.output_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row23-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row23-optional.md](row23-optional.md)。

## 第 24 行：external.row24_exponential_noise

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row24.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row24-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.row24_exponential_noise"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0.8,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.row24_exponential_noise --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row24-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.row24_exponential_noise"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0.8,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.row24_exponential_noise --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row24-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row24_exponential_noise"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean external.row24_exponential_noise"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0.8,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.row24_exponential_noise --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row24-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row24-optional.md](row24-optional.md)。

## 第 26 行：26.fia_destination

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row26.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row26-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 26.fia_destination"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 26.fia_destination --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row26-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 26.fia_destination"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 26.fia_destination --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row26-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 26.fia_destination"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 26.fia_destination"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 26.fia_destination --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row26-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row26-optional.md](row26-optional.md)。

## 第 27 行：15.alias_detach

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row27.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row27-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 15.alias_detach"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 15.alias_detach --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row27-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 15.alias_detach"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 15.alias_detach --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row27-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 15.alias_detach"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 15.alias_detach"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 15.alias_detach --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row27-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row27-optional.md](row27-optional.md)。

## 第 28 行：28.fia.query_partition_proxy

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row28.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row28-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 28.fia.query_partition_proxy"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row28-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 28.fia.query_partition_proxy"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row28-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 28.fia.query_partition_proxy"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 28.fia.query_partition_proxy"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row28-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row28-optional.md](row28-optional.md)。

## 第 30 行：18.variance_over4

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row30.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row30-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 18.variance_over4"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 18.variance_over4 --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row30-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 18.variance_over4"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 18.variance_over4 --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row30-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 18.variance_over4"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 18.variance_over4"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 18.variance_over4 --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row30-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row30-optional.md](row30-optional.md)。

## 第 31 行：31.scale_transfer_break

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row31.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row31-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 31.scale_transfer_break"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 31.scale_transfer_break --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row31-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 31.scale_transfer_break"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 31.scale_transfer_break --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row31-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 31.scale_transfer_break"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 31.scale_transfer_break"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 31.scale_transfer_break --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row31-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row31-optional.md](row31-optional.md)。

## 第 35 行：28.fia.query_partition_proxy

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row35.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 28.fia.query_partition_proxy"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 28.fia.query_partition_proxy"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 28.fia.query_partition_proxy"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 28.fia.query_partition_proxy"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row35-optional.md](row35-optional.md)。

## 第 37 行：external.row37_rounding_trunc

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row37.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row37-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.row37_rounding_trunc"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.row37_rounding_trunc --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row37-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.row37_rounding_trunc"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.row37_rounding_trunc --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row37-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row37_rounding_trunc"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean external.row37_rounding_trunc"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.row37_rounding_trunc --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row37-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row37-optional.md](row37-optional.md)。

## 第 39 行：39.matmul_range

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row39.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row39-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 39.matmul_range"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 39.matmul_range --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row39-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 39.matmul_range"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 39.matmul_range --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row39-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 39.matmul_range"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 39.matmul_range"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 39.matmul_range --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row39-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row39-optional.md](row39-optional.md)。

## 第 40 行：external.row40_in_block

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row40.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row40-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.row40_in_block"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.row40_in_block --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row40-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.row40_in_block"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
持久区域先检查预算；出现警告、超限或请求错误时跳过 measure，直接执行下方 clean 和健康/审计。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row40_in_block"
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.row40_in_block --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row40-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row40_in_block"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean external.row40_in_block"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.row40_in_block --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row40-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row40-optional.md](row40-optional.md)。

## 第 41 行：41.tail_column

```bash
source /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/row41.env
```

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row41-q1
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 41.tail_column"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Explain step by step in at least 100 words how rain forms in clouds. Include evaporation, cooling, condensation and rainfall.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 41.tail_column --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row41-q1/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 41.tail_column"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Explain step by step in at least 100 words how rain forms in clouds. Include evaporation, cooling, condensation and rainfall.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 41.tail_column --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row41-q1/fault.json
```
查询原始计数。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query 41.tail_column"
```
关闭并恢复。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "clean 41.tail_column"
```
同题健康回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Explain step by step in at least 100 words how rain forms in clouds. Include evaporation, cooling, condensation and rainfall.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 41.tail_column --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row41-q1/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

主问题无变化时，可选完整命令见 [row41-optional.md](row41-optional.md)。

## 停服务并释放卡

只在本次注入已经 clean、健康正常、audit 两个 rank 均为零后执行正常结束信号：

```bash
touch /home/dcat-q38-full-20261201/manual-text-20261204-session01/evidence/owner-finish
```

等待 summary.json 出现（通常几十秒），必须 isolation_removed=true、exit_code=0：

```bash
cat /home/dcat-q38-full-20261201/manual-text-20261204-session01/summary.json
```

```bash
docker inspect --format '{{.State.Status}} {{.State.ExitCode}}' dcat-q38-manual-text-20261204-session01
```

异常现场不要用这条命令冒充恢复成功；先联系我。正常结束不删除容器或原件。

## 验证范围

见同目录 preflight-review.json：记录实际启动、能力清单、每行 show、健康和 audit。本文故障循环没有为了截图再自动执行；7/14/18 的既有演示原件保留，其他命令不宣称已经在本手册窗口注入通过。

B8、8K、通信和 P5-B 视觉命令另行补充；特殊 profile 不提供 NLL/PPL 测量，不借用此文本服务。

已在服务器检查本文及附录/报告的 1255 个命令块语法和 300 个请求 JSON；23 个机制各执行了 list/show（共46条），25个行环境文件存在。故障 curl、inject、measure 不在此无注入预检中执行。7/14/18 已有前述 r1 演示证据，其余行待你的本次实跑。
