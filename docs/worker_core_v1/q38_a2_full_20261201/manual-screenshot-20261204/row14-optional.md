# 第 14 行可选题（最多补两题）

仅在主问题无变化且已 clean、健康和审计正常时执行。每题独立完整循环。

## 第 2 题

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q2
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.row14_int8_token_post"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Calculate 17 + 25. Reply with only the number.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.row14_int8_token_post --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q2/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.row14_int8_token_post"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Calculate 17 + 25. Reply with only the number.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
持久区域先检查预算；出现警告、超限或请求错误时跳过 measure，直接执行下方 clean 和健康/审计。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row14_int8_token_post"
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.row14_int8_token_post --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q2/fault.json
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
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Calculate 17 + 25. Reply with only the number.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.row14_int8_token_post --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q2/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

## 第 3 题

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q3
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show external.row14_int8_token_post"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"What is the capital of France? Reply with the city name only.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline external.row14_int8_token_post --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q3/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject external.row14_int8_token_post"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"What is the capital of France? Reply with the city name only.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
持久区域先检查预算；出现警告、超限或请求错误时跳过 measure，直接执行下方 clean 和健康/审计。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "query external.row14_int8_token_post"
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure external.row14_int8_token_post --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q3/fault.json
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
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"What is the capital of France? Reply with the city name only.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report external.row14_int8_token_post --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row14-q3/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```
