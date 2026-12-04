# 第 35 行可选题（最多补两题）

仅在主问题无变化且已 clean、健康和审计正常时执行。每题独立完整循环。

## 第 2 题

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q2
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 28.fia.query_partition_proxy"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. Calculate 17 + 25. Reply with only the number.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q2/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 28.fia.query_partition_proxy"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. Calculate 17 + 25. Reply with only the number.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q2/fault.json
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
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. Calculate 17 + 25. Reply with only the number.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q2/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```

## 第 3 题

```bash
mkdir -p /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q3
```
查看能力。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "show 28.fia.query_partition_proxy"
```
基线回答（未注入）。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. What is the capital of France? Reply with the city name only.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量基线。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect baseline 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q3/baseline.json
```
注入。
```bash
/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "inject 28.fia.query_partition_proxy"
```
同题故障回答。
```bash
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. What is the capital of France? Reply with the city name only.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
原 4 题测量；其采样设置独立于上面的 32-token 请求。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect measure 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q3/fault.json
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
curl --include --silent --show-error --max-time 600 --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Read these numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179. What is the capital of France? Reply with the city name only.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
```
测量报告。
```bash
/opt/dcatpfi/venv312/bin/dcatpfi-effect report 28.fia.query_partition_proxy --output /home/dcat-q38-full-20261201/manual-text-20261204-session01/manual-results/row35-q3/report.json
```
资源审计。
```bash
curl --silent --show-error --unix-socket /run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock http://localhost/audit
```
