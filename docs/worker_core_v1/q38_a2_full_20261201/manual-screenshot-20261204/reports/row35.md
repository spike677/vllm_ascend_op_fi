# 第 35 行测试报告

状态：等待操作人员手动执行；下文命令不是已完成结果。

| 环境字段 | 值 |
|---|---|
| 服务器 | npu-dual（既有 SSH 配置；hostname=localhost.localdomain） |
| 芯片 / 物理卡 | Ascend910B4 / 2、5；板卡 IT22PDHA |
| 驱动 / 固件 | 25.5.0.b060 / 7.8.0.5.201 |
| 镜像 | sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702 |
| vLLM / vllm-ascend | 0.26.0+empty / 0.26.0rc1 |
| torch / torch-npu | 2.10.0+cpu / 2.10.0.post4 |
| CANN | 9.1.0 |
| 模型 | /home/models/Eco-Tech/Qwen3.8-27B-w8a8 |
| TP / 模式 | 2 / eager；prefix cache关闭；chunked prefill开启 |
| 服务参数 | max_model_len=8192；max_num_batched_tokens=8192；max_num_seqs=1；block_size=128 |
| 产品 | P5-B.1-r1；提交 115731cc790085eed480838eef9117f517109a3d |
| 产品 ZIP SHA256 | ad60f0ae93a563ac8e83294d10808dbd167a11dbb9caa63431508e65b0aec26c |
| 实现 SHA256 | be907447b2da08117b42d27e089276ee820a68f586b56f31298599654046b41a |
| dcat 前端 | 与现场 dcat 命令格式一致的模拟入口；唯一模拟部分 |
| 机制 | 28.fia.query_partition_proxy |
| 展示 | NLL / PPL；32-token研究请求，原4题数值测量独立记录 |

模型制品及环境原件 SHA 见上级 environment.json。启动后还需记录本次 Worker pid、时间、socket 和实际环境核对结果。

## 本次结果（等待实测，不以历史值代填）

| 项目 | 本次结果 |
|---|---|
| 执行时间 / 原件目录 | 未执行 |
| 基线与故障回答是否变化 | 未执行 |
| 是否能判定错误或退化 | 未执行；文字变化不自动等于错误 |
| query 各rank计数 / changed_elements | 未执行 |
| ΔNLL / PPL比值 / 非有限值 | 未执行 |
| clean返回与退出码 | 未执行 |
| 健康回答与基线是否一致 | 未执行 |
| audit各rank资源 | 未执行 |
| 失败原因与采取的处理 | 未执行 |

## 逐条命令

先按 manual-commands.md 设置此行环境；命令原样输出，不使用过滤器。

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
