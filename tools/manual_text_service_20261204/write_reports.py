"""Prepare factual per-row report forms; no unperformed result is filled in."""
import hashlib,json
from pathlib import Path
from write_manual import ROOT,OUT,rows,cycle,QUESTIONS

environment=json.loads((ROOT/'.codex-tmp/b1-r2/manual-environment-20261204/environment.json').read_bytes())
dest=OUT/'reports';dest.mkdir(exist_ok=True)
(OUT/'environment.json').write_text(json.dumps(environment,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
versions=environment['software']['versions']
for row in rows:
    num=row['row']
    text=f'''# 第 {num} 行测试报告

状态：等待操作人员手动执行；下文命令不是已完成结果。

| 环境字段 | 值 |
|---|---|
| 服务器 | npu-dual（既有 SSH 配置；hostname=localhost.localdomain） |
| 芯片 / 物理卡 | Ascend910B4 / 2、5；板卡 IT22PDHA |
| 驱动 / 固件 | {environment['cards']['2']['driver']} / {environment['cards']['2']['firmware']} |
| 镜像 | {environment['image_digest']} |
| vLLM / vllm-ascend | {versions['vllm']} / {versions['vllm-ascend']} |
| torch / torch-npu | {versions['torch']} / {versions['torch-npu']} |
| CANN | 9.1.0 |
| 模型 | /home/models/Eco-Tech/Qwen3.8-27B-w8a8 |
| TP / 模式 | 2 / eager；prefix cache关闭；chunked prefill开启 |
| 服务参数 | max_model_len=8192；max_num_batched_tokens=8192；max_num_seqs=1；block_size=128 |
| 产品 | P5-B.1-r1；提交 115731cc790085eed480838eef9117f517109a3d |
| 产品 ZIP SHA256 | ad60f0ae93a563ac8e83294d10808dbd167a11dbb9caa63431508e65b0aec26c |
| 实现 SHA256 | be907447b2da08117b42d27e089276ee820a68f586b56f31298599654046b41a |
| dcat 前端 | 与现场 dcat 命令格式一致的模拟入口；唯一模拟部分 |
| 机制 | {row['mechanism']} |
| 展示 | {row['display']}；32-token研究请求，原4题数值测量独立记录 |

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
'''+cycle(row,QUESTIONS[0],'q1')
    assert '蓝区' not in text
    (dest/f'row{num}.md').write_text(text,encoding='utf8')
print('Prepared',len(rows),'report forms; no results fabricated')
