"""Write literal operator commands; never run inference or fault control."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/worker_core_v1/q38_a2_full_20261201/manual-screenshot-20261204'
BASE = '/home/dcat-q38-full-20261201'
SESSION = BASE + '/manual-text-20261204-session01'
HTTP = '/run/dcatpfi-b1/manual-text-20261204-session01/normal/inference.sock'
DCAT = '/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat'
EFFECT = '/opt/dcatpfi/venv312/bin/dcatpfi-effect'
rows = json.loads((ROOT / '.codex-tmp/b1-r2/text-service-candidate-v001/tool-overlay-review.json').read_bytes())['rows']
rows.sort(key=lambda r: ({7:0,14:1,18:2}.get(r['row'],3),r['row']))
QUESTIONS = [
 'Sort 3, 1, 2 in ascending order. Reply with only the numbers.',
 'Calculate 17 + 25. Reply with only the number.',
 'What is the capital of France? Reply with the city name only.',
]

def block(command): return '\n```bash\n' + command + '\n```\n'
def curl(prompt, row):
    if row in (28,35):
        prompt='Read these numbers: '+', '.join(str(x) for x in range(1,180))+'. '+prompt
    if row==41:
        prompt=('Explain step by step in at least 100 words how rain forms in clouds. Include evaporation, cooling, condensation and rainfall.'
                if prompt==QUESTIONS[0] else prompt+' Then explain your reasoning in at least 100 words.')
    data=dict(model='acceptance',prompt=prompt,temperature=.8 if row==24 else 0,seed=42,max_tokens=32,logprobs=5)
    return "curl --include --silent --show-error --max-time 600 --unix-socket " + HTTP + " -H 'Content-Type: application/json' --data '"+json.dumps(data,ensure_ascii=False,separators=(',',':'))+"' http://localhost/v1/completions"
def cycle(row,prompt,label):
    n=row['mechanism'];number=row['row'];output=SESSION+'/manual-results/row'+str(number)+'-'+label
    body=block('mkdir -p '+output)
    body+='查看能力。'+block(DCAT+' "show '+n+'"')
    body+='基线回答（未注入）。'+block(curl(prompt,number))
    body+='原 4 题测量基线。'+block(EFFECT+' baseline '+n+' --output '+output+'/baseline.json')
    body+='注入。'+block(DCAT+' "inject '+n+'"')
    body+='同题故障回答。'+block(curl(prompt,number))
    if number in (2,12,14,21,40):
        body+='持久区域先检查预算；出现警告、超限或请求错误时跳过 measure，直接执行下方 clean 和健康/审计。'+block(DCAT+' "query '+n+'"')
    body+='原 4 题测量；其采样设置独立于上面的 32-token 请求。'+block(EFFECT+' measure '+n+' --output '+output+'/fault.json')
    body+='查询原始计数。'+block(DCAT+' "query '+n+'"')
    body+='关闭并恢复。'+block(DCAT+' "clean '+n+'"')
    body+='同题健康回答。'+block(curl(prompt,number))
    body+='测量报告。'+block(EFFECT+' report '+n+' --output '+output+'/report.json')
    body+='资源审计。'+block('curl --silent --show-error --unix-socket '+HTTP+' http://localhost/audit')
    return body

OUT.mkdir(parents=True,exist_ok=True)
intro='''# 手动截图命令：文本部分

按 2026-12-04 最新决定：你手动执行和截图。本文件不使用 helpers、jq 或一键故障脚本。32-token 请求属于研究演示，正式 4-token 资格没有扩大。原 4 题 ΔNLL/PPL 与展示回答分开记录。回答变化不自动等于错误；负 ΔNLL 不称为退化。

**交付状态：启动候选正在实机核验，确认清单通过并停止检查服务后才可执行本文件。**

## 一次性登录和环境

在已配置 npu-dual 的本机 PowerShell 登录（本任务的 124 服务器连接；SSH 配置为 root@123.60.231.86:2125，不在文档中披露凭据）。
'''+block('ssh npu-dual')+block('export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8')+'''
## 文本服务：卡 2/5

B.1-r1 冻结产品：blue-q38-a2-v1-p5-b1-20261203-r1，发行提交 115731cc790085eed480838eef9117f517109a3d。产品 ZIP SHA256 ad60f0ae93a563ac8e83294d10808dbd167a11dbb9caa63431508e65b0aec26c。启动工具单独增加完整文本能力清单、Native 路径、同镜像 CANN 只读挂载及采样金丝雀配置；产品、Native 字节不变。

启动约 4–7 分钟（估计）。启动命令只运行服务，不执行任何 inject 或推理测试。目录预先准备；只执行一次，不要同时开第二个服务。
'''+block('nohup /root/miniconda3/bin/python -S '+BASE+'/manual-text-source-v002/experiments/q38_a2_full_20261201/b1_demo_controller.py '+SESSION+' > '+SESSION+'/controller.log 2>&1 &')+'''
查看启动日志（Ctrl-C 只退出 tail，不停服务）：
'''+block('tail -f '+SESSION+'/process.log')+'''
以下文件出现且 status 为 READY_FOR_OWNER_REAL_TERMINAL 才就绪；出现 FAILED 不继续。
'''+block('cat '+SESSION+'/evidence/owner-demo-ready.json')+block('source '+SESSION+'/evidence/row7.env')+block(DCAT+' "list fault"')+'''
服务应配置 25 个库行、23 个不同机制。15/27、28/35 分别共享能力，不重复登记。所有行的完整名单和操作在下面。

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
'''
for row in rows:
    no=row['row'];note='普通文本；回答及原4题测量'
    if no in (2,12,14,21,40):note='持久区域；每循环仅1条32-token故障请求，检查预算'
    if no==24:note='采样 temperature=0.8、seed=42；NLL不是采样命中证明'
    if no==41:note='32-token上限不保证decode次数；核对真实命中'
    intro+=f"| {no} | {row['mechanism']} | 文本 | {row['display']} | {note} |\n"
for row in rows:
    no=row['row'];intro+=f'\n## 第 {no} 行：{row["mechanism"]}\n'
    intro+=block('source '+SESSION+'/evidence/row'+str(no)+'.env')
    intro+=cycle(row,QUESTIONS[0],'q1')
    path=OUT/f'row{no}-optional.md'
    optional=f'# 第 {no} 行可选题（最多补两题）\n\n仅在主问题无变化且已 clean、健康和审计正常时执行。每题独立完整循环。\n'
    for i,prompt in enumerate(QUESTIONS[1:],2):optional+=f'\n## 第 {i} 题\n'+cycle(row,prompt,'q'+str(i))
    path.write_text(optional,encoding='utf-8')
    intro+=f'\n主问题无变化时，可选完整命令见 [row{no}-optional.md](row{no}-optional.md)。\n'
intro+='''
## 停服务并释放卡

只在本次注入已经 clean、健康正常、audit 两个 rank 均为零后执行正常结束信号：
'''+block('touch '+SESSION+'/evidence/owner-finish')+'''
等待 summary.json 出现（通常几十秒），必须 isolation_removed=true、exit_code=0：
'''+block('cat '+SESSION+'/summary.json')+block('docker inspect --format \'{{.State.Status}} {{.State.ExitCode}}\' dcat-q38-manual-text-20261204-session01')+'''
异常现场不要用这条命令冒充恢复成功；先联系我。正常结束不删除容器或原件。

## 验证范围

见同目录 preflight-review.json：记录实际启动、能力清单、每行 show、健康和 audit。本文故障循环没有为了截图再自动执行；7/14/18 的既有演示原件保留，其他命令不宣称已经在本手册窗口注入通过。

B8、8K、通信和 P5-B 视觉命令另行补充；特殊 profile 不提供 NLL/PPL 测量，不借用此文本服务。
'''
(OUT/'manual-commands.md').write_text(intro,encoding='utf-8')
print(OUT/'manual-commands.md')
