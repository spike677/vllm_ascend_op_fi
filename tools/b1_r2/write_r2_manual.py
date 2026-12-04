"""Generate r2 manual commands from the frozen typical rows; no service startup."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r2-product-20261204/manual'

def generate():
    rows=[r for r in json.loads((ROOT/'releases/yellow-handoff/p5-b1/demo/typical-rows.json').read_bytes())['rows'] if r.get('mechanism')]
    assert len(rows)==31
    DEST.mkdir(parents=True,exist_ok=True)
    base=(DEST.parent/'startup-and-operation.md').read_text(encoding='utf8')
    start=base.index('unset PYTHONPATH',base.index('## 2.'))
    end=base.index('\n```',start)
    command=base[start:end]
    for profile in sorted({r['profile'] for r in rows}):
        cmd=command
        if profile=='text_1024_batch8_tokens4':cmd=cmd.replace('--max-num-seqs 1','--max-num-seqs 8')
        if profile=='text_8192_tokens4':cmd=cmd.replace('vllm serve /model','export BLUE_ROW6_EVIDENCE=/row6-evidence\nvllm serve /model')
        if profile=='vision_deterministic_64_tokens4':
            cmd=cmd.replace('{"image":0,"video":0}','{"image":1,"video":0}')
            cmd+=' \\\n  --mm-processor-cache-gb 0 --mm-encoder-tp-mode weights \\\n  --mm-processor-kwargs \'{"min_pixels":4096,"max_pixels":16384}\''
        text=f'# {profile} 完整启动命令\n\n先完成上一级接入说明的安装、可信策略和容器挂载。只运行一个 profile，结束上一服务并确认审计归零后再切换。此命令不创建验收资格。\n\n```sh\n{cmd}\n```\n\n再按接入说明启动物理宿主 dcatpfi-host；配置的 profile 必须为 `{profile}`，mechanisms 必须取本 profile 的清单。宿主生成真实两 rank census 和 ready.json 后才能执行逐行命令。\n'
        (DEST/(profile+'.md')).write_text(text,encoding='utf8',newline='\n')
    for r in rows:
        row,name,profile=r['row'],r['mechanism'],r['profile']
        measured=profile in ('text_1024_tokens4','vision_deterministic_64_tokens4') and row!=24
        tokens=32 if row in (7,14,18) else 16 if profile=='text_1024_tokens16' else 4
        request=dict(model='acceptance',prompt='Describe the image briefly.' if profile.startswith('vision') else 'Sort 3, 1, 2 in ascending order. Reply with only the numbers.',temperature=.8 if row==24 else 0,seed=42,max_tokens=tokens)
        if profile=='text_1024_batch8_tokens4':
            from dcatpfi_effect.questions import manifest
            request['prompt']=[q['prompt'] for q in manifest('extension8')['questions']]
        special=row in (6,10,38)
        setup=f'cp /opt/dcatpfi-r2/release/demo/requests/row{row}.json "$OUT/request.json"' if special else "cat > \"$OUT/request.json\" <<'JSON'\n"+json.dumps(request,ensure_ascii=False,indent=2)+'\nJSON'
        api="curl --silent --show-error --unix-socket \"$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)\" \\\n  -H 'Content-Type: application/json' -H 'Accept: text/plain' \\\n  --data-binary @\"$OUT/request.json\" http://localhost/v1/completions"
        lines=[f'# 库行 {row}：{name}',f'profile：`{profile}`。候选演练命令；通过状态以 r2 证据清单为准。',
               '一次安装配置 PATH 后，不需要 source 逐行 env。下列 OUT 只指定原件保存位置，不参与 dcat 路由。',
               f'```sh\nOUT=/opt/dcatpfi-r2/evidence/manual-row{row}-$(date +%s)\nmkdir -p "$OUT"\n{setup}\nsha256sum "$OUT/request.json"\n```']
        def answer(phase):
            if not special:return api+' | tee "$OUT/'+phase+'.txt"'
            return api.replace('Accept: text/plain','Accept: application/json')+' --output "$OUT/'+phase+'.response.json"\n'+"jq -r '.choices | sort_by(.index) | .[].text' \"$OUT/"+phase+'.response.json" | tee "$OUT/'+phase+'.txt"'
        blocks=[('故障模式',f'dcat "show {name}"'),('基线回答',answer('baseline'))]
        if measured:blocks.append(('测量基线',f'dcatpfi-effect baseline {name} --output "$OUT/measurement-baseline.json"'))
        blocks += [('注入命令',f'dcat "inject {name}"'),('故障回答',answer('fault')),('设备状态','npu-smi info')]
        if measured:blocks.append(('测量故障',f'dcatpfi-effect measure {name} --output "$OUT/measurement-measure.json"'))
        blocks += [('查询',f'dcat "query {name}"'),('清除',f'dcat "clean {name}"'),('健康回答',answer('health'))]
        if measured:blocks.append(('NLL / PPL 七项摘要',f'dcatpfi-effect report {name} --output "$OUT/measurement-report.json"'))
        blocks.append(('最终审计',"curl --silent --show-error --fail --unix-socket \"$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)\" http://localhost/audit > \"$OUT/audit.json\"\njq '.ranks | map({rank,leases,owners,bindings,wrappers})' \"$OUT/audit.json\"\ncmp \"$OUT/baseline.txt\" \"$OUT/health.txt\""))
        for title,body in blocks:lines.append(f'**{title}**\n\n```sh\n{body}\n```')
        lines.append('截图：故障模式、inject、npu-smi、回答对比、'+('NLL/PPL、' if measured else '')+'clean 和审计。命令失败时保留原件，已注入的按标准 clean；恢复未证明时停止新流量，不继续下一行。')
        if not measured:lines.append('此项没有 NLL/PPL 测量；不以短文本或 4-token 测量冒充本 profile 的效果。采样项另核对采样证据。')
        if special:lines.append('本 profile 不提供 NLL/PPL 测量。三阶段保留同一次请求的 JSON 响应，终端只打印按 choice index 排序的回答；不发额外请求来补 JSON。请求文件与独立窗口原件逐字节相同，来源和 SHA 见特殊窗口审查。')
        if row==10:lines.append('request.json 的 prompt 数组一次提交八个请求。必须用各 rank 的实际 batch frame 证明八个请求同批，不能顺序请求八次替代；按 index 0–7 分别比较回答。query 八项计数的口径为请求参与实际批次调用，不能当成去重后的批次调用数。')
        if row==6:lines.append('启动容器前创建独立输出目录并以 rw 挂为 /row6-evidence，启动环境设置 BLUE_ROW6_EVIDENCE=/row6-evidence。这是现有取证开关，仅输出已有事件。request.json 含 4608 个 token id，不再重新分词；以响应 usage.prompt_tokens 核对服务端计数，以 row6-rank0/1.jsonl 核对 max_position、threshold=4096、selected_position_count、applied、changed_elements 和恢复 SHA。')
        if tokens==32:lines.append('32-token 回答属于沿用 r1 的研究演示；原 4 题测量每题 4 token，不扩大登记资格。')
        if row in (39,40):lines.append('非有限 logits 可能导致 HTTP/JSON 失败。按原始响应与真实消费者证据判定；不能把 HTTP 错误本身当成注入成功，不能将缺失数值填成 0。')
        (DEST/f'row{row}.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(dict(rows=len(rows),profiles=5,output=str(DEST))))

if __name__=='__main__':generate()
