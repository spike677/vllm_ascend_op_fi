"""Fill the inference-report template using reviewed originals only."""
import argparse, collections, datetime, hashlib, json, re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r2-product-20261204'
GROUPS={'量化与精度':[2,3,9,10,11,31,37],'激活与权重扰动':[7,12,21],'归一化':[18,30],
        '注意力与位置编码':[6,26,28,35],'MatMul':[19,20,23,39],'视觉计算':[16,17,32],
        '索引与视图别名':[15,22,27],'KV 计算与存储':[14,40,41],'采样':[24],'通信':[38]}
def load(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(entries,output):
    from dcatpfi_effect.cli import render
    typical=[r for r in load(ROOT/'releases/yellow-handoff/p5-b1/demo/typical-rows.json')['rows'] if r.get('mechanism')]
    source=(DOC/'inference-report-draft.md').read_text(encoding='utf8')
    pre=source.split('## 2.1')[0]
    pre=re.sub(r'本报告环境统称.*?\n\n','本报告环境统称“测试验收环境”。仅使用本次最终测量 wheel 的实机原件填写，未完成项保留未验证。截图尚未开始。\n\n',pre,count=1)
    pre=pre.replace('（B.1-r2 草稿）','（B.1-r2 实测记录）')
    pre=pre.replace('工具：r2 候选安装包','工具：B.1-r2 被测安装包').replace('源码、wheel、Native、登记及报告原件 SHA 在冻结前填入，当前不宣称已经发布。','具体制品 SHA 见下表；发行标签和提交以最终交付索引为准。')
    candidate=load(ROOT/'experiments/q38_a2_full_20261201/evidence/b1-r2-batchfixed/candidate-manifest.json')
    optional=load(ROOT/'.codex-tmp/r2opt2/build.json')
    identity=['| 制品 | 实际 SHA / 提交 |','|---|---|',f'| 三个产品 wheel 源码 | `{candidate["source_commit"]}` |',f'| 可选测量包源码 | `{optional["source_commit"]}` |']
    identity += ['| '+r['path']+' | `'+r['sha256']+'` |' for r in candidate['files'] if r['path'].startswith('wheels/')]
    identity += ['| '+n+' | `'+v+'` |' for n,v in optional['wheels'].items()]
    for p in sorted((ROOT/'releases/blue-q38-a2-v1-p5-b1-20261203/native').glob('*.so')):identity.append('| '+p.name+' | `'+sha(p)+'` |')
    pre=pre.replace('## 1.3 环境与流程','\n'.join(identity)+'\n\n## 1.3 环境与流程')
    pre=pre.replace('| 内核 |','| BIOS | 6.58（dmidecode 原件） |\n| 内存规格 | 实际已安装 DIMM 为 32 GB DDR4、2933 MT/s；槽位与数量见 dmidecode 原件 |\n| 内核 |')
    software=load(DOC/'environment/software-version-supplement.json')
    firmware=software['files']['/usr/local/Ascend/firmware/version.info']['text']
    fw=re.search(r'^Version=(.+)$',firmware,re.M)[1]
    pre=pre.replace('| 驱动 |','| 固件 | '+fw+'（version.info 实测） |\n| 驱动 |')
    pre+='\n补充说明：测试参与人员的工号、散热方式和独立管理节点参数未提供或未观测，未推测填写。网卡与管理接口详见 `environment/interfaces.stdout`；本次使用单节点本地回环控制，不验证跨节点业务网络。\n\n'
    cases={};failures={};identities=set();sources=[];times=[]
    for review_path,root_path,logs_path in entries:
        review=load(review_path);assert review['status'] in ('PASSED','FAILED_ORIGINALS_PRESERVED');identities.add(review['optional_wheel_sha256'])
        root=Path(root_path);logs=load(logs_path) if Path(logs_path).exists() else None
        if review['status']=='PASSED':assert logs and logs['status']=='CHECKED_OWN_CONTAINER_LOGS'
        window=load(root/'summary.json');times.append((window['started_utc'],window['ended_utc']))
        sources.append(dict(review=review_path,review_sha256=sha(review_path),originals_root=root_path,logs=logs_path,logs_sha256=sha(logs_path) if logs else None))
        if review['status']!='PASSED':
            for item in window['job']['demos']:failures[item['row'],item['mechanism']]=(review,root)
        for item in review['rows']:
            if item['row']==0:continue
            key=item['row'],item['mechanism'];directory=root/('row-'+str(key[0])+'-'+key[1].replace('.','_'))
            assert directory.is_dir()
            cases[key]=(item,directory,logs,Path(review_path).name)
    assert len(identities)==1,'FINAL_EFFECT_IDENTITY_REQUIRED'
    chunks=[];counts={g:collections.Counter() for g in GROUPS};index=[]
    for row in typical:
        n,name=row['row'],row['mechanism'];key=n,name
        old=re.search(r'### R'+str(n).zfill(2)+r' / .*?(?=\n### R|\n## 2.2)',source,re.S)[0]
        fields=old.split('\n1. 【故障模式】')[0]
        result='未验证（待负责人手动实跑）';details='\n'.join([
            f'1. 【故障模式】`dcat "show {name}"`；本轮最终原件待审查。',
            f'2. 【注入命令】`dcat "inject {name}"`；本轮最终原件待审查。',
            '3. 【npu-smi info 校验】待本轮注入时段的原件，未填写设备状态。',
            '4. 【NPU slog】待本轮日志区间审查，不预填无告警。',
            '5. 【DP log】不涉及。','6. 【BMC 告警】不涉及。',
            '7. 【业务影响记录】待基线、故障和健康回答及测量/恢复原件，不借用旧测量包结果。'])
        if key in cases:
            item,directory,logs,review_name=cases[key];summary=item.get('summary')
            nonfinite=summary and summary['nonfinite_count']>0
            changed=item['answer_changed'] or bool(summary and summary['text_changed'])
            numerical=bool(summary and (summary['delta_nll_mean'] not in (None,0) or summary['relative_l2']['maximum'] not in (None,0)))
            if nonfinite:result='业务连续，推理结果异常（非有限 logits）'
            elif numerical:result='业务连续，数值偏差（NLL/PPL 变化）'
            elif changed:result='业务连续，回答变化（是否答错需逐题审阅）'
            else:result='已注入并恢复；当前短回答未显示变化，效果待扩展观察'
            flags=[r for r in logs['inside_demonstration_intervals'] if r['mechanism']==name]
            device_text=(directory/'npu-smi.stdout').read_text(encoding='utf8')
            health=re.findall(r'^\|\s*(2|5)\s+910B4\s*\|\s*(\S+)',device_text,re.M)
            device_note='；'.join('卡 '+card+' Health='+value for card,value in health) if len(health)==2 else '设备状态须人工核对原件'
            logtext=f'本项时段内本容器 CANN 日志发现 {len(flags)} 条 WARNING/ERROR/FATAL；未解析时间戳 {len(logs["unparsed_timestamps"])} 条。完整告警原文见日志审查，不扩展为宿主全局 slog 或 BMC 结论。'
            details='\n'.join([
                f'1. 【故障模式】`dcat "show {name}"` 已执行，原件 SHA `{item["files"]["show.stdout"]}`；截图待负责人确认。',
                f'2. 【注入命令】`dcat "inject {name}"` 已执行，SHA `{item["files"]["inject.stdout"]}`。',
                f'3. 【npu-smi info 校验】{device_note}。注入期间原件 SHA `{item["npu_smi_sha256"]}`；不据此宣称数值计算正确或所有日志无告警。',
                '4. 【NPU slog】'+logtext,'5. 【DP log】不涉及。','6. 【BMC 告警】不涉及。',
                f'7. 【业务影响记录】回答、测量及恢复原件见 `{review_name}`；两 rank 审计归零、健康回答精确恢复。'])
            run=load(directory/'run.json');details+='\n\n本项实际 UTC 时间：'+run['started_utc']+' 至 '+run['ended_utc']+'。各步骤耗时保存在 run.json，耗时不作通过门禁。'
            for phase,title in [('baseline','基线回答'),('fault','故障回答'),('health','关闭后回答')]:
                answer=(directory/(phase+'.txt')).read_text(encoding='utf8')
                details+='\n\n'+title+'（原文）\n\n```text\n'+answer+'\n```'
            if summary:
                measured=load(directory/'measurement-report.json')['result']
                details+='\n\n同前缀、原四题的测量摘要：\n\n```text\n'+render(measured)+'\n```\n\nNLL 降低不称为退化；数值偏差与最终答错分别判断。'
            else:details+='\n\n本 profile 当前不支持 NLL/PPL 测量，不借用文本 profile 的指标。'
            if n in (6,10,38):
                special=next(w for w in load(DOC/'special-profiles-evidence.json')['windows'] if w['row']==n)
                details+='\n\n逐请求对齐（choice index，JSON 转义保留原文换行）：\n\n| index | 基线 | 故障 | 恢复 | 恢复精确 |\n|---|---|---|---|---|\n'
                for request in special['requests']:
                    cells=[json.dumps(request['answers'].get(phase),ensure_ascii=False).replace('|','\\|') for phase in ('baseline','fault','health')]
                    details+='| '+str(request['index'])+' | '+' | '.join(cells)+' | '+str(request['health_exact'])+' |\n'
                if n==10:
                    details+='\n实际调度、token SHA 与 choice index 关联见 special-profiles-evidence.json；不要求所有调度帧均为 B8。\n'
                    for rank in special['batch_proof']['ranks']:
                        details+='\nrank '+str(rank['rank'])+'：实际帧大小 '+str([len(f['request_ids']) for f in rank['unique_frames']])+'；去重帧计数 '+json.dumps(rank['unique_frame_counts'])+'；去重 changed_elements='+str(rank['unique_frame_changed_elements'])+'。逐请求参与计数另列，不能作为独立算子调用总数。\n'
                    details+='\n原宿主有界回包不保留逐轮完整金丝雀 schedule；本次保留真实 token 组、严格串行 B1/顺序门禁通过和 canary_exact 恢复证明，不虚构逐轮调度原件。\n'
                if n==6:details+='\n4608 个输入 token，tokenizer 原件、服务端 usage、实际位置阈值及逐 rank 恢复事件见 special-profiles-evidence.json。\n'
            entry=dict(row=n,mechanism=name,profile=row['profile'],classification=result,review=review_name,files=item['files'])
            if n in (7,14,18):
                original=next((ROOT/'.codex-tmp/b1-r2/r1-demo-replay/evidence').glob(f'owner-row{n}-*'))
                answer_proofs={}
                for phase in ('baseline','fault','health'):
                    old_answer=load(original/(phase+'.json'))['choices'][0]['text'].encode('utf8')
                    assert (directory/(phase+'.txt')).read_bytes()==old_answer,('R1_DEMO_ANSWER_DIFFERENT',n,phase)
                    answer_proofs[phase]=dict(r1_response_sha256=sha(original/(phase+'.json')),answer_sha256=hashlib.sha256(old_answer).hexdigest())
                entry.update(r1_answer_exact=True,r1_answers=answer_proofs)
                details+='\n\n三阶段演示回答也与 r1 原件逐字节一致；此项之外另有原四题 hidden/logits 与测量精确对照。\n'
            index.append(entry)
        elif key in failures:
            failed,root=failures[key];result='未通过（独立窗口原件已保留）'
            failed_dir=next(root.glob(f'row-{n}-*'),None)
            refusal=load(failed_dir/'inject.stdout') if failed_dir and (failed_dir/'inject.stdout').exists() else {}
            cause=refusal.get('error') or failed.get('window_error') or failed['error']
            details='\n'.join([
                f'1. 【故障模式】`dcat "show {name}"`，执行到哪一步以原件 run.json 为准。',
                f'2. 【注入命令】`dcat "inject {name}"`，不把计划命令当作执行成功。',
                '3. 【npu-smi info 校验】按已保存原件记录，不推测设备状态。',
                '4. 【NPU slog】该窗口失败，日志与控制回执保留，未作无告警结论。',
                '5. 【DP log】不涉及。','6. 【BMC 告警】不涉及。',
                '7. 【业务影响记录】本 profile 不提供 NLL/PPL 测量。失败原因：`'+str(cause).replace('`','')+'`。'])
            if failed_dir:
                for phase,title in [('baseline','基线回答'),('fault','故障回答'),('health','关闭后回答')]:
                    if (failed_dir/(phase+'.txt')).exists():details+='\n\n'+title+'（实际已取得的原文）\n\n```text\n'+(failed_dir/(phase+'.txt')).read_text(encoding='utf8')+'\n```'
                details+='\n\n未取得的后续阶段不补填；逐请求原件及拒绝详情见 `special-profiles-evidence.json`。'
            index.append(dict(row=n,mechanism=name,profile=row['profile'],classification=result,failed=True))
        fields=re.sub(r'\| 详细记录 \|.*?\|','| 详细记录 | 以下七项来自本次原件；截图未开始 |',fields)
        fields=re.sub(r'\| 测试结果 \|.*?\|','| 测试结果 | '+result+' |',fields)
        chunks.append(fields+'\n'+details+'\n')
        group=next(g for g,rows in GROUPS.items() if n in rows);counts[group][result]+=1
    table=['## 2.1 分类结果','', '| 类别 | 行数 | 实测分类（按逐行原件汇总） |','|---|---:|---|']
    for g,rows in GROUPS.items():table.append('| '+g+' | '+str(len(rows))+' | '+'；'.join(k+'：'+str(v) for k,v in counts[g].items())+' |')
    issues=source[source.index('## 2.2'):]
    issues=issues.replace('九项效果/clean/audit 待重测','九项效果/clean/audit 以最终测量 wheel 的本次原件为准')
    issues=issues.replace('按真实请求失败/非有限 logits 记录，不能伪造文本或 PPL。','首次测量因未使用的 API logprobs 含 NaN 而序列化失败，已保留失败原件；新测量包不请求 API logprobs，完整 Worker logits 与算法不变。最终表现按本次实测记录，不能伪造文本或 PPL。')
    issues+='\n- 一次完整的 `dcat "list fault"` 耗时超过 60 秒；这属于目录/能力查询开销，非故障效果。工具等待上限为 300 秒。\n- 按负责人最新决定，剩余文本项不继续自动运行，以手动截图时的实跑补齐报告；本版不宣称 31 行均完成本次实测。\n'
    if (DOC/'special-profiles-evidence.json').exists():
        for window in load(DOC/'special-profiles-evidence.json')['windows']:
            if window.get('status')!='PASSED':issues+='- 第 '+str(window['row'])+' 行独立窗口未通过或证据不完整：'+str(window.get('refusal',{}).get('error') or ', '.join(window['gaps']))+'。保留失败原件，不放宽检查。\n'
    tz=datetime.timezone(datetime.timedelta(hours=8))
    start=datetime.datetime.fromisoformat(min(t[0] for t in times)).astimezone(tz).isoformat()
    end=datetime.datetime.fromisoformat(max(t[1] for t in times)).astimezone(tz).isoformat()
    pre=pre.replace('日期：2026-12-04。','本次已审查窗口起止（北京时间）：'+start+' 至 '+end+'。')
    text=pre+'\n'.join(table)+'\n\n'+'\n'.join(chunks)+'\n'+issues
    assert '蓝区' not in text
    output=Path(output);output.write_text(text,encoding='utf8',newline='\n')
    output.with_suffix('.json').write_text(json.dumps(dict(optional_wheel_sha256=identities.pop(),sources=sources,rows=index,covered=len(index),expected=31,pending_manual=[r['row'] for r in typical if (r['row'],r['mechanism']) not in cases and (r['row'],r['mechanism']) not in failures]),ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(dict(covered=len(index),expected=31)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--entry',nargs=3,action='append',required=True);p.add_argument('--output',required=True);a=p.parse_args();build(a.entry,a.output)
