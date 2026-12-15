"""Per-deployment evidence for PLAN v1.8. This report cannot grant qualification."""
from collections import Counter
from source_review21 import group_identity,validate_routes
from datetime import datetime,timezone,timedelta
from q4_preflight19 import O,sha,read,check
from q4_compare19 import pack

ROOT=O/'service20'
MODELS={'q4':'Qwen4','v41':'DeepSeek V4.1'}
TZ=timezone(timedelta(hours=8))


def clock(t):
    return datetime.fromtimestamp(t,TZ).strftime('%H:%M:%S')


def summary(model,rev,build):
    window=read(ROOT/(rev+'-review.json'))
    identity=group_identity(window)
    validate_routes(window,identity)
    check(window['build']['sha256']==build and window['device']['result']=='FINISHED' and
          window['guard_ended'] and window['no_process_after']==[2,5] and
          window['release']['removed'] and window['release']['exit']==0,'CLOSE')
    check(window['stream']['done'] and not window['stream']['inflight'] and window['listener']['socket_only']
          and window['listener']['business_status']==404 and not window['listener']['measure'],'NATIVE')
    metrics=read(O/('active41-'+model+'.json'))
    matrix=read(ROOT/(model+'-41.json'))['rows']
    check([x['row'] for x in matrix]==list(range(1,42)),'MATRIX')
    expected={p['public']:p for x in matrix for p in x['product']}
    batches={}
    validated=window['validated']
    for item in validated:
        name=item['public']
        check(item['native_serve'] and not item.get('measured_native') and
              item['audit'] and item['recovered'] and not item['real_elf'],'NATIVE_RECORD')
        record=expected[name]
        scope=(record['multi_sample'] if model=='v41' and window['profiles'][0]['capacity']>1 else record)
        check(item['semantic']==record['contract']['semantic_version'] and item['row']==record['contract']['row'],'VERSION')
        group=batches.setdefault(name,dict(row=item['row'],version=item['semantic'],public=name,
                        role=item['site'],consumer=item['consumer'],evidence=[],measurement_available=scope['reuse'],
                        mechanism=scope['mechanism']['level'] if scope['reuse'] else '待关联专项测量'))
        group['evidence'].append(dict(route=item['mode'],passed=item['passed'],changed_text=item['changed_text'],
                  changed_tokens=item['changed_tokens'],recovery=item['recovery_result'],
                  recovered_token_difference=item['off_token_difference'],ranks=[r['rank'] for r in item['ranks']]))
    for group in batches.values():
        group['passed']=sorted(v['route'] for v in group['evidence'] if v['passed'])
    check(set(batches)|set(window.get('closed',{}))==set(expected),'ACCOUNTING')
    stamp=window['window']
    dev=metrics['metric_counts']
    check(sum(metrics['mechanism_counts'].values())==41 and
          sum(bool(r['development_injection']) for r in matrix)==dev['injected'] and
          sum(bool(r['development_recovery']) for r in matrix)==dev['recovered'],'HISTORY')
    return dict(model=model,group=identity,review21=read(ROOT/(model+'-41.json'))['source_review21'],
                profile=window['profiles'][0],start=clock(stamp['started']),finish=clock(stamp['finished']),
                free_gib=[round(stamp[k]/2**30,2) for k in ('free','free_after')],
                installed=window['installed'],windows=rev,image=window['device']['image'],archive=window['archive'],
                model_identity=window['model'],records=list(batches.values()),closed=window.get('closed',{}),
                row_counts={k:len({v['row'] for v in batches.values() if k in v['passed']}) for k in ('dcat','cfe')},
                total_checks=len(validated),verified=sum(v['passed'] for v in validated),
                token_drift=sum(v['off_token_difference'] for v in validated),
                cleanup_warning=window['cleanup_warning'],historical=dev,qualification_granted=False)


def main():
    install=read(ROOT/'install-dev3.json')
    check(install['dependencies']['inventory_sha256']==sha((ROOT/'modules.tsv').read_bytes())
          and install['sha256']==read(ROOT/'catalogue.json')['build'],'BUILD')
    data=[summary('q4','n2',install['sha256']),summary('v41','vn2',install['sha256'])]
    if (ROOT/'vm1-review.json').exists() and read(ROOT/'vm1-review.json').get('device',{}).get('result')=='FINISHED':
        data.append(summary('v41','vm1',install['sha256']))
    result=dict(artifact=install['sha256'],deployments=data,qualification_granted=False,site_elf_tested=False)
    lines=['# 量化投影首批验收记录 · 2026-12-15','',
           '实际安装 '+install['wheel']+'，SHA256 为 `'+install['sha256']+'`。'
           '记录蓝区原生服务，控制命令使用安装后的 dcat 与 CFE 模板。真实 ELF、A3 硬件与跨机控制留待现场。','',
           '|蓝区配置|时间（北京时间）|dcat 行 / 变体|CFE 行 / 变体|含重开检查通过|清理后 token 差异|',
           '|---|---|---|---|---|---|']
    for d in data:
        sizes=[str(d['row_counts'][k])+' / '+str(sum(k in r['passed'] for r in d['records'])) for k in ('dcat','cfe')]
        lines.append('|['+MODELS[d['model']]+' 容量 '+str(d['profile']['capacity'])+']('+d['windows']+
                     '-review.json)|'+d['start']+'–'+d['finish']+'|'+'|'.join(sizes)+
                     '|'+str(d['verified'])+' / '+str(d['total_checks'])+'|'+str(d['token_drift'])+'|')
    lines+=['','Qwen4 为真实权重 TP2，保留异步调度及本地前缀缓存。V4.1 为量化小样 TP2/EP2，'
            '前缀缓存与异步关闭。禁用分词器，聊天项不适用。容量 1 拒绝共享尺度，仅限该部署。'
            '分片、镜像、Worker 实际加载文件、阶段原件 SHA 和资源证据见各窗链接及 [逐项表](batch1.json)。','',
            '## 原生服务的效果与恢复','']
    for d in data:
        modes={k:sorted(r['row'] for r in d['records'] if any(e['route']==k and e['changed_text']
               for e in r['evidence'])) for k in ('dcat','cfe','reopen')}
        labels='，'.join(k+' '+('、'.join(map(str,rows)) or '无') for k,rows in modes.items())
        grades=Counter(r['mechanism'] for r in d['records'])
        lines.append('- '+MODELS[d['model']]+' 容量 '+str(d['profile']['capacity'])+'。文本变化行按命令分别为 '+
                     labels+'。对应专项证据按变体统计为 '+'，'.join(k+' '+str(v) for k,v in grades.items())+'。')
    lines+=['','第 10 行共享 INT8 与逐行放大后重编码分开验收。一次回答变化不能说明每次必变。'
            '恢复按对象和派生数据字节、解绑、租约、在途、前缀缓存和全新请求检查。'
            '原生窗口没有启用额外测量，不从 top-5 推断完整 logits 一致。','',
            '旧 CFE 第 21 行 [首错与状态复核](r6-drift.json) 保留 OFF_TOKEN_DRIFT。两 rank 原址字节与派生副本'
            '均恢复，清理后新请求与前六轮一致。原生重验分别通过。第 10 行首窗和旧版仅传错尺度的首错保留为历史结案。','',
            '## [逐行源码复核](source-review21.md)','',
            '本表由逐项记录汇总。量化投影使用已测语义，其他行使用各自开发证据，未核实项保留。'
            '开发版本的四维结果不传给 dev1504。公共准入已变，正式 dcat 和 CFE 需按受影响项分别补测。','',
            '|模型|开发注入|一致|部分|代理|不足|开发恢复|',
            '|---|---|---|---|---|---|---|']
    for d in data[:2]:
        counts=d['review21']['counts']
        check(sum(counts.values())==41,'SOURCE_REVIEW')
        lines.append('|['+MODELS[d['model']]+']('+d['model']+'-41.md)|'+str(d['historical']['injected'])+'|'+
                     '|'.join(str(counts[k]) for k in ('原机理一致','部分机理一致','效果代理','证据不足'))+'|'+
                     str(d['historical']['recovered'])+'|')
    lines+=['','## 全库历史开发覆盖（保留旧判定，不代表本次复核）','',
            '|模型|验证注入 / 41|原机理|部分|代理|不足|回答变化|小样 token 变化|恢复|',
            '|---|---|---|---|---|---|---|---|---|']
    for d in data[:2]:
        dev=d['historical']
        columns=['injected','original','partial','proxy','insufficient','answer_changed','sample_token_changed','recovered']
        lines.append('|['+MODELS[d['model']]+'](../active41-'+d['model']+'.md)|'+'|'.join(str(dev[k]) for k in columns)+'|')
    lines+=['','以上覆盖为跨有效开发配置的行去重结果。历史开发包的 28 行和 25 行、全库开发覆盖、'
            '当前两个部署通过的变体分开计数。库行 25 保留，不开发替代机制。'
            '计算机理一致不代表复现历史芯片和软件缺陷。每个部署按自身资格单独审查。','']
    from join_admission21 import batch
    batch(result,lines)
    import join_contract22
    join_contract22.batch(result,lines)
    (ROOT/'batch1.json').write_bytes(pack(result))
    (ROOT/'batch1.md').write_bytes(('\n'.join(lines)).encode())


if __name__=='__main__':
    main()
