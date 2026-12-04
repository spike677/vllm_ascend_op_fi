"""Offline design mockups only: no product imports, RPC, service, or injection.

Run from repository root. All source records stay immutable. This preview is not
the approved production renderer; sample approval precedes product integration.
"""
import collections
import copy
import hashlib
import json
import math
import re
import statistics
import tarfile
import unicodedata
from pathlib import Path
from description_data import WORDS, INTERNAL_KINDS

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
R3 = ROOT / 'releases/blue-q38-a2-v1-p5-b1-20261204-r3'
R2 = ROOT / 'releases/blue-q38-a2-v1-p5-b1-20261204-r2'

def read(p): return json.loads(Path(p).read_bytes())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(value, encoding='utf8', newline='\n')
def store(p, value): write(p, json.dumps(value, ensure_ascii=False, indent=2)+'\n')
def width(s): return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in s)
def clip(s, n):
    s = spaced(re.sub(r'[\x00-\x1f\x7f]', ' ', str(s)))
    if width(s) <= n: return s
    out = ''
    for c in s:
        if width(out+c) > n-3: break
        out += c
    return out+'...'
def spaced(s):
    s=re.sub(r'([\u4e00-\u9fff])([A-Za-z0-9])',r'\1 \2',str(s))
    return re.sub(r'([A-Za-z0-9])([\u4e00-\u9fff])',r'\1 \2',s)
def field(k, v):
    k=spaced(k)
    return ('  '+k+'：'+' '*max(0,16-width(k)) if k else ' '*20)+spaced(v)
def number(v): return f'{v:,}' if type(v) is int else '未提供'
def decimal(v): return f'{v:,.6g}' if type(v) in (int,float) else ''
def body(v): return v.get('result') or v.get('recovery') or v
def counters(c): return '施加 '+number(c.get('applied'))+'；改变 '+number(c.get('changed'))+'；失败 '+number(c.get('failed'))
def public_coverage(name, rows):
    return [dict(x) for x in rows if name != '28.fia.query_partition_proxy' or x['row'] == 35]

def coverage(v): return '、'.join(str(x['row']) for x in public_coverage(v.get('mechanism'), v.get('coverage',[]))) or '未提供'

ERRORS = {
 'PRODUCT_ATTACHMENT_CONTRACT_REJECTED': ('当前配置不满足注入条件', '检查部署、许可和目标配置'),
 'SERVICE_INDEX_FILE_MISSING': ('找不到故障控制服务', '启动对应 profile 的服务后重试'),
 'PROVIDER_UNAVAILABLE': ('注入能力未获准启用', '检查验收许可或正式登记'),
 'PRODUCT_PROFILE_UNKNOWN': ('部署配置不存在', '选择已配置的 profile'),
 'OWNER_MISMATCH': ('当前会话由其他 owner 持有', '由原 owner 完成关闭和恢复'),
 'PRODUCT_AUTOMATIC_WRAPPER_OWNER_CHANGED': ('包装所属会话已改变', '保留审计原件并恢复原会话'),
}

def report_values(record, summary):
    pairs=[];baseline=[]
    for worker in record.get('workers',[]):
        for phase in worker.get('phases',[]):
            for row in phase.get('logits',[]):
                stat=row.get('statistics',{})
                if phase.get('phase')=='baseline':
                    nf=row.get('nonfinite')
                    if isinstance(nf,dict) and all(type(nf.get(k)) is int for k in ('nan','posinf','neginf')):
                        baseline.append(sum(nf[k] for k in ('nan','posinf','neginf')))
                if (phase.get('phase')=='fault_tf' and phase.get('teacher_forcing') is True
                    and row.get('position',0)>0 and stat.get('same_prefix') is True
                    and all(type(stat.get(k)) in (int,float) and math.isfinite(stat[k]) for k in ('base_nll','fault_nll'))):
                    pairs.append((stat['base_nll'],stat['fault_nll']))
    a=b=pa=pb=None
    if pairs and len(pairs)==summary.get('forced_decode_positions') and summary.get('nll_reason') is None:
        delta=statistics.mean(y-x for x,y in pairs)
        if math.isclose(delta,summary.get('delta_nll_mean',math.inf),rel_tol=1e-12,abs_tol=1e-12):
            a,b=(statistics.mean(p[i] for p in pairs) for i in (0,1))
            try:pa,pb=math.exp(a),math.exp(b)
            except OverflowError:pa=pb=None
    return a,b,pa,pb,sum(baseline) if baseline else None

def targets(v):
    raw=v.get('resolved_targets')
    if not isinstance(raw,list):return dict(total=None,layers=[],groups={},outside=[],raw_count=None)
    layers=set();groups=collections.Counter();outside=[]
    for name in sorted(set(raw)):
        m=re.search(r'(?:^|\.)layers\.(\d+)\.(.+)',name)
        if m:layers.add(int(m[1]));groups[m[2]]+=1
        else:outside.append(name)
    return dict(total=len(set(raw)),layers=sorted(layers),groups=dict(sorted(groups.items(),key=lambda x:(-x[1],x[0]))),outside=outside,raw_count=len(raw))

def layer_span(ns):
    if not ns:return '未提供'
    if len(ns)==1:return str(ns[0])
    steps={b-a for a,b in zip(ns,ns[1:])}
    if len(steps)==1:
        step=steps.pop();return f'{ns[0]}–{ns[-1]}'+(f'，间隔 {step}' if step!=1 else '')
    return '、'.join(map(str,ns))

def range_text(r):
    if not r:return ''
    return '；'.join(t for k,t in [('max_context','上下文 '+number(r.get('max_context'))),('max_tokens','生成 '+number(r.get('max_tokens'))+' token'),('max_num_seqs',number(r.get('max_num_seqs'))+' 序列')] if k in r)

def total_state(s):
    rows=s.get('ranks',[]);cs=s.get('counts',{});total=cs.get('known_rank_total',{})
    complete=cs.get('complete') is True and bool(rows) and all(r.get('state')=='KNOWN' and all(type(r.get('counters',{}).get(k)) is int and r['counters'][k]>=0 for k in ('applied','changed','failed')) for r in rows)
    match=complete and all(sum(r['counters'][k] for r in rows)==total.get(k) for k in ('applied','changed','failed'))
    return match,total

def reason_text(s):
    failure=s.get('first_failure')
    if isinstance(failure,dict):return str(failure.get('code') or failure.get('error') or failure.get('reason') or '首个失败详情见原件')
    if failure:return str(failure)
    anomalies=s.get('anomalous_ranks') or []
    codes=sorted({str(code) for r in anomalies if isinstance(r,dict) for code in r.get('reasons',[])})
    return ' / '.join(codes) if codes else 'rank计数或合计缺失/不一致'

from compact_renderer import render

def decode_embedded(path):
    raw=Path(path).read_text(encoding='utf8');decoder=json.JSONDecoder();values=[]
    while raw:
        i=raw.find('{')
        if i<0:break
        try:v,n=decoder.raw_decode(raw[i:])
        except ValueError:raw=raw[i+1:];continue
        values.append(v);raw=raw[i+n:]
    return values[-1]

def main():
    entries=[];facts=[]
    from coverage_revision import main as revise_coverage
    revise_coverage()
    errors=['# 常见错误说明','','|错误码|原因|处理|','|---|---|---|']
    errors += ['|'+code+'|'+message+'|'+action+'|' for code,(message,action) in ERRORS.items()]
    errors += ['','回显仅显示中文原因与是否改动，错误码保留在 JSON。无写入且服务健康时显示“未改动，服务可继续”；已知写入时显示“已发生改动，恢复未证实”；其余为“改动状态未知”。后两者提示暂停新流量。']
    write(OUT/'error-codes.md','\n'.join(errors)+'\n')
    metadata=read(ROOT/'dcatpfi_tools/metadata.json')['mechanisms'];meta={m['mechanism']:m for m in metadata}
    names=[r['mechanism'] for r in read(ROOT/'docs/worker_core_v1/q38_a2_full_20261201/environment-applicability-49.json')['rows']]
    assert len(names)==49 and set(names)==set(WORDS),(len(names),set(names)^set(WORDS))
    typical={r['row']:r for r in read(OUT/'corrected-demo/typical-rows.json')['rows']}
    descriptions=[]
    for name in names:
        title,description,kind,limits=WORDS[name];m=meta[name];cov=public_coverage(name,m['coverage']);row=cov[0]['row'];demo=typical.get(row,{})
        descriptions.append(dict(mechanism=name,title=title,description=description,location=m['semantic_role'],coverage=cov,kind=kind,limits=limits,
            internal_kind=INTERNAL_KINDS[name],display='数值偏差，不产生 NaN/Inf' if name=='39.matmul_range' else demo.get('display','NLL/PPL 与回答对比'),display_basis='库行典型方案',
            original={k:m[k] for k in ('semantic_role','transform','fidelity','coverage')},source_pointer='/mechanisms/'+str(metadata.index(m)),source_sha256=sha(ROOT/'dcatpfi_tools/metadata.json')))
    store(OUT/'descriptions.json',dict(status='REVIEW_DRAFT_NOT_PRODUCT_METADATA',rows=descriptions))
    store(OUT/'classification-counts.json',dict(collections.Counter(d['kind'] for d in descriptions)))
    md=['# 49 项覆盖性质归类（待确认）','','对外采用三类：原机理复现、机理模拟、现象代理。详细位置、适用边界和证据索引见 descriptions.json。第 28 行分母重复贡献未实现；query32 代理归第 35 行。','','|机制|库行|名称与作用|覆盖性质|效果展示|','|---|---|---|---|---|']
    for d in descriptions:md.append('|'+ '|'.join([d['mechanism'],'、'.join(str(x['row']) for x in d['coverage']),spaced(d['title']+'：'+d['description']),d['kind'],d['display']])+'|')
    write(OUT/'descriptions.md','\n'.join(md)+'\n')
    def sample(label,action,v,source,*,name=None,seconds=None,marker=None,context=None,kind='REAL_ORIGINAL',join=None):
        if not marker and action!='progress':
            record=OUT/'records'/(label+'.json');store(record,v);marker=str(record.resolve())
        before=json.dumps(v,sort_keys=True);text=render(action,v,name=name,seconds=seconds,marker=marker,context=context)
        assert before==json.dumps(v,sort_keys=True),'SOURCE_MUTATED'
        path=OUT/'samples'/(label+'.txt');write(path,text)
        if kind.startswith('SYNTHETIC') or kind=='REAL_ORIGINAL_FIELDS_ONLY':
            fp=OUT/'fixtures'/(label+'.json');store(fp,v);source=dict(source,fixture_path=fp.relative_to(OUT).as_posix(),fixture_sha256=sha(fp))
        entries.append(dict(sample=path.relative_to(OUT).as_posix(),action=action,kind=kind,source=source,join=join,render_args=dict(name=name,seconds=seconds,marker=marker,context=context),output_sha256=sha(path),line_count=len(text.splitlines()),
            max_body_columns=max([width(x) for x in text.splitlines() if not x.startswith(('JSON_FILE=','详情：'))]+[0]),machine_path_columns=max([width(x) for x in text.splitlines() if x.startswith(('JSON_FILE=','详情：'))]+[0])))
    def ref(p):return dict(path=Path(p).relative_to(ROOT).as_posix(),sha256=sha(p))
    l3path=ROOT/'releases/blue-q38-a2-v1-p5-b-20261203/yellow-review/l3.json'
    record=next(r for r in read(l3path)['records'] if r['mechanism']=='external.mlp_output_rows')
    mlp=dict(mechanism=record['mechanism'],applicability=record['applicability'],registration=record,
             coverage=meta[record['mechanism']]['coverage'],resolved_targets=record['resolved_targets'])
    sample('row7-mlp-show','show',mlp,dict(**ref(l3path),pointer='/records/mechanism=external.mlp_output_rows'),
           name=record['mechanism'],kind='REAL_ORIGINAL_FIELDS_ONLY',context={'model_label':'Qwen3.8-27B W8A8'})
    # Design fixtures show the requested MLP flow without borrowing input-gain results.
    mlp_state=dict(mechanism=record['mechanism'],enabled=True,environment_status='VERIFIED_ENVIRONMENT',
                   counts=dict(complete=True,known_rank_total=dict(applied=128,changed=128,failed=0)),
                   ranks=[dict(rank=i,state='KNOWN',counters=dict(applied=64,changed=64,failed=0)) for i in (0,1)])
    for action in ('inject','query','clean'):
        state=copy.deepcopy(mlp_state)
        fixture=dict(result=state,presentation=dict(request_counts=dict(business=1,measurement=0,canary=0)))
        ctx=dict(target_record={'resolved_targets':mlp['resolved_targets']},elapsed_basis='SAME_ENABLE_CYCLE_MONOTONIC',enabled_elapsed_seconds=192)
        if action=='clean':
            state['enabled']=False
            state['recovery']=dict(restored=True,bytes_restored=True,canary_exact=True,resources_zero=True)
            fixture['audit']=dict(ranks=[dict(rank=i,leases=0,owners=0,bindings=0,wrappers=0) for i in (0,1)])
        sample('fixture-row7-mlp-'+action,action,fixture,{'fixture':'MLP layout example; numbers are illustrative, not A2 results'},
               name=record['mechanism'],seconds=1.0 if action!='query' else None,context=ctx,kind='SYNTHETIC_LAYOUT_ONLY_MLP_FLOW')
    for d in sorted((R3/'evidence/window1').glob('row-*')):
        run=read(d/'run.json');name=run['mechanism'];row=30 if name in ('18.variance_under4','18.variance_over4') else run['row']
        for action in ['show','inject','query','clean','measurement-report']:
            v=read(d/(action+'.json'));timing=next((x['seconds'] for x in run['commands'] if x['label']==action),None)
            marker=next((x[10:] for x in (d/(action+'.stdout')).read_text(encoding='utf8').splitlines() if x.startswith('JSON_FILE=')),None)
            if action=='measurement-report':
                args=next(x['args'] for x in run['commands'] if x['label']==action)
                marker=args[args.index('--output')+1]
            ctx={'target_record':{'resolved_targets':read(d/'show.json').get('resolved_targets')},'target_source':ref(d/'show.json')} if action=='inject' else None
            sample(f'r3-row{row}-{action}','report' if action=='measurement-report' else action,v,ref(d/(action+'.json')),name=name,seconds=timing,marker=marker,join=ref(d/'run.json'),context=ctx)
        show=read(d/'show.json');query=read(d/'query.json');clean=read(d/'clean.json')
        facts.append(dict(row=row,original_artifact_row=run['row'],mechanism=name,targets=targets(show),ranks=query['result']['ranks'],total=query['result']['counts'],recent=query['result']['recent_requests'][-1],query_snapshot=query['result'].get('persistent_snapshot'),clean_snapshot=clean['recovery'].get('persistent_snapshot'),source=[ref(d/(n+'.json')) for n in ('show','query','clean')]))
    archive=R3/'evidence/window1/final-originals.tar.gz'
    with tarfile.open(archive) as t:
        listing=json.load(t.extractfile('reader-list.json'));ready=json.load(t.extractfile('service/ready.json'))
    sample('r3-list','list',listing,dict(**ref(archive),member='reader-list.json'),marker=next(x[10:] for x in (R3/'evidence/window1/duplicate-cfe-list.stdout').read_text(encoding='utf8').splitlines() if x.startswith('JSON_FILE=')))
    logs=(R3/'evidence/window1/host.log').read_text(encoding='utf8')
    ready_marker=logs.split('完整就绪原件：')[-1].strip()
    sample('r3-startup','startup',ready,dict(**ref(archive),member='service/ready.json'),marker=ready_marker,context=dict(api_ready='已就绪（host.log）',control_ready='已就绪（host.log）',profile=listing['deployment_profile'],log=logs.split('日志：')[-1].split('；')[0]),join=ref(R3/'evidence/window1/host.log'))
    d=R3/'evidence/window1/row-14-external_row14_int8_token_post';name='external.row14_int8_token_post'
    for verb in ('inject','clean'):
        sample('r3-'+verb+'-stderr','progress',dict(lines=(d/(verb+'.stderr')).read_text(encoding='utf8').splitlines()),ref(d/(verb+'.stderr')),kind='REAL_PROGRESS_LOG')
    controls=[('missing-rank','query',read(d/'query.json'),'删除rank1 counters并标UNKNOWN'),('recovery-unproven','clean',read(d/'clean.json'),'将字节恢复证明改为缺失'),('snapshot-warning','query',read(d/'query.json'),'把rank0快照设为上限75%，warning为是')]
    controls[0][2]['result']['ranks'][1]={'rank':1,'state':'UNKNOWN'};controls[0][2]['result']['counts']['complete']=False
    controls[1][2]['recovery']['recovery'].pop('bytes_restored')
    snap=controls[2][2]['result']['persistent_snapshot'];snap['ranks'][0]['bytes']=snap['limit_bytes']*3//4;snap['warning']=True
    for label,action,v,mutation in controls:
        sample('fixture-'+label,action,v,ref(d/('clean.json' if action=='clean' else 'query.json')),name=name,kind='SYNTHETIC_LAYOUT_ONLY: '+mutation)
    refusal=dict(exit_code=4,error='PRODUCT_ATTACHMENT_CONTRACT_REJECTED')
    sample('fixture-refused','inject',refusal,{'fixture':'exit4 layout only; not live evidence'},name=name,kind='SYNTHETIC_LAYOUT_ONLY')
    sample('fixture-refused-no-write','inject',dict(refusal,state_unchanged=True,service_healthy=True),
           {'fixture':'explicit no-write and health proof layout only'},name=name,kind='SYNTHETIC_LAYOUT_ONLY')
    missing=read(ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r3-display-20261204/release-install-check.json')['missing_service_negatives'][0]
    sample('real-service-missing','list',dict(exit_code=missing['exit_code'],error=missing['stdout'].splitlines()[0].split('：',1)[1]),{'path':'docs/worker_core_v1/q38_a2_full_20261201/b1-r3-display-20261204/release-install-check.json','pointer':'/missing_service_negatives/0'},name='当前部署',kind='REAL_ORIGINAL_FIELDS_ONLY')
    r2cases=0
    for d in sorted((R2/'evidence').glob('*/row-*')):
        if not (d/'run.json').is_file():continue
        run=read(d/'run.json');r2cases+=1
        for action in ['show','inject','query','clean']:
            v=decode_embedded(d/(action+'.stdout'));join=None
            if action=='clean':v=dict(v,audit=read(d/'audit.json'));join=ref(d/'audit.json')
            ctx={'target_record':{'resolved_targets':decode_embedded(d/'show.stdout').get('resolved_targets')},'target_source':ref(d/'show.stdout')} if action=='inject' else None
            sample(f'r2-{d.parent.name}-{d.name}-{action}',action,v,ref(d/(action+'.stdout')),name=run['mechanism'],kind='REAL_R2_ORIGINAL_REPLAY',join=join,context=ctx)
    assert r2cases==16
    store(OUT/'facts.json',facts);store(OUT/'sample-index.json',dict(status='PREVIEW_AWAIT_OWNER_APPROVAL',r2_cases=r2cases,samples=entries))
    controls=('show','inject','query','clean')
    violations=[dict(sample=e['sample'],lines=e['line_count'],columns=e['max_body_columns']) for e in entries if e['max_body_columns']>100 or e['action'] in controls and (OUT/e['sample']).read_text(encoding='utf8').startswith(('[可用]','[已开启]','[运行中]','[已关闭]')) and e['line_count']>5]
    store(OUT/'layout-check.json',dict(status='PASSED' if not violations else 'REVIEW_REQUIRED',samples=len(entries),r2_cases=r2cases,violations=violations,long_machine_paths=[e['sample'] for e in entries if e['machine_path_columns']>100],production_files_changed=False))
    preview=['# r4 五行回显样张（待确认）','','[回显规范](../cli-output-style.md) · [计数核查](business-count-review.md) · [49 项归类](descriptions.md) · [映射勘误](coverage-review.md) · [第 7 行手动命令](corrected-demo/manual/row7.md) · [来源与 SHA](sample-index.json)','','成功控制命令最多五行。终端末行为“详情”，脚本末行为 JSON_FILE。效果报告只保留三列指标和原 4 题回答变化。','','第 14、30 行来自 r3 运行原件；第 7 行 show 来自 MLP 登记，其 inject/query/clean 为排版夹具（示例数值），待确认后实跑。旧投影增益原件仅留在回放索引中。','','## 样张']
    for e in entries:
        if e['kind']=='REAL_R2_ORIGINAL_REPLAY' or e['sample'].startswith('samples/r3-row7-'):continue
        preview+=['',f'### {e["sample"]} — {e["kind"]}','','```text',(OUT/e['sample']).read_text(encoding='utf8').rstrip(),'```']
    preview+=['','## 实施顺序','','确认样张后接入 r4：原件回放 → A2 第 7（MLP）、14、30、40 行 → 截图。B.2 在截图后发布；v1.1 按 A、B、C 三包推进。']
    write(OUT/'README.md','\n'.join(preview)+'\n')
    print(json.dumps(dict(samples=len(entries),r2_cases=r2cases,descriptions=len(descriptions),violations=violations),ensure_ascii=False))

if __name__=='__main__':main()
