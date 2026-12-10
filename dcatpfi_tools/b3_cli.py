"""Candidate front end: unchanged dcat verbs, fixed B.3 names and JSON receipts."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import sys
import urllib.request
import urllib.error
import uuid
from .b3_display import description,location
from .b3_public_names import PUBLIC,internal_name,row_filter
from fault_injection.b3.environment import aggregate


def environment_state(rows):
    members=[r.get('rank') for r in rows]
    result=aggregate([dict(rank=r.get('rank'),environment=r.get('value',{}).get('environment',{})) for r in rows],members)
    labels={'validated':'已验证','available_unvalidated':'可用；环境未验证',
            'unavailable':'当前环境不适用','unknown':'兼容性未知'}
    return result,labels[result['state']]


def refusal_reasons(rows, fallback=None):
    reasons=[]
    for row in rows:
        value=row.get('value',{})
        env=value.get('environment',{})
        for field,label in (('provider_reason','配方'),('foundation_reason','底座')):
            reason=value.get(field) or env.get(field)
            text=label+'：'+str(reason) if reason else None
            if text and text not in reasons:reasons.append(text)
    return '；'.join(reasons) or str(fallback or '详情中列出原因')


def parse(argv):
    words=shlex.split(argv[0]) if len(argv)==1 else argv
    parser=argparse.ArgumentParser(prog='dcat')
    parser.add_argument('verb',choices=('list','show','inject','query','clean'))
    parser.add_argument('name',nargs='?')
    parser.add_argument('--row',type=int)
    parser.add_argument('--layers')
    parser.add_argument('--module-glob')
    parser.add_argument('--measure',action='store_true')
    values=parser.parse_args(words)
    if values.verb in ('show','inject','clean') and not values.name:parser.error('此命令需要机制名')
    if values.row is not None and values.verb!='list':parser.error("--row 只用于 list")
    if (values.layers or values.module_glob) and values.verb != 'inject':parser.error('目标筛选只用于 inject')
    if values.measure and values.verb!='inject':parser.error('--measure 只用于 inject；对应 clean 自动补恢复测量')
    return values


def call(base,action,payload):
    if not base.startswith('http://127.0.0.1:'):raise ValueError('B3_PRIVATE_CONTROL_URL_REQUIRED')
    request=urllib.request.Request(base+'/b3/control',data=json.dumps(dict(action=action,payload=payload)).encode(),
        headers={'Content-Type':'application/json'})
    # Baseline, injected probe, and (on rejection) recovery each have an
    # explicit <=120s bound. Leave time for bounded control and drain calls.
    with urllib.request.urlopen(request,timeout=600) as response:return json.loads(response.read())


def execute(values,request):
    action={'list':'list','show':'inspect','inject':'enable','query':'status','clean':'clean'}[values.verb]
    if values.verb in ('query','clean') and values.name:
        status=request('status',{})
        if status['exit_code']!=0:return status
        recipes={r['value'].get('recipe',{}).get('name') for r in status['ranks'] if r['value'].get('owner') is not None}
        if recipes!={values.name}:return dict(exit_code=4,code='B3_NAMED_ACTIVE_RECIPE_MISMATCH',state_unchanged=True)
    payload=dict(name=values.name) if values.verb in ('show','inject') else {}
    if values.verb=='inject':
        payload['owner']='dcat-'+uuid.uuid4().hex
        selected={k:v for k,v in (('layers',getattr(values,'layers',None)),('module_glob',getattr(values,'module_glob',None))) if v is not None}
        if selected:payload['target_filter']=selected
    return request(action,payload)


def render(values,result):
    lines=_render(values,result)
    rows=result.get('ranks',[])
    if values.verb in ('show','inject'):
        warnings=[]
        for row in rows:
            value=row.get('value',{})
            for warning in value.get('warnings',value.get('environment',{}).get('warnings',[])):
                if (result.get('verification',{}).get('code')=='DAILY_READER_UNRECOGNIZED_OUTPUT_CHANGED'
                        and warning.get('code') in ('UNKNOWN_OPERATOR_OBSERVED','CONSUMPTION_UNPROVEN')):continue
                text=warning.get('code','SOURCE_IDENTITY_UNVALIDATED')+(':'+warning['key'] if warning.get('key') else '')
                if text not in warnings:warnings.append(text)
        if warnings:lines.append('警告：'+', '.join(warnings))
    if result['exit_code']==0 and values.verb in ('inject','query','clean') and rows and len(rows)!=2:
        lines.append('警告：当前 TP 组合未验证')
    measured=result.get('measurement',{})
    if values.verb in ('inject','query'):
        effects=[e for r in result.get('measurement_targets',rows) for t in r.get('value',{}).get('targets',[]) for e in (t.get('effect') or [])]
        if effects:
            maxima=[e['max_abs_diff_finite'] for e in effects if e.get('max_abs_diff_finite') is not None]
            lines.append('张量变化（各 rank 逐次累计）：'+str(sum(e['changed_elements'] for e in effects))+' 个元素；最大有限差 '+str(max(maxima) if maxima else None)+
                '；NaN/Inf '+str(sum(e.get('after_nonfinite',0) for e in effects)))
    if 'delta_nll' in measured:
        if measured.get('fault',{}).get('status')=='UNDEFINED_NONFINITE_LOGITS':
            lines.append('效果：出现非有限 logits，ΔNLL 和 PPL 比值未定义')
        else:lines.append('效果：ΔNLL='+str(measured['delta_nll'])+'；PPL 比值='+str(measured['ppl_ratio']))
        changed=measured.get('answer_changes')
        if changed is not None:
            questions={r['question'] for r in changed}
            different={r['question'] for r in changed if r['changed']}
            lines.append('原4题回答变化：'+str(len(different))+'/'+str(len(questions))+
                ('（每题两份，按 choice index 对齐）' if len(changed)>len(questions) else ''))
    if 'restored_delta_nll' in measured:
        lines.append('恢复后 ΔNLL='+str(measured['restored_delta_nll'])+
            ('；在已观测正常波动范围内' if measured['status']=='RECOVERY_WITHIN_OBSERVED_RANGE' else
             '；超出已观测正常波动范围' if measured['status']=='RECOVERY_OUTSIDE_OBSERVED_RANGE' else '；逐位恢复已核对'))
    return lines


def _render(values,result):
    code=result['exit_code'];name=values.name or 'B.3'
    if code:
        if result.get('code')=='B3_OPTIONAL_BASELINE_FAILED':
            return [f'[未开启] {name}','基线测量失败：'+str(result['measurement']['reason']),'未执行注入，请查看测量详情']
        if result.get('injection_completed'):
            return [f'[注入已完成，测量未完成] {name}',str(result.get('measurement',{}).get('reason',result.get('code'))),'请执行 clean，随后查看测量详情']
        if result.get('clean_completed'):
            return [f'[清除已完成，测量恢复未证实] {name}',str(result.get('measurement',{}).get('reason',result.get('code'))),'检查恢复后指标和测量详情']
        return [f'[未完成] {name}',str(result.get('code','部分 rank 拒绝，请查看详情')),
                '服务已隔离，需要重启专用实例' if result.get('recovery_required') else
                '已恢复，可以继续服务' if result.get('recovery_proven') else
                '未改动状态，服务可继续' if result.get('state_unchanged') and result.get('service_healthy',True) else '请查看服务状态']
    if values.verb=='list':
        rows=result['ranks'];recipes=rows[0]['value']['recipes'];lines=[]
        for title,kind in (('故障库配方','library'),('通用能力（不对应故障库行）','generic')):
            lines.append(title)
            for name,e in sorted(PUBLIC.items()):
                key=e['internal_name']
                if e['kind']!=kind or key not in recipes:continue
                if values.row is not None and values.row not in e['source_rows']:continue
                selected=[dict(rank=r.get('rank'),value=r['value']['recipes'].get(key,{})) for r in rows]
                environment,label=environment_state(selected)
                if not environment['allowed']:label+='；'+refusal_reasons(selected,environment.get('reason'))
                warnings=any(r['value'].get('warnings') or r['value'].get('environment',{}).get('warnings') for r in selected)
                lines.append(name+'  '+label+('；源码身份警告（见 show）' if warnings else ''))
        return lines
    if values.verb=='show':
        rows=[r['value'] for r in result['ranks']];first=rows[0]
        environment,label=environment_state(result['ranks'])
        if not all(r.get('supported') for r in rows) or not environment['allowed']:
            return [name,label,refusal_reasons(result['ranks'],environment.get('reason') or first.get('reason'))]
        title,effect=description(first['recipe'])
        unverified=any(r.get('applicability',{}).get('environment')=='UNVERIFIED_ENVIRONMENT' for r in rows)
        identity=first.get('environment',{}).get('environment_sha256','未提供')
        state='状态：'+label+'；环境 '+identity[:12]
        metadata=PUBLIC.get(name,{})
        sources=metadata.get('source_rows',[])
        suffix=('（库行 '+','.join(map(str,sources))+'）') if sources else ('（通用能力）' if metadata else '')
        if metadata.get('limits'):effect+='；最多 '+str(metadata['limits']['max_actual_token_rows'])+' 个有效 token 行，超出整次拒绝'
        return [name+' · '+title+suffix,'作用：'+effect,'位置：'+location(first['recipe'],rows),state]
    if values.verb=='query':
        rows=[r['value'] for r in result['ranks']];first=rows[0]
        return [name+' · '+('已开启' if first.get('owner') else '未开启'),
                '请求 '+str(first.get('request_count',0))+'；调度帧 '+str(first.get('frame_count',0)),
                '算子调用 '+str(sum(t['applied'] for t in first.get('targets',[])))+
                '；失败 '+str(sum(t['failed'] for r in rows for t in r.get('targets',[])))]
    elapsed=result.get('elapsed_seconds',0)
    return [f'[已完成] {name} · {elapsed:.3f} 秒',
            '已恢复，可以继续服务' if values.verb=='clean' else
            '已开启，本次命中和消费已证实' if result.get('verification',{}).get('status')=='HIT_AND_CONSUMER_PROVEN' else
            '已注入，读取者未识别（警告）' if result.get('verification',{}).get('code')=='DAILY_READER_UNRECOGNIZED_OUTPUT_CHANGED' else '已开启，可发送推理请求']


def main(argv=None):
    values=parse(sys.argv[1:] if argv is None else argv)
    base=os.environ.get('DCAT_B3_URL','http://127.0.0.1:18949')
    root=Path(os.environ.get('DCAT_B3_OPERATIONS',str(Path.home()/'.local/state/dcatpfi-b3/operations')))
    try:
        if values.row is not None:row_filter('row'+str(values.row))
        routed=argparse.Namespace(**vars(values))
        if values.name:routed.name=internal_name(values.name)
    except ValueError as error:
        result=dict(exit_code=4,code=str(error),state_unchanged=True)
    else:
        try:
            from .b3_optional_measure import run
            result=run(values,routed,lambda action,payload:call(base,action,payload),execute,base,root)
        except Exception as error:result=dict(exit_code=5,code=str(error),control_transport_error=True)
        result['public_name']=values.name
        result['source_metadata']=PUBLIC.get(values.name)
        if values.verb=='list':result['public_catalogue']={n:e for n,e in PUBLIC.items() if values.row is None or values.row in e['source_rows']}
    root.mkdir(parents=True,exist_ok=True)
    path=root/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+values.verb+'-'+uuid.uuid4().hex+'.json')
    path.write_text(json.dumps(dict(command=vars(values),**result),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('\n'.join(render(values,result)))
    print(('详情：' if sys.stdout.isatty() else 'JSON_FILE=')+str(path.resolve()))
    return result['exit_code']


if __name__=='__main__':raise SystemExit(main())
