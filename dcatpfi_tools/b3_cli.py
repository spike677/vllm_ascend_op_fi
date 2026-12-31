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
from .b3_display import description,location,service_query,variant_label,sampling_help
from .b3_public_names import PUBLIC,internal_name,row_filter,command_catalogue
from fault_injection.b3.environment import aggregate


def environment_state(rows):
    members=[r.get('rank') for r in rows]
    result=aggregate([dict(rank=r.get('rank'),environment=r.get('value',{}).get('environment',{})) for r in rows],members)
    labels={'validated':'已验证','available_unvalidated':'可用；环境未验证',
            'unavailable':'当前环境不适用','unknown':'兼容性未知'}
    label=labels[result['state']]
    details=[r.get('value',{}).get('environment',{}) for r in rows]
    if details and all(d.get('runtime')=='active' for d in details):label+=' · 已开启'
    if details and all(d.get('capability')=='candidate' for d in details):label+=' · 已发现候选'
    if any(d.get('authorization')=='missing' for d in details):label+=' · 未授权'
    if any(d.get('authorization')=='denied' for d in details):label+=' · 授权不匹配'
    return result,label


def refusal_reasons(rows, fallback=None):
    reasons=[]
    for row in rows:
        value=row.get('value',{})
        env=value.get('environment',{})
        if env.get('rank_reasons') and fallback and str(fallback) not in reasons:
            reasons.append(str(fallback))
        for rank,reason in env.get('rank_reasons',{}).items():
            text=f'rank {rank} {reason}'
            if text not in reasons:reasons.append(text)
        for field,label in (('provider_reason','配方'),('foundation_reason','底座')):
            reason=value.get(field) or env.get(field)
            text=label+'：'+str(reason) if reason else None
            if text and text not in reasons:reasons.append(text)
    return '；'.join(reasons) or str(fallback or '详情中列出原因')


def parse(argv, *, names=None):
    words=shlex.split(argv[0]) if len(argv)==1 else argv
    if words==['list','fault']:words=['list']
    parser=argparse.ArgumentParser(prog='dcat',epilog=sampling_help(names,words))
    parser.add_argument('verb',choices=('list','show','inject','query','clean'))
    parser.add_argument('name',nargs='?')
    parser.add_argument('--row',type=int)
    parser.add_argument('--layers')
    parser.add_argument('--allow-restart', action='store_true', help='兼容旧脚本。原生实例按 permit 授权，停注时重载权重')
    parser.add_argument('--module-glob')
    parser.add_argument('--discovery',metavar='JSON',default=argparse.SUPPRESS,
                        help='离线查看单 API 双引擎启动普查，限 list 和 show')
    values=parser.parse_args(words)
    if values.name:
        from .records import selector
        values.name=selector(values.name)
    if values.allow_restart and values.verb != 'inject':
        parser.error('--allow-restart 仅用于 inject')
    if hasattr(values,'discovery') and (not values.discovery or values.verb not in ('list','show')
                                       or values.verb=='list' and values.name is not None):
        parser.error('--discovery 只用于 list 或 show 读取启动普查 JSON')
    if values.verb in ('show','inject','clean') and not values.name:parser.error('此命令需要机制名')
    if values.row is not None and values.verb!='list':parser.error("--row 只用于 list")
    if (values.layers is not None or values.module_glob is not None) and values.verb != 'inject':parser.error('目标筛选只用于 inject')
    return values


def call(base,action,payload):
    if not base.startswith('http://127.0.0.1:'):raise ValueError('B3_PRIVATE_CONTROL_URL_REQUIRED')
    request=urllib.request.Request(base+'/b3/control',data=json.dumps(dict(action=action,payload=payload)).encode(),
        headers={'Content-Type':'application/json'})
    # Baseline, injected probe, and (on rejection) recovery each have an
    # explicit <=120s bound. Leave time for bounded control and drain calls.
    with urllib.request.urlopen(request,timeout=600) as response:return json.loads(response.read())


def _named_status(name,status):
    # A second status call could return a different owner, recipe or generation.
    # Legacy B.3 has rank rows only. The service also supplies its ordered
    # identity and the controller key already checked against Worker bindings.
    rows=status['ranks']
    ranks=[r['rank'] for r in rows]
    owner=rows[0]['value'].get('owner')
    resident=any(r['value'].get('recipe',{}).get('recovery')=='RESTART_REQUIRED' for r in rows)
    declaration=rows[0]['value'].get('recipe',{})
    key=status.get('active_key') or {}
    ordered=resident or 'service' in status or 'identity' in status
    bound=resident or 'service' in status or 'active_key' in status
    if (not owner or not isinstance(key,dict) or len(set(ranks))!=len(ranks)
            or ordered and ranks!=[x['rank'] for x in status.get('identity',())]
            or bound and (key.get('name')!=name or key.get('owner')!=owner)
            or any(r.get('ok',True) is not True or r['value'].get('owner')!=owner
                   or any(r['value'].get('recipe',{}).get(k)!=declaration.get(k)
                          for k in ('recovery','execution_scope','counts_as_online_clean'))
                   for r in rows)):
        return dict(exit_code=5,code='EP_RESIDENT_STATUS' if resident else 'SERVICE_STATUS_MISMATCH',
                    status_unknown=True)
    if 'service' in status:
        binding=key.get('key')
        if (not isinstance(binding,list) or len(binding)!=4 or type(binding[2]) is not int or binding[2] < 1
                or binding!=[status['service'],owner,binding[2],name]):
            return dict(exit_code=5,code='SERVICE_STATUS_MISMATCH',status_unknown=True)
    return status


def execute(values,request):
    action={'list':'list','show':'inspect','inject':'enable','query':'status','clean':'clean'}[values.verb]
    sampling=getattr(values,'sampling',None)
    def match_sampler(result):
        if values.verb == 'show' and result.get('supported') is False:
            return result
        if sampling and not result['exit_code']:
            from .b3_public_names import sampling_choice
            recipes=[r['value'].get('recipe') or {} for r in result['ranks']]
            actual=sampling_choice(recipes)
            # An old name can follow a consistent binding. If identity is lost,
            # keep only the original expected-key recovery path available.
            compat=getattr(values,'compat',False)
            recovering=values.verb=='clean' and result.get('active_key')
            if actual!=sampling and not (compat and (actual or recovering)):
                return dict(exit_code=4,code='SERVICE_SAMPLER_MISMATCH' if actual else
                            'SERVICE_SAMPLER_UNRESOLVED',applicable_command=actual,state_unchanged=True)
            result['applicable_command']=actual
            # source_metadata describes command syntax, not the active binding.
            field='reported_sampling' if values.verb=='show' else 'bound_sampling'
            result[field]={k:recipes[0][k] for k in ('primitive_id','semantic_version','mode')} if actual else None
        return result
    if values.verb in ('query','clean') and values.name:
        status=request('status',{})
        if status['exit_code']!=0:return status
        recipes={r['value'].get('recipe',{}).get('name') for r in status['ranks'] if r['value'].get('owner') is not None}
        if recipes != {values.name}:
            # No active sampling recipe. Use the same locked status snapshot,
            # never a second RPC that could see a different generation.
            actual = status.get('applicable_sampler')
            if sampling and actual and actual != sampling and not getattr(values, 'compat', False):
                return dict(exit_code=4, code='SERVICE_SAMPLER_MISMATCH',
                            applicable_command=actual, state_unchanged=True)
            return dict(exit_code=4,code='B3_NAMED_ACTIVE_RECIPE_MISMATCH',state_unchanged=True)
        # Never forward a different generation or recipe as the clean target.
        # Legacy rank-only responses without a service key keep their protocol.
        if (values.verb=='query' or 'service' in status or 'identity' in status
                or any(r['value'].get('recipe',{}).get('recovery')=='RESTART_REQUIRED'
                       for r in status['ranks'])):
            status=_named_status(values.name,status)
            if status['exit_code']:return status
        if values.verb=='query':
            return match_sampler(status)
        if sampling:
            status=match_sampler(status)
            if status['exit_code']:return status
    payload=dict(name=values.name) if values.verb in ('show','inject') else {}
    if values.verb=='clean' and status.get('active_key'):
        payload['expected']=status['active_key']
    if values.verb=='inject':
        try:
            from .records import check_deployment
            check_deployment(values.name)
        except (ValueError,KeyError,OSError,TypeError) as error:
            return dict(exit_code=4,code=str(error),state_unchanged=True)
        payload['owner']='dcat-'+uuid.uuid4().hex
        if getattr(values, 'allow_restart', False):
            payload['allow_restart'] = True
        if sampling:
            from .b3_public_names import service_commands
            payload['sampling']=service_commands()[sampling]['sampling']
        selected={k:v for k,v in (('layers',getattr(values,'layers',None)),('module_glob',getattr(values,'module_glob',None))) if v is not None}
        if selected:payload['target_filter']=selected
    result=request(action,payload)
    if sampling and values.verb=='clean':
        result['applicable_command']=status.get('applicable_command')
        result['bound_sampling']=status.get('bound_sampling')
    return match_sampler(result) if values.verb=='show' else result


def record_result(values,result):
    """Explicit deployment sidecar path. Legacy servers need no ledger permission."""
    config=os.environ.get('DCAT_CAPABILITY_DEPLOYMENT')
    if not config:return None
    from .records import CapabilityRecords,load
    cfg=load(config)
    db=CapabilityRecords(cfg['path'],cfg['slot'],cfg['deployment_identity'])
    name=internal_name(values.name) if values.name else None
    if values.verb in ('inject','clean'):
        db.observe(name,dict(action=values.verb,exit_code=result['exit_code'],
                             recovery_required=result.get('recovery_required',False),reason=result.get('code')))
    if values.verb not in ('list','show') or result['exit_code']:return None
    bindings={}
    for row in result['ranks']:
        idx=row['rank']
        if idx in bindings:raise ValueError('DUPLICATE_BINDING_RANK')
        entries=row['value']['recipes'] if not name else {name:row['value']}
        bindings[idx]={k:('' if v.get('supported') is True and v.get('environment',{}).get('allowed') is True else
                          v.get('reason') or v.get('environment',{}).get('reason') or '绑定未证实')
                       for k,v in entries.items()}
    return db.display(bindings,name)

def _coverage_gap(missing):
    paths = {path for gap in missing if gap.get('role') == 'w2'
             and gap.get('reason') == 'FUSED_SOURCE_UNEXPOSED' for path in gap.get('paths', ())}
    if paths:
        return f'融合 W2 的浮点源不可见，共 {len(paths)} 处 FUSED_SOURCE_UNEXPOSED，未计入命中。'
    return '未覆盖的生产端见 missing，不能计为已改变。'


def render(values,result):
    lines=list(result['ledger_view']) if result.get('ledger_view') is not None else _render(values,result)
    combined=result.get('combined_startup')
    if combined and values.verb in ('show','inject'):
        coverage=combined.get('scope',{})
        causes=', '.join(dict.fromkeys(str(x.get('reason')) for x in combined.get('missing',())))
        if coverage:
            targets = []
            if coverage.get('qsa'):
                targets.append(f"{len(coverage['qsa'])} 对 QSA 读者")
            if coverage.get('w13'):
                targets.append(f"{len(coverage['w13'])} 个专家层")
            if targets:
                lines.append('启动绑定覆盖'+'和'.join(targets)+'。')
        if combined.get('execution_scope') in ('joint_scales', 'joint_codes'):
            field='尺度' if combined['execution_scope']=='joint_scales' else '权重码'
            if combined.get('binding'):
                lines.append(f"启动核对了 {combined['linear_fields']} 个普通{field}字段和 {combined['expert_layers']} 个专家层。")
            lines.append(f"整服恢复策略为 {combined['recovery']}。停写后须保持隔离，新实例通过验证后才能放流。")
            lines.append('当前未开放联合写入。'+(causes or combined['reason'])+'。')
        elif combined.get('execution_scope')=='bound_shared_scale_edges':
            lines.append('主投影按同一请求的连续位置借用前一词元的原始尺度，索引投影保留当前尺度。')
            if causes:
                lines.append(_coverage_gap(combined['missing']))
        elif combined.get('execution_scope')=='bound_borrowed_inputs':
            lines.append('同一请求的相邻有效输入按实际读者借用，用后原址归还。')
        elif combined.get('execution_scope')=='bound_visible_producers':
            lines.append('普通与专家生产者按同一代际启用和清理。')
            if causes:
                lines.append(_coverage_gap(combined['missing']))
        else:
            lines.append('全位置注入未开放。'+(causes or combined['reason'])+'。局部验收结果只覆盖所选范围。')
    report=result.get('combined') or (result.get('evidence') or {}).get('combined')
    if report and values.verb in ('query','clean'):
        lines.append(f"组合会话有效位置 {report['effective_tokens']}，TP 副本已去重。")
        # Legacy summaries always included both branches.
        roles = report.get('planned_roles', ('qsa', 'expert'))
        for member in report['members']:
            readings = []
            if 'qsa' in roles:
                readings.append(f"QSA 读取 {member['qsa_reads']} 次")
            if 'expert' in roles:
                readings.append(f"专家读取 {member['expert_reads']} 次，空载侧接收 {member['remote_to_idle']} 条路由")
            lines.append(f"rank {member['rank']} 的 "+'，'.join(readings)+'。')
        if report['missing']:
            lines.append(_coverage_gap(report['missing']))
    if result.get('ledger_view') is not None:return lines
    if (result.get('source_metadata') or {}).get('alias_of'):
        lines.append('兼容名 '+values.name+' 仅按指数噪声开启。查询和清理沿用已有绑定。')
        if result.get('applicable_command'):lines.append('当前机理入口 '+result['applicable_command'])
        elif values.verb=='clean' and 'bound_sampling' in result:
            lines.append('原绑定的采样机理未核实，清理回执不证明机理。')
    rows=result.get('ranks',[])
    if values.verb in ('show','inject','query'):
        warnings=[]
        for value in [result, *(row.get('value',{}) for row in rows)]:
            for warning in value.get('warnings',value.get('environment',{}).get('warnings',[])):
                text=warning.get('code','SOURCE_IDENTITY_UNVALIDATED')+(':'+warning['key'] if warning.get('key') else '')
                locations=warning.get('locations') or ()
                if locations:
                    text+=' ('+', '.join(f"rank {x['rank']}"+('/'+x['branch'] if x['branch'] else '')
                                        for x in locations)+')'
                if text not in warnings:warnings.append(text)
        if warnings:lines.append('以下源码身份待核验 '+', '.join(warnings))
    if result['exit_code']==0 and values.verb in ('inject','query','clean') and rows:
        env = result.get('environment') or {}
        if (env.get('state') == 'available_unvalidated' or
                (not env and any(r.get('value',{}).get('environment',{}).get('state') ==
                                  'available_unvalidated' for r in rows))):
            lines.append('警告：当前部署未验证')
    return lines


def _drained_unchanged(result):
    """Only the controller's completed group fence can establish no write."""
    if (result.get('code') != 'SERVICE_DRAINED_REFUSED' or result.get('exit_code') != 4
            or result.get('recovery_proven') is not True or result.get('recovery_required')
            or result.get('service_healthy', True) is not True):
        return False
    facts = (result.get('evidence') or {}).get('no_write') or {}
    proof = facts.get('proof') or {}
    return (proof.get('stage') == 'no_write' and proof.get('action') == 'enable'
            and proof.get('state_unchanged') is True and proof.get('resume_allowed') is True)


def _render(values,result):
    code=result['exit_code'];name=values.name or 'B.3'
    if not code and (result.get('source_metadata') or {}).get('alias_of'):
        name=result.get('applicable_command') or name
    if code:
        if result.get('code')=='RESTART_REQUIRED' and result.get('restart_required') is True:
            confirmed=(result.get('stop_proven') is True and result.get('traffic_released') is False
                       and result.get('recovery_proven') is False and result.get('release_allowed') is False
                       and result.get('counts_as_online_clean') is False)
            return [f'[待重启] {name}',
                    '全组已停止改写，当前权重仍有改动。' if confirmed else '全组停用状态未证实，请保留现场核对。',
                    '保持隔离。需单独授权重启专用实例，核验新实例与双引擎恢复后再放流。']
        error = result.get('code','部分 rank 拒绝，请查看详情')
        if error=='SERVICE_SAMPLER_MISMATCH':
            error='当前采样器不支持所选机理，请显式选择 '+result['applicable_command']
        if error=='SERVICE_SAMPLER_UNRESOLVED':
            error='无法确认全组采样器及原语版本，请核对各成员的实际采样路径'
        reason = str(result.get('reason',''))
        if error == 'SERVICE_ITEM_INAPPLICABLE' and reason:
            error = '当前实例不适用（'+reason+'）'
        if 'SERVICE_READ_ONLY' in reason:
            error = '只读发现，当前实例未授权试验'
        elif 'SERVICE_TRIAL_' in reason:
            error = '当前试验授权与实例、有效期或选点不符'
        else:
            error = {'B3_TARGET_FILTER_EMPTY':'筛选范围未命中已发现的目标',
                     'B3_TARGET_FILTER_LAYERS':'层号或区间无效',
                     'B3_TARGET_FILTER_GLOB':'模块匹配表达式无效'}.get(error,error)
        return [f'[未完成] {name}',str(error),
                '服务已隔离，需要重启专用实例' if result.get('recovery_required') else
                '请查看服务状态' if result.get('service_healthy') is False else
                '未改动状态，服务可继续' if _drained_unchanged(result) else
                '请查看服务状态' if result.get('code') == 'SERVICE_DRAINED_REFUSED' else
                '已恢复，可以继续服务' if result.get('recovery_proven') else
                '未改动状态，服务可继续' if result.get('state_unchanged') and result.get('service_healthy',True) else '请查看服务状态']
    if values.verb=='list':
        rows=result['ranks'];recipes=rows[0]['value']['recipes'];lines=[]
        for title,kind in (('故障库配方','library'),('通用能力（不对应故障库行）','generic')):
            lines.append(title)
            for name,e in sorted(result.get('public_catalogue',PUBLIC).items()):
                key=e['internal_name']
                if e['kind']!=kind or key not in recipes:continue
                if values.row is not None and values.row not in e['source_rows']:continue
                selected=[dict(rank=r.get('rank'),value=r['value']['recipes'].get(key,{})) for r in rows]
                if 'sampling' in e:
                    from .b3_public_names import sampling_choice
                    actual=sampling_choice([r['value'].get('recipe') or {} for r in selected])
                    if e.get('alias_of'):
                        continue
                    if name!=actual:
                        lines.append(name+'  '+('默认机理' if e['default'] else '显式变体')+
                                     ('不适用，请显式选择 '+actual if actual else '待核全组采样器'))
                        continue
                environment,label=environment_state(selected)
                variant=variant_label([r['value'] for r in selected])
                if variant is None:label='各秩原语或版本不一致'
                elif variant:label+=' · '+variant
                if any(r['value'].get('recipe',{}).get('recovery')=='RESTART_REQUIRED' for r in selected):
                    label+=' · 清理后需整服重启（RESTART_REQUIRED）'
                if not environment['allowed']:label+='；'+refusal_reasons(selected,environment.get('reason'))
                warnings=any(r['value'].get('warnings') or r['value'].get('environment',{}).get('warnings') for r in selected)
                lines.append(name+'  '+label+('；源码身份警告（见 show）' if warnings else ''))
        return lines
    if values.verb=='show':
        rows=[r['value'] for r in result['ranks']];first=rows[0]
        environment,label=environment_state(result['ranks'])
        variant=variant_label(rows)
        if variant is None:
            return [name,'各秩原语或版本不一致，请核对逐秩原件']
        if variant:label+=' · '+variant
        if not all(r.get('supported') for r in rows) or not environment['allowed']:
            return [name,label,refusal_reasons(result['ranks'],environment.get('reason') or first.get('reason'))]
        title,effect=description(first['recipe'])
        unverified=any(r.get('applicability',{}).get('environment')=='UNVERIFIED_ENVIRONMENT' for r in rows)
        identity=first.get('environment',{}).get('environment_sha256','未提供')
        state='状态：'+label+'；环境 '+identity[:12]
        metadata=result.get('source_metadata') or PUBLIC.get(name,{})
        sources=metadata.get('source_rows',[])
        suffix=('（库行 '+','.join(map(str,sources))+'）') if sources else ('（通用能力）' if metadata else '')
        if metadata.get('limits'):effect+='；最多 '+str(metadata['limits']['max_actual_token_rows'])+' 个有效 token 行，超出整次拒绝'
        lines=[name+' · '+title+suffix,'作用：'+effect,'位置：'+location(first['recipe'],rows),state]
        if first['recipe'].get('recovery') in ('RESTART_REQUIRED','BOUNDED_SNAPSHOT','NATIVE_RELOAD'):
            lines.append(first['recipe']['restore'])
        return lines
    if values.verb=='query':
        rows=[r['value'] for r in result['ranks']];first=rows[0]
        if result.get('service') and any(r.get('owner') for r in rows):
            lines=service_query(name,result)
            if any(r.get('recipe',{}).get('recovery')=='RESTART_REQUIRED' for r in rows):
                if first['recipe'].get('execution_scope')!='all_routed_w4_only':
                    lines.append('整服停写后仍须隔离。恢复需单独授权重启及新实例核验。')
                    return lines
                reports=[row['report'] for row in rows]
                if all(r.get('joined') is True for r in reports):
                    limited=any(r.get('hits_lower_bound') for r in reports)
                    if limited:
                        lines.append('累计消费按实际专家槽统计，命中步数仅为采样下界。最终输出影响需另核。')
                    else:
                        lines.append('命中按实际读到变更操作数的持有者、层和步计数。最终输出影响需另核。')
                    if 'resident_reads' in result:
                        lines.append('本次查询已附逐层读者记录的累计摘要，缺少部分或全部逐步明细。'
                                     if limited else f'本次查询已附 {len(rows)} 名 Worker 的逐层读者记录。')
                    else:
                        lines.append('本次仅有汇总，无法独立复核读者。原因 '+str(
                            result.get('resident_reads_unavailable','NO_RESIDENT_EVIDENCE')))
                elif all(r.get('reason')=='NO_DISPATCH' for r in reports):
                    lines.append('还没有实际派发，暂未确认消费。')
                else:
                    lines.append('各成员步次未对齐，暂未确认消费。')
                lines.append('清理后服务将保持隔离，恢复需另行授权重启和核验。')
            return lines
        return [name+' · '+('已开启' if first.get('owner') else '未开启'),
                '请求 '+str(first.get('request_count',0))+'；调度帧 '+str(first.get('frame_count',0)),
                '算子调用 '+str(sum(t['applied'] for t in first.get('targets',[])))+
                '；失败 '+str(sum(t['failed'] for r in rows for t in r.get('targets',[])))]
    if values.verb=='inject' and result.get('recovery')=='RESTART_REQUIRED':
        coverage=('仅覆盖声明的路由专家' if result.get('execution_scope')=='all_routed_w4_only'
                  else '请核对本次部署绑定的作用范围')
        return [f'[已开启] {name}', coverage+'，实际消费请用 query 核实。',
                '清理会停止改写并隔离实例。恢复服务仍需单独授权重启及新实例核验。']
    elapsed=result.get('elapsed_seconds',0)
    return [f'[已完成] {name} · {elapsed:.3f} 秒',
            '已恢复，可以继续服务' if values.verb=='clean' else
            '已开启，本次命中和消费已证实' if result.get('verification',{}).get('status')=='HIT_AND_CONSUMER_PROVEN' else '已开启，可发送推理请求']


def transport_failure(error, *, unknown=False):
    result = dict(exit_code=5 if unknown else 4, code=str(error) or type(error).__name__,
                  control_transport_error=True)
    result['status_unknown' if unknown else 'state_unchanged'] = True
    return result


def main(argv=None, *, transport=None, names=None, visible=None):
    values=parse(sys.argv[1:] if argv is None else argv,names=names if visible is None else visible)
    if visible is not None and values.verb == 'list':
        names = visible
    discovery=getattr(values,'discovery',None)
    base=os.environ.get('DCAT_B3_URL','http://127.0.0.1:18949')
    try:
        catalogue=PUBLIC
        if names is not None:
            catalogue=command_catalogue(names)
        if values.row is not None:row_filter('row'+str(values.row),catalogue)
        routed=argparse.Namespace(**vars(values))
        if values.name:
            routed.name=internal_name(values.name,catalogue)
            entry=catalogue[values.name]
            if 'sampling' in entry:
                routed.sampling=entry.get('alias_of',values.name)
                routed.compat='alias_of' in entry
    except ValueError as error:
        result=dict(exit_code=4,code=str(error),state_unchanged=True)
    else:
        config=os.environ.get('DCAT_CAPABILITY_DEPLOYMENT')
        try:
            if discovery is not None:
                from .service_discovery_report import inspect
                result=inspect(discovery,catalogue,values.name,values.row)
            elif config and values.verb in ('list','show'):
                from .position_view import view
                result=view(config,values.name,values.row)
            else:
                # A named clean first reads status. Classify the actual RPC, not
                # the outer verb. The legacy HTTP transport has no send marker.
                from .service_socket import ReplyLost
                def request(action,payload):
                    try:
                        return transport(action,payload) if transport else call(base,action,payload)
                    except Exception as error:
                        unknown = action in ('enable','clean') and (
                            transport is None or isinstance(error,ReplyLost) or str(error) in (
                                'SERVICE_INCOMPLETE_REPLY_CHECK_STATUS','SERVICE_UNKNOWN_REPLY_CHECK_STATUS'))
                        return transport_failure(error,unknown=unknown)
                result=execute(routed,request)
        except (KeyError,ValueError,OSError,IndexError,AttributeError,TypeError) as error:
            if discovery is not None:
                result=dict(exit_code=4,code='DISCOVERY_INVALID',state_unchanged=True,
                            qualification_granted=False,control_enabled=False,
                            ledger_view=['无法核实普查记录，请检查同一服务单 API 的完整启动回执',
                                         str(error)[:180]])
            elif config and values.verb in ('list','show'):
                result=dict(exit_code=4,code=str(error))
            else:
                result=transport_failure(error,unknown=values.verb in ('inject','clean'))
        except Exception as error:
            result=transport_failure(error,unknown=values.verb in ('inject','clean'))
        result['public_name']=values.name
        result['source_metadata']=catalogue.get(values.name)
        if values.verb=='list':
            result['public_catalogue']={n:e for n,e in catalogue.items() if 'alias_of' not in e
                                        and (values.row is None or values.row in e['source_rows'])}
            combined=result.get('combined_startup')
            if combined and not any(e['internal_name']==combined['name'] for e in result['public_catalogue'].values()):
                result.pop('combined_startup')
    try:
        if discovery is None and not (os.environ.get('DCAT_CAPABILITY_DEPLOYMENT') and values.verb in ('list','show')):
            result['ledger_view']=record_result(values,result)
    except (OSError,KeyError,TypeError,ValueError) as exc:
        result['ledger_error']=str(exc)
        if values.verb in ('list','show') and not result['exit_code']:
            result['ledger_view']=['台账未就绪，请重新识别和验证',str(exc)]
    root=Path(os.environ.get('DCAT_B3_OPERATIONS') or Path.home()/'.local/state/dcatpfi-b3/operations')
    root.mkdir(parents=True,exist_ok=True)
    path=root/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+values.verb+'-'+uuid.uuid4().hex+'.json')
    path.write_text(json.dumps(dict(command=vars(values),**result),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('\n'.join(render(values,result)))
    print(('详情：' if sys.stdout.isatty() else 'JSON_FILE=')+str(path.resolve()))
    return result['exit_code']


if __name__=='__main__':raise SystemExit(main())
