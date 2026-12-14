"""Local diagnostics for operators. Raw paths and observations stay at the installation."""
import json
from .records import selected_trial


def purpose(name):
    from .b3_public_names import PUBLIC, INTERNAL_TO_PUBLIC
    from .b3_display import description
    public=INTERNAL_TO_PUBLIC.get(name)
    if public and name.startswith('generic.'):
        return '在'+name.split('.')[1]+'数值交给下游前实施 '+name.split('.')[2]+'，核对接收方是否实际读取改动位置'
    if name.startswith('q4.gdn.'):return '改写 prefill 留下的状态，使首个 decode 读取被改变的历史状态'
    if name.startswith('q4.qsa.'):return '改变 QSA 的 '+name.split('.')[2]+' 缓存到下游注意力的输入'
    if name=='q4.row13.router_quant_noise':return '改变路由分数，核对专家选择是否消费新分数'
    from fault_injection.b3.catalogue import LIBRARY
    definition=dict(LIBRARY[name],name=name)
    return description(definition)[1]


def build(name,row,workers,contract=None):
    p=row['prediction']
    history=row.get('history',[])
    sites={s['site']:s for s in p.get('sites',[])}
    choices=set(sites)|set(p.get('possible',{}))
    trials={a['site']:a for a in row.get('attempts',[]) if 'site' in a and not a.get('audit_only')}
    positions=[]
    for site in sorted(choices):
        facts=[]
        for w in workers:
            k=site.removesuffix('.weight')
            m=w['modules'].get(k,{})
            ev=w['events'].get(k,{})
            params=w['params'].get(k+'.weight')
            trial=next((a for a in trials.get(site,{}).get('workers',[]) if a['rank']==w['rank']),{})
            facts.append(dict(rank=w['rank'],module=m.get('cls'),quant=m.get('quant'),calls=ev.get('calls',0),
                         input=ev.get('input'),output=ev.get('first'),tensor=params,cache=w['kv'].get(k),
                         shard={a:b for a,b in w['geometry'].items() if a in ('tp','ep','dp','pp','experts','vocab','kv_heads')},
                         axes=w['geometry'].get('weight_axes',{}).get(k+'.weight'),
                         operators=trial.get('consumers',[]),writes=trial.get('writes'),reads=trial.get('reads'),
                         restored=trial.get('restored'),reason=trial.get('reason')))
        positions.append(dict(site=site,design=sites.get(site,{}).get('design'),workers=facts))
    codes=[x for x in history if x.get('stage')]
    native=any('LIBRARY' in (x.get('raw_code') or '') for x in codes)
    a=selected_trial(row)
    role=p['role']
    todo='保留回归证据，等待目标环境登记'
    if not a.get('passed'):
        if p['state']=='NOT_APPLICABLE':todo='不适用，改用具备该功能的部署'
        elif native:todo='核对库路径、SHA 和符号，ABI 不符时按目标镜像重编'
        elif role=='attention.new_key_all_layers':todo='补观测器关联新写槽、页租约、真实读取与释放。共享 KV 不可当成独立 K/V'
        elif p['state']=='INCOMPATIBLE':todo='核对部署条件，按证据修正配置后重新发现'
        elif p['state']=='UNKNOWN':todo='补观测器，证明共享关系、实际消费者和完整恢复后再试'
        elif not positions:todo='编写适配器，先采模块输出到真实数值消费算子的对应关系'
        else:todo='改映射并补齐算子读写证据，不能仅凭名称开启'
    return dict(name=name,relationship=purpose(name),role=role,state=p['state'],reason=p['reason'],
                failures=codes,positions=positions,contracts=(contract or {}).get('contract_ids',[]),
                reuse=dict(primitive=name,producer=role,consumer=sorted({op for x in positions for w in x['workers'] for op in w['operators']}),
                           interception=p.get('interception','见候选位置的恢复设计'),recovery=list(dict.fromkeys(x['design'] for x in positions if x['design']))),
                next_action=todo,qualification_granted=False)


def render(report):
    r=report
    lines=[r['name']+' · '+r['state'],r['relationship'],r['reason'],'复用 '+json.dumps(r['reuse'],ensure_ascii=False)]
    for s in r['positions']:
        lines.append(s['site']+' · '+(s.get('design') or '恢复设计待核'))
        for w in s['workers']:lines.append('  '+json.dumps(w,ensure_ascii=False))
    for f in r['failures']:lines.append('  '+json.dumps(f,ensure_ascii=False))
    lines.append('下一步 '+r['next_action'])
    return lines
