"""Position selection for explicit administrative trials. Never grants qualification."""
import re
YES,NO,UNKNOWN='SATISFIED','VIOLATED','UNKNOWN'
MATCHED,INCOMPATIBLE,NO_MATCHER,NOT_APPLICABLE='MATCHED','INCOMPATIBLE','NO_MATCHER','NOT_APPLICABLE'
GENERIC=('executed','representation','recovery')
MECHANISM=('component_protocol','producer_consumer','sharing','unique_boundary','lifecycle_recovery')
FLOAT={'bfloat16','float16','float32'}
DYNAMIC='decoder.dynamic_quant_projection'

def gate(checks):
    if set(checks) not in (set(GENERIC),set(MECHANISM)) or not set(checks.values())<={YES,NO,UNKNOWN}:
        raise ValueError('INCOMPLETE_SITE')
    return NO if NO in checks.values() else UNKNOWN if UNKNOWN in checks.values() else YES

def diverse(ranked, count=3):
    todo=[x for x in ranked if x['state']!=NO]
    layers,kinds,selected=set(),set(),[]
    while todo and len(selected)<count:
        def score(x):
            return (x['state']!=YES,x.get('heavy',False),x.get('layer') in layers,x.get('kind') in kinds,x.get('priority',0),x['site'])
        s=min(todo,key=score)
        todo.remove(s)
        layers.add(s.get('layer'))
        kinds.add(s.get('kind'))
        selected.append(s['site'])
    return selected

def evaluate(sites):
    if not sites:raise ValueError('NO_SITE_EVALUATION')
    for row in sites:row['state']=gate(row['checks'])
    ranked=sorted(sites,key=lambda r:([YES,UNKNOWN,NO].index(r['state']),r.get('priority',0),r['site']))
    choices=diverse(ranked)
    return dict(state=ranked[0]['state'],candidate=bool(choices),selected=choices[0] if choices else None,
                trials=choices,sites=ranked)

def check(flag):return UNKNOWN if flag is None else YES if flag else NO
def first(value):
    while isinstance(value,list):value=value[0] if value else None
    return value if isinstance(value,dict) else {}

def generic(site,executed,layout,recovery,priority=0):
    return dict(site=site,priority=priority,checks=dict(zip(GENERIC,map(check,(executed,layout,recovery)))))
def component(site,present,consumer=None,sharing=None,unique=None,recovery=None):
    return dict(site=site,checks=dict(zip(MECHANISM,map(check,(present,consumer,sharing,unique,recovery)))))
def all_ranks(values):return False if False in values else None if None in values else True

def profile(config,argv):
    text=config.get('text_config',config)
    def opt(key):
        return int(argv[argv.index(key)+1]) if key in argv else None
    return dict(block=opt('--block-size'),head=text.get('head_dim'),max_seqs=opt('--max-num-seqs'),
                no_images='--language-model-only' in argv or (not config.get('vision_config') and
                  bool(config.get('architectures')) and all(x.endswith('ForCausalLM') for x in config['architectures'])),
                no_prefix='--no-enable-prefix-caching' in argv,eager='--enforce-eager' in argv)

# Hints are a development queue. No role is opened solely on a substring match.
HINTS={
 'attention.new_key_all_layers':r'cache_layer$|\.wkv$|\.kv_norm$',
 'attention.rope':r'rotary|rope',
 'attention.full_attention_backend':r'\.dsa_attn$|\.self_attn$|\.attention$',
 'decoder.dynamic_quant_projection':r'linear',
 'decoder.local_column_projection':r'columnparallellinear',
 'decoder.swiglu_output':r'silu|swiglu|\.act_fn$|\.experts$',
 'decoder.final_mlp_output_projection.last_valid_token':r'\.down_proj$|\.mlp$|\.experts$',
 'decoder.native_residual_projection':r'input_layernorm|\.wq_a$|\.qkv_proj$',
 'attention.output_projection':r'\.(wo_[ab]|o_proj|out_proj)$',
 'tp.collective_buffers':r'@tp.*reduce',
 'sampler.exponential_noise':r'@sample',
 'vision.patch_conv3d':r'visual|vision|conv3d|patch_embed'}

def hints(role,workers):
    found={}
    for w in workers:
        for k in sorted(set(w['modules'])|set(w['events'])|set(w['kv'])):
            m=w['modules'].get(k,{})
            if not any(re.search(HINTS.get(role,r'(?!)'),part,re.I) for part in (k,m.get('cls',''))):continue
            found.setdefault(k,[]).append(dict(rank=w['rank'],calls=w['events'].get(k,{}).get('calls',0),
                   cls=m.get('cls'),weight=w['params'].get(k+'.weight',{}).get('dtype')))
    return found

def kv_layout(w,k,cfg):
    d=first(w['kv'].get(k))
    shape=d.get('shape',[])
    outer=k.rsplit('.',2)[0]
    backend=w['modules'].get(outer,{}).get('cls','')
    spec=dict(dtype=d.get('dtype'),shape=shape[1:],block=cfg.get('block'),
              heads=w['geometry'].get('kv_heads'),head=cfg.get('head'),backend=backend)
    if not d or not all((spec['block'],spec['heads'],spec['head'],backend)):return None,spec
    good=(spec['shape']==[spec['block'],spec['heads'],spec['head']] and d.get('device')=='npu'
          and d.get('contiguous') and not d.get('nz') and d.get('dtype') in FLOAT)
    return bool(good),spec

def candidates(name,role,workers,cfg=None,stage=0):
    cfg=cfg or {}
    target=name.split('.')[1] if name.startswith('generic.') else ''
    sites=[]
    def keys(field):return sorted(set().union(*(w.get(field,{}) for w in workers)))
    def seen(key):return all(w['events'].get(key,{}).get('calls',0)>0 for w in workers)
    def floating(key):
        ds=[first(w['events'].get(key,{}).get('first')) for w in workers]
        return all_ranks([d.get('dtype') in FLOAT and d.get('device')=='npu' and not d.get('nz') if d else None for d in ds])
    def add(k,executed,layout,method,priority=0,details=None):
        m=workers[0].get('modules',{}).get(k.removesuffix('.weight'),{})
        layer=re.search(r'(?:layers|blocks)\.(\d+)\.',k)
        recovery=bool(method) if method else None
        if target:
            row=generic(k,executed,layout,recovery,priority)
        else:
            row=component(k,layout,None if executed else executed,None,None,recovery)
        row.update(kind=m.get('cls',k.split('.')[-1]),layer=int(layer[1]) if layer else None,
                   design=method,evidence=details or dict(executions=[w['events'].get(k,{}).get('calls',0) for w in workers]))
        sites.append(row)
    hook='移除 hook 并核对原方法身份'
    if target=='kv':
        for k in keys('kv'):
            if not k.endswith('.swa_cache_layer'):continue
            specs=[kv_layout(w,k,cfg) for w in workers]
            if not all('Deepseek' in s['backend'] and 'Attention' in s['backend'] for _,s in specs):continue
            plan='同步后按页备份有效槽、原位恢复并逐字节校验' if cfg.get('no_prefix') and cfg.get('eager') else None
            add(k,None if seen(k.rsplit('.',2)[0]) else False,all_ranks([a for a,_ in specs]),plan,
                details=[s for _,s in specs])
    elif target=='logits':
        add('@logits',seen('@logits'),floating('@logits'),hook)
    elif target=='weight' or role=='decoder.lm_head':
        for k in keys('params'):
            ts=[w['params'].get(k,{}) for w in workers]
            p=next(t for t in ts if t)
            if p.get('local')!='weight':continue
            head=p['module'].split('.')[-1]=='lm_head'
            if not target and not head:continue
            executed=seen('@logits') if head else seen(p['module'])
            safe=all(t and t['aliases']==1 and t['offset']==0 and t['contiguous'] and not t['nz'] and
                     t['device']=='npu' and 0<t['storage']<=1<<30 for t in ts)
            layout=all(t.get('dtype') in FLOAT or (t.get('dtype')=='int8' and not name.endswith('precision')) for t in ts)
            if not target:layout=all(t.get('dtype')=='bfloat16' and len(t['shape'])==2 and t['shape'][1]>=32 for t in ts)
            plan=hook if name.startswith('b3.row19.') else '原指针备份、原位还原并逐字节校验'
            add(k,executed,layout and safe,plan if safe else None,(0 if 'norm' in k.lower() else 1)+int(head)*2,
                [dict(rank=i,called=executed,**{a:t.get(a) for a in ('aliases','offset','device','nz','dtype','storage','contiguous')}) for i,t in enumerate(ts)])
            sites[-1]['heavy']=any(t.get('storage',0)>64*2**20 for t in ts)
    elif target=='activation' or role in ('decoder.input_and_post_attention_norm','decoder.mlp_output'):
        for k in keys('modules'):
            if not k:continue
            last=k.split('.')[-1].lower()
            cls=workers[0]['modules'].get(k,{}).get('cls','').split('.')[-1].lower()
            norm='norm' in last or 'norm' in cls
            mlp=last in ('mlp','ffn','feed_forward','moe')
            if target:
                if not (norm or mlp or last in ('attention','attn','self_attn','act_fn')):continue
            elif not (mlp if role=='decoder.mlp_output' else norm and 'layers.' in k and last in
                ('attention_norm','ffn_norm','input_layernorm','post_attention_layernorm','attn_norm')):continue
            add(k,seen(k),floating(k),hook,0 if norm else 1)
    elif name.endswith('communication_quant.entry'):
        add('@tp.all_reduce',seen('@tp.all_reduce'),seen('@tp.device.all_reduce') and
            all(w['geometry']['tp']==list(range(len(workers))) for w in workers),hook)
    elif role==DYNAMIC and stage>=1:
        for k in keys('modules'):
            if not any('Linear' in w['modules'].get(k,{}).get('cls','') for w in workers):continue
            facts=[dict(rank=w['rank'],calls=w['events'].get(k,{}).get('calls',0),max_seqs=cfg.get('max_seqs'),
                     dtype=w['params'].get(k+'.weight',{}).get('dtype'),quant=w['modules'].get(k,{}).get('quant')) for w in workers]
            valid=all(t['dtype']=='int8' and t['quant']=='AscendLinearMethod' for t in facts)
            if name.endswith('batch_scale_crowding') and cfg.get('max_seqs')==1:valid=False
            add(k,seen(k),valid,hook,details=facts)
    if not sites:
        possible=hints(role,workers)
        absent=role.startswith('vision.') and cfg.get('no_images') and not possible
        return dict(state=NOT_APPLICABLE if absent else NO_MATCHER,candidate=False,sites=[],trials=[],selected=None,
            role=role,category='确实不适用' if absent else '待核',possible=possible,absence=dict(no_image_input=cfg.get('no_images'),tower_candidates=len(possible)),
            reason='配置禁用图片且两 rank 均未发现视觉塔' if absent else '匹配器缺口' if possible else '无匹配器，未定位候选')
    row=evaluate(sites)
    row['state']={YES:MATCHED,NO:INCOMPATIBLE,UNKNOWN:UNKNOWN}[row['state']]
    if row['state']==INCOMPATIBLE and not all(s['evidence'] for s in sites):raise ValueError('EVIDENCE_REQUIRED')
    cost='直接复用' if target and target!='kv' or name.endswith('communication_quant.entry') else '只改映射'
    return dict(row,role=role,category=cost if row['candidate'] else '待核',possible={},
                reason='设计可恢复，等待逐位置验证' if row['candidate'] else '当前配置下全部候选违反条件，详见逐位置证据')

def match(recipes,workers,tp,cfg=None,stage=0):
    if sorted(r['rank'] for r in workers)!=list(range(tp)) or len({r['family'] for r in workers})!=1:
        raise ValueError('RANK_SET')
    workers=sorted(workers,key=lambda w:w['rank'])
    return {n:candidates(n,(r['roles'] or ['tp.collective_buffers'])[0],workers,cfg,stage) for n,r in sorted(recipes.items())}
