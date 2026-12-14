"""Three-valued candidate search. Never grants service eligibility."""
YES,NO,UNKNOWN='SATISFIED','VIOLATED','UNKNOWN'
GENERIC=('executed','representation','recovery')
MECHANISM=('component_protocol','producer_consumer','sharing','unique_boundary','lifecycle_recovery')
FLOAT={'bfloat16','float16','float32'}

def gate(checks):
    if set(checks) not in (set(GENERIC),set(MECHANISM)) or not set(checks.values())<={YES,NO,UNKNOWN}:
        raise ValueError('INCOMPLETE_SITE')
    return NO if NO in checks.values() else UNKNOWN if UNKNOWN in checks.values() else YES

def evaluate(sites):
    if not sites:raise ValueError('NO_SITE_EVALUATION')
    for row in sites:row['state']=gate(row['checks'])
    ranked=sorted(sites,key=lambda r:([YES,UNKNOWN,NO].index(r['state']),r.get('priority',0),r['site']))
    return dict(state=ranked[0]['state'],candidate=ranked[0]['state']!=NO,
                selected=ranked[0]['site'] if ranked[0]['state']!=NO else None,sites=ranked)

def check(flag):
    return UNKNOWN if flag is None else YES if flag else NO

def first(value):
    if isinstance(value,list):value=value[0] if value else {}
    return value if isinstance(value,dict) else {}

def generic(site,executed,layout,recovery,priority=0):
    return dict(site=site,priority=priority,checks=dict(zip(GENERIC,map(check,(executed,layout,recovery)))))

def component(site,present,consumer=None,sharing=None,unique=None,recovery=None):
    return dict(site=site,checks=dict(zip(MECHANISM,map(check,(present,consumer,sharing,unique,recovery)))))

def all_ranks(values):
    return False if False in values else None if None in values else True

def candidates(name,role,workers):
    g=name.startswith('generic.')
    target=name.split('.')[1] if g else ''
    events=[r['events'] for r in workers]
    sites=[]
    kind='直接复用'
    component_name=''
    def seen(key):
        return all(e.get(key,{}).get('calls',0)>0 for e in events)
    def floating(key):
        desc=[first(e.get(key,{}).get('first')) for e in events]
        return all_ranks([d['dtype'] in FLOAT and d.get('device')=='npu' and not d.get('nz') if d else None for d in desc])
    if target=='kv':
        kind='只改映射'
        for key in sorted(set().union(*(w['kv'] for w in workers))):
            if not key.endswith('.swa_cache_layer'):continue
            desc=[]
            for w in workers:
                view=w['kv'].get(key)
                while isinstance(view,list) and view:view=view[0]
                desc.append(view or {})
            layout=all(d.get('dtype')=='bfloat16' and d['shape'][1:]==[128,1,512] and
                       d.get('contiguous') and d.get('device')=='npu' for d in desc)
            # The outer attention ran. Its exact kernel input remains unknown
            # until the page table proves the SWA prefill boundary.
            sites.append(generic(key,None if seen(key.rsplit('.',2)[0]) else False,layout,True))
    elif target=='logits':
        sites.append(generic('@logits',seen('@logits'),floating('@logits'),True))
    elif target=='weight' or role=='decoder.lm_head':
        for key in sorted(set().union(*(r['params'] for r in workers))):
            tensors=[r['params'].get(key,{}) for r in workers]
            p=tensors[0]
            if not p or p['local']!='weight':continue
            head=p['module'].split('.')[-1]=='lm_head'
            executed=seen('@logits') if head else seen(p['module'])
            if not all(tensors):
                if g:sites.append(generic(key,False,None,False))
                continue
            safe=all(t['aliases']==1 and t['offset']==0 and t['contiguous'] and not t['nz'] and
                     t['device']=='npu' and 0<t['storage']<=1<<30 for t in tensors)
            if g:
                layout=all(t['dtype'] in FLOAT or (t['dtype']=='int8' and not name.endswith('precision')) for t in tensors)
                sites.append(generic(key,executed,layout,safe,
                              (0 if 'norm' in key.lower() else 1)+int(head)*2))
            elif head:
                kind='只改映射'
                sites.append(component(key,all(t['dtype']=='bfloat16' and len(t['shape'])==2 and
                                      t['shape'][1]>=32 for t in tensors),None if executed else False,safe,True,True))
    elif target=='activation' or role in ('decoder.input_and_post_attention_norm','decoder.mlp_output'):
        for key in sorted(set().union(*(r['modules'] for r in workers))):
            if not key:continue
            last=key.split('.')[-1].lower()
            cls=workers[0]['modules'].get(key,{}).get('cls','').split('.')[-1].lower()
            norm='norm' in last or 'norm' in cls
            mlp=last in ('mlp','ffn','feed_forward','moe')
            if g:
                if norm or mlp or last in ('attention','attn','self_attn','act_fn'):
                    sites.append(generic(key,seen(key),floating(key),True,0 if norm else 1))
            elif (mlp if role=='decoder.mlp_output' else norm and 'layers.' in key and last in
                   ('attention_norm','ffn_norm','input_layernorm','post_attention_layernorm','attn_norm')):
                kind='只改映射'
                sites.append(component(key,floating(key),None if seen(key) else False,None,True,True))
    elif name.endswith('communication_quant.entry'):
        sites.append(component('@tp.all_reduce',seen('@tp.all_reduce'),seen('@tp.device.all_reduce'),
                               all(r['geometry']['tp']==list(range(len(workers))) for r in workers),True,True))
    else:
        component_name={
          'attention.new_key_all_layers':'压缩 KV 的有效槽、索引与读取边界',
          'attention.rope':'旋转位置与压缩前键的对应',
          'attention.full_attention_backend':'稀疏注意力输出与消费者',
          'decoder.dynamic_quant_projection':'量化投影的实际输入与量化算子',
          'decoder.local_column_projection':'列切分 QMM 累加',
          'decoder.swiglu_output':'融合专家 SwiGLU',
          'decoder.final_mlp_output_projection.last_valid_token':'MoE 最后有效行',
          'decoder.native_residual_projection':'Native 残差输入',
          'attention.output_projection':'投影权重的量化布局与比例尺',
          'tp.collective_buffers':'Native HCCL 完成边界',
          'sampler.exponential_noise':'随机采样噪声（本窗口为贪心）',
          'vision.patch_conv3d':'视觉塔与图片请求'}.get(role,role)
        kind='必须新增'
    if not sites:
        component_name=component_name or role
        kind='必须新增'
        sites=[generic(component_name,None,None,False) if g else component(component_name,False)]
    row=evaluate(sites)
    return dict(row,role=role,category=kind,component=component_name,
                reason=component_name or ('位置待实测' if row['candidate'] else '逐位置检查均有违反项'))

def match(recipes,workers,tp):
    if sorted(r['rank'] for r in workers)!=list(range(tp)) or len({r['family'] for r in workers})!=1:
        raise ValueError('RANK_SET')
    return {n:candidates(n,(r['roles'] or ['tp.collective_buffers'])[0],workers) for n,r in sorted(recipes.items())}
