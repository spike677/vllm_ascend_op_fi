"""Controller-only checks on the exact deployed Worker target list and refusal proof."""
def weight_block(name,targets):
    if name.startswith(('b3.row2.weight_', 'b3.row21.weight_', 'generic.weight.')):
        if not targets or any(t.get('weight_dtype')!='torch.int8' for t in targets):
            return 'B3_WEIGHT_LAYOUT'
    return None

def checked_refusal(reply,rc):
    if rc!=4 or reply['exit_code']!=4 or reply.get('service_healthy') is not True or reply.get('scheduler_paused') is not False:
        return False
    rows=reply.get('ranks',[])
    if sorted(r.get('rank',-1) for r in rows)!=[0,1]:return False
    if reply.get('recovery_proven') is True:return True
    if reply.get('state_unchanged') is not True:return False
    for r in rows:
        a=r.get('audit',{})
        if r.get('ok') is not False or a.get('rank')!=r['rank'] or a.get('owner',1) is not None or a.get('recovery_required') is not False:
            return False
        if any(a.get(k)!=0 for k in ('active_hooks','kv_leases','method_pins','snapshots','native_regions','hccl_state','hccl_buffer_bytes','pending')):
            return False
    return True

def resolve_int8(rows):
    """Both ranks, measured QMM projection, same role, no arbitrary BF16 fallback."""
    if sorted(x['rank'] for x in rows)!=[0,1]:raise ValueError('TP2_REQUIRED')
    usable=[]
    for r in rows:
        options=set()
        for k,m in r['modules'].items():
            if not k.endswith('.self_attn.qkv_proj') or not m['cls'].endswith('.AscendQKVParallelLinear'):continue
            w=r['params'].get(k+'.weight',{})
            s=r['params'].get(k+'.weight_scale',{})
            if (m['features'].get('quant_impl')=='AscendW8A8DynamicLinearMethod'
                and r['events'].get(k,{}).get('calls',0)>0 and w.get('dtype')=='int8'
                and w['shape']==[2048,4608] and w['format']==29 and w['storage']==2048*4608
                and s.get('dtype')=='bfloat16' and s['shape']==[4608] and s['storage']==9216
                and all(t['aliases']==1 and not t['offset'] and t['contiguous'] and t['device']=='npu' for t in (w,s))):
                options.add(k)
        usable.append(options)
    joint=set.intersection(*usable)
    if not joint:raise ValueError('NO_COMMON_MEASURED_INT8_QKV')
    return min(joint,key=lambda k:(int(k.split('.layers.')[1].split('.')[0]),k))
