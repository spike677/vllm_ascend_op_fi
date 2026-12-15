"""Policy and TP ownership rules for dedicated development instances."""
import re

QUANT={2,9,10,11,20,21,31,37}
KV={14,15,26,28,40,41}
PERSIST={2,12,21}
LEVELS=['L0_NORMAL','L1_AUTO_ADAPT','L2_EXPLORATORY','L3_BLOCKED']

def check(ok,reason):
    if not ok:raise ValueError(reason)

def group(rows):
    """Map global worker ids to actual group indices. No inferred rank numbers."""
    check(rows,'EMPTY_GROUP')
    members=rows[0]['tp']
    ids=[r['rank'] for r in rows]
    check(len(ids)==len(set(ids))==len(members) and set(ids)==set(members),'MISSING_RANK')
    for r in rows:
        check(r['tp']==members and r['tp_rank']==members.index(r['rank']),'TP_ORDER')
        for name in ('ep','dp'):
            g=r[name]
            check(r['rank'] in g and len(g)==len(set(g)),name.upper()+'_ORDER')
            check(all(x[name]==g for x in rows if x['rank'] in g),name.upper()+'_DIVERGENCE')
    return members

def qkv_geometry(hidden,heads,kv,dim,tp,local,scale,fmt):
    check(min(hidden,heads,kv,dim,tp)>0 and heads%tp==0,'QKV_QUERY_SPLIT')
    check(kv%tp==0 or tp%kv==0,'QKV_KV_SPLIT')
    widths=[heads//tp*dim]+[max(1,kv//tp)*dim]*2
    check(list(local)==[hidden,sum(widths)] and list(scale)==[sum(widths)],'QKV_LOGICAL_SHAPE')
    check(fmt==29 and hidden%16==0 and sum(widths)%32==0,'NZ_INT8_NO_PADDING_REQUIRED')
    return widths

def weights(obj,model,cfg,tp):
    import torch,torch_npu
    w,s=obj.weight,obj.weight_scale
    check(w.dtype==torch.int8 and s.dtype==torch.bfloat16 and torch.isfinite(s).all().item(),'W8A8_SCALE')
    check(type(obj.quant_method.quant_method).__name__=='AscendW8A8DynamicLinearMethod','DYNAMIC_W8A8_REQUIRED')
    # Qwen4 can concatenate the attention output gate with each Q head.
    h=int(cfg.hidden_size)
    heads=int(getattr(obj,'total_num_heads',cfg.num_attention_heads))
    kv=int(getattr(obj,'total_num_kv_heads',cfg.num_key_value_heads))
    dim=int(getattr(obj,'head_size',getattr(cfg,'head_dim',h//heads)))
    widths=qkv_geometry(h,heads,kv,dim,tp,w.shape,s.shape,torch_npu.get_npu_format(w))
    check(list(obj.output_partition_sizes)==widths or list(obj.output_partition_sizes)==[sum(widths)],'QKV_MODULE_SPLIT')
    for t in (w,s):
        check(t.is_contiguous() and not t.requires_grad and not t.storage_offset(),'WEIGHT_VIEW')
        check(t.untyped_storage().nbytes()==t.numel()*t.element_size(),'PADDED_ALLOCATION')
        check(sum(p.untyped_storage().data_ptr()==t.untyped_storage().data_ptr()
                  for _,p in model.named_parameters(remove_duplicate=False))==1,'SHARED_WEIGHT')
    return w,s

def family(site):
    return re.sub(r'(^|\.)layers\.\d+\.',r'\1layers.*.',site)

def candidates(model,site,row):
    if site.startswith('@'):return [site]
    modules=dict(model.named_modules(remove_duplicate=False))
    target=family(site)
    # Only complete semantic suffixes. Cross-layer aliases count as one object.
    suffix='layers.*.'+target.split('layers.*.')[-1] if 'layers.*.' in target else target
    def match(k):
        name=family(k)
        return name==target or name==suffix or name.endswith('.'+suffix)
    names=[k for k in modules if match(k)]
    exact=[site] if site in names else []
    result={}
    for k in exact+names:
        result.setdefault(id(modules[k]),k)
    return list(result.values())

def select(site,available,calls=None):
    if site in available and calls is None:return site,None
    if not available:return None,'TARGET_NOT_FOUND'
    if len(available)==1 and calls is None:return available[0],None
    if calls is None:return None,'OBSERVE_CANDIDATES'
    hit=[n for n in available if calls.get(n,0)>0]
    if not hit:return None,'REQUEST_NOT_TRIGGERED'
    if site in hit:return site,None
    if len(hit)!=1:return None,'AMBIGUOUS_TARGET'
    return hit[0],None

def policy(spec,seen):
    i=spec['row']
    problems=list(seen.get('missing',[]))
    drift=[n for n,h in spec['files'].items() if seen['files'].get(n)!=h]+list(seen.get('overrides',[]))
    auto=list(seen.get('adaptations',[]))
    for k,v in spec.get('expected',{}).items():
        if seen.get(k)!=v:
            if k=='site' and seen.get(k):auto.append('site')
            else:drift.append(k)
    if seen.get('blocked'):problems+=seen['blocked']
    if i in PERSIST and seen.get('snapshot') is False:problems.append('SNAPSHOT_NOT_AVAILABLE')
    if i in KV and seen.get('cache_private') is False:problems.append('SHARED_OR_UNKNOWN_CACHE')
    if i==38 and seen.get('collective_safe') is False:problems.append('GROUP_OR_ABI_UNVERIFIED')
    level=3 if problems else 2 if drift else 1 if auto else 0
    return dict(route=LEVELS[level],missing=problems,differences=sorted(set(drift)),adaptations=sorted(set(auto)),
                alternative=spec['alternative'])

def stages(route):
    if route==LEVELS[3]:return ()
    check(route in LEVELS,'UNKNOWN_ROUTE')
    return ('observe','trial','inject') if route==LEVELS[2] else ('observe','inject')

def reconcile(replies,ids):
    check(len(ids)==len(replies) and set(r['rank'] for r in replies)==set(ids),'MISSING_RANK')
    check(len(set(r['version'] for r in replies))==1,'DIFFERENT_ADAPTERS')
    if len({r.get('site') for r in replies})!=1:return LEVELS[3]
    return LEVELS[max(LEVELS.index(r['route']) for r in replies)]

def state_action(*,drained,removed,restored,idle,healthy,communication_ok=True):
    return 'CONTINUE' if all(v is True for v in (drained,removed,restored,idle,healthy,communication_ok)) else 'ISOLATE'

def coverage(model,manifest):
    """One static pass. No model invocation or write. Distinguish absent roles from absent code."""
    names=list(model.named_modules(remove_duplicate=False))
    result={}
    for key,entry in manifest.items():
        i=int(key)
        ref=entry.get('site')
        alternatives=[k for k,v in names if any(k.endswith(s) for s in entry.get('suffixes',()))]
        if ref and ref.startswith('@'):alternatives=[ref]
        if ref and ref not in alternatives:alternatives+=candidates(model,ref,i)
        result[key]=dict(count=len(alternatives),candidates=alternatives[:32],
                discovery=('ADAPTER_MISSING' if not entry.get('version') else
                           'CANDIDATES' if alternatives else 'TARGET_NOT_FOUND'),
                next=entry.get('alternative'))
    return result

def capture_candidates(worker,row,sites,op):
    """Read-only hooks are installed while the private runner is drained."""
    counts={}
    handles=[]
    if op=='start':
        check(not hasattr(worker,'_track18') and not hasattr(worker,'_qkv17'),'OBSERVER_BUSY')
        try:
            for site in sites:
                obj=worker.model_runner.model.get_submodule(site)
                def record(module,args,out,name=site):
                    counts[name]=counts.get(name,0)+1
                handles.append(obj.register_forward_hook(record))
            worker._track18=(row,handles,counts)
        except Exception:
            for h in handles:h.remove()
            raise
    else:
        owner,handles,counts=worker._track18
        check(owner==row,'OBSERVER_OWNER')
        for h in handles:h.remove()
        del worker._track18
    return dict(rank=int(worker.rank),counts=counts,idle=not hasattr(worker,'_track18'))
