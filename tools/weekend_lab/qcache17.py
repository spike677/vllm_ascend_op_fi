"""Qwen4 layer 3. Bind the existing GBSA writer and reader on a single private prefill."""
import hashlib,inspect
from pathlib import Path
import torch
from routing_probe import digest
from fault_injection.b3.q4_qsa import SOURCE,SITE,seq,view,slots_for

def destination(mapping,n,mode):
    slots=seq(mapping[:n])
    if n<3 or len(slots)!=n or len(set(slots))!=n or min(slots)<128:
        raise ValueError('INVALID_SINGLE_SEQUENCE_MAPPING')
    x,y=slots[-2:]
    if y!=x+1 or y//128!=x//128:raise ValueError('REQUIRE_ADJACENT_PRIVATE_SLOTS')
    if mode!=40:return mapping
    alt=mapping.clone()
    alt[n-2],alt[n-1]=y,x
    return alt

def rounded(key):
    x=key.float()
    step=x.abs().amax(dim=-1,keepdim=True)/127
    if not torch.all(torch.isfinite(step)&(step>0)).item():raise ValueError('INVALID_KEY_SCALE')
    q=torch.round(x/step).clamp(-127,127)
    result=(q*step).to(key.dtype)
    # Include final BF16 store. Check the reloaded tensor against this byte image too.
    if not torch.all((x-result.float()).abs()<=step).item():raise ValueError('ROUNDTRIP_OUTSIDE_STEP')
    return result

def install(m,ev,pins,mode,live):
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSAImpl
    from vllm_ascend.models.qwen4_exp.capabilities import use_qsa_hotpath
    from vllm.forward_context import get_forward_context
    assert mode in (14,40,41)
    assert ev['site']==SITE and m.layer_name==SITE+'.attn' and not use_qsa_hotpath()
    assert isinstance(m.impl,AscendQSAImpl) and not m.indexer.skip_topk
    assert hashlib.sha256(Path(inspect.getfile(AscendQSAImpl)).read_bytes()).hexdigest()==SOURCE
    assert m.indexer.compress_ratio==4 and m.indexer.token_topk==2048
    pending={}
    def prepare(layer,key,value,kv_cache,slot_mapping,**kw):
        n=key.shape[0]
        assert not pending and layer is m and kw.get('source_row_map') is None
        assert key.shape==value.shape==(n,1,256) and key.dtype==value.dtype==torch.bfloat16
        meta=get_forward_context().attn_metadata
        if isinstance(meta,list):meta=meta[0]
        main,side=meta[layer.layer_name],meta[m.indexer.raw_key_cache.prefix]
        assert main.num_actual_tokens==side.num_actual_tokens==n and not getattr(side,'pcp_context',None)
        assert seq(side.token_to_req[:n])==[0]*n and seq(side.logical_positions[:n])==list(range(n))
        positions=list(range(n))
        slots=slots_for(positions,seq(main.block_table[0,:(n+127)//128]),128)
        assert seq(slot_mapping[:n])==slots==seq(main.slot_mapping[:n])
        assert len(kv_cache)==2 and all(tuple(u.shape[1:])==(128,1,256) for u in kv_cache)
        assert all(0<s//128<len(t) for t in kv_cache for s in slots[-2:])
        ids=seq(m.topk_indices_buffer[n-1,512:515])
        assert n-1 in ids and n-2 in ids
        original=[src[i].clone() for src in (key,value) for i in (-2,-1)]
        targets=[view(t,s) for t in kv_cache for s in slots[-2:]]
        assert all(t.shape==(1,256) and t.dtype==torch.bfloat16 for t in targets)
        assert len(set(t.data_ptr() for t in targets))==4
        mapping=destination(slot_mapping,n,mode)
        k,v=key,value
        if mode==14:
            k=key.clone()
            k[-1].copy_(rounded(key[-1]))
        if mode==41:
            v=value.clone()
            v[-1,:,-1].zero_()
        ref=[src[i].clone() for src in (k,v) for i in ((-1,-2) if mode==40 else (-2,-1))]
        if not live:k,v,mapping,ref=key,value,slot_mapping,original
        before=[digest(t) for t in original]
        written=[digest(t) for t in ref]
        delta=sum(int((x!=y).sum().item()) for x,y in zip(original,ref))
        record=dict(before=before,written=written,positions=positions[-2:],
            slots=slots[-2:],mapping=seq(mapping[n-2:n]),selected=ids,source=SOURCE,changed=delta)
        return k,v,mapping,dict(original=original,targets=targets,meta=main,n=n,record=record)
    def store(base,layer,key,value,kv_cache,slot_mapping,**kw):
        if key.shape[0]<3 or 'rejected' in ev:return base(layer,key,value,kv_cache,slot_mapping,**kw)
        try:k,v,mapping,item=prepare(layer,key,value,kv_cache,slot_mapping,**kw)
        except Exception as exc:
            import traceback
            ev['rejected']=traceback.format_exc()
            return base(layer,key,value,kv_cache,slot_mapping,**kw)
        ev['pending']=True
        pending.update(item)
        ev['calls']+=1
        result=base(layer,k,v,kv_cache,mapping,**kw)
        assert [digest(t) for t in item['targets']]==item['record']['written']
        delta=item['record']['changed']
        if delta:
            ev['writes']+=1
            ev['changed']+=delta
        return result
    def consume(base,*args,**kw):
        if not pending:return base(*args,**kw)
        layer,query,cache,meta,out,rows,logical,_=args
        n=pending['n']
        record=pending['record']
        targets=pending['targets']
        assert layer is m and meta is pending['meta'] and meta.num_actual_tokens==n
        assert seq(rows[:n])==[0]*n and seq(logical[:n])==list(range(n))
        assert seq(layer.topk_indices_buffer[n-1,512:515])==record['selected']
        assert [view(t,s).data_ptr() for t in cache for s in record['slots']]==[t.data_ptr() for t in targets]
        assert [digest(t) for t in targets]==record['written']
        result=base(*args,**kw)
        assert result.shape[0]>=n
        record['output']=digest(result[n-1])
        assert [digest(t) for t in targets]==record['written']
        if live:
            for t,b in zip(targets,pending['original']):t.copy_(b)
        record['restored']=[digest(t) for t in targets]
        assert record['restored']==record['before']
        ev['reads']+=1
        ev['steps'].append(record)
        pending.clear()
        ev['pending']=False
        return result
    pins.bind(m.impl,'do_kv_cache_update',store)
    pins.bind(m.impl,'_dispatch_qsa',consume)
