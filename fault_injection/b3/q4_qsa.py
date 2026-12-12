"""Single-request QSA provider for the reviewed unfused Qwen4 A2 branch."""
from functools import partial
from .q4_state import check,digest

SITE='language_model.model.layers.3.self_attn'
SOURCE='41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f'
READERS={'key':'GBSA.K','value':'GBSA.V','raw':'next_compression.LightningIndexerV2.GBSA',
         'compressed':'LightningIndexerV2.GBSA'}
TRIALS={'q4.qsa.'+mode+'_zero':dict(row=0,kind='q4_state',handler='qsa_slot_zero',
    scope='qsa.layer3',component=mode,sharding='column_sharded') for mode in READERS}


def preflight(registry,definition,pairs):
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSAImpl,AscendQSAIndexer
    from vllm_ascend.models.qwen4_exp.capabilities import use_qsa_hotpath
    from .composition_gate import from_protocols, patterns_for_role, ADAPTERS
    (site,obj),=pairs
    check(site==SITE and obj.layer_name==SITE+'.attn' and not use_qsa_hotpath(),'UNFUSED_REQUIRED')
    idx=obj.indexer
    check(idx.raw_key_cache.prefix==SITE+'.indexer.raw_key_cache' and not idx.skip_topk
          and idx.compress_ratio==4 and idx.token_topk==2048,'INDEX_LAYOUT')
    refs=[]
    for owner,cls,methods in ((idx,AscendQSAIndexer,('_update_and_compress','_select')),
                              (obj.impl,AscendQSAImpl,('do_kv_cache_update','_dispatch_qsa'))):
        for method in methods:
            fn=getattr(owner,method)
            check(fn.__self__ is owner and fn.__func__ is getattr(cls,method),'METHOD_'+method)
            refs.append(registry.source(fn.__func__,expected=SOURCE))
    reader=READERS[definition['component']]
    rule=dict(protocols=[dict(producer='do_kv_cache_update' if reader.startswith('GBSA') else '_update_and_compress',
        consumers=[reader],source_evidence=refs,boundary='single_request_prefill',binding=site,recovery='drain_and_reset')])
    result=from_protocols(definition,rule,model_evidence=[registry.source(type(registry.model))],
        patterns=patterns_for_role(definition['scope']),adapters=ADAPTERS,
        sharing_proven=registry.runner.vllm_config.scheduler_config.max_num_seqs==1,
        targets_unique=registry.runner.compilation_config.static_forward_context[obj.layer_name] is obj)
    return dict(result,reader=reader)


def seq(t):
    return t.detach().cpu().reshape(-1).tolist()


def view(cache,slot):
    check(cache.ndim>=3 and cache.is_floating_point() and 0<slot//cache.shape[1]<len(cache),'PAGE')
    b,j=divmod(slot,cache.shape[1])
    v=cache[b,j]
    check(v.is_contiguous() and cache.stride(1)>=v.numel()
          and cache.stride(0)>=cache.shape[1]*cache.stride(1),'ROW_LAYOUT')
    return v


def slots_for(positions,blocks,size):
    check(positions and min(positions)>=0 and size>0 and len(blocks)>max(positions)//size,'BLOCKS')
    check(len(set(blocks))==len(blocks) and min(blocks)>0,'SHARED_BLOCK')
    return [blocks[p//size]*size+p%size for p in positions]


class QSA:
    def __init__(self,runtime,obj):
        self.r=runtime
        self.obj=obj
        self.idx=obj.indexer
        self.owner=runtime.owner,runtime.generation
        self.mode=runtime.recipe['component']
        self.seen=set()
        self.pending=None
        self.scheduled=None

    def invoke(self,original,method,*args,**kwargs):
        # Never replay a reader or swallow an exception from the real operator.
        r=self.r
        event=None
        if not r.failure and not r.daily_suspended:
            try:event=self.before(method,args,kwargs)
            except Exception as exc:self.fail(exc)
        result=original(*args,**kwargs)
        if event is not None and not r.failure:
            try:self.after(method,args,event,result)
            except Exception as exc:self.fail(exc)
        return result

    def fail(self,exc):
        self.r.failure=self.r.failure or type(exc).__name__+':'+str(exc)
        self.r.counts[0,2]+=1

    def write(self,target):
        r=self.r
        prior=target.clone()
        check(self.pending is None and bool(prior.isfinite().all().item())
              and bool(prior.count_nonzero().item()),'NO_UNIQUE_WRITE')
        target.zero_()
        r.counts[0,0]+=1
        check(not target.count_nonzero().item(),'ZERO_FAILED')
        r.effect_changes.observe(SITE,prior,target,frame=r.sequence,request_ids=r.request_ids,component=self.mode)
        self.pending=dict(mode=self.mode,frame=r.sequence,request=r.request_ids[0],
                          before=digest(prior),written=digest(target),address=target.data_ptr())

    def before(self,method,args,kw):
        r=self.r
        check(r.in_step and len(r.request_ids)==1 and (r.owner,r.generation)==self.owner,'OWNER')
        req,=r.request_ids
        n=r.state_scheduled[req]
        if method=='_update_and_compress':
            self.scheduled=None
            if req in self.seen and self.pending is None:return
            raw,cmp=args[2:4]
            check(raw.num_actual_tokens==n and not getattr(raw,'pcp_context',None)
                  and kw.get('pcp_payload') is None,'ROWS')
            check(seq(raw.token_to_req[:n])==[0]*n,'REQUEST_ROWS')
            pos=seq(raw.logical_positions[:n])
            ring=self.idx.raw_key_cache.key_cache
            compressed=self.idx.compressed_key_cache.kv_cache
            check(ring.shape[1]==4 and compressed.shape[1]==32,'PAGES')
            if req not in self.seen:
                check(self.pending is None and len(self.seen)<32 and n>2048 and n%4==3
                      and pos==list(range(n)),'PREFILL_TAIL')
                self.seen.add(req)
            else:
                check(self.mode=='raw' and n==1 and self.pending['request']==req
                      and self.pending['frame']+1==r.sequence and pos==[self.pending['position']+1],'READER_FRAME')
                prior=view(ring,self.pending['slot'])
                check(prior.data_ptr()==self.pending['address'] and digest(prior)==self.pending['written'],'RING_REUSED')
            rawblock=int(raw.block_table[0,0].item())
            ids=seq(raw.slot_mapping[:n])
            check(ids==[rawblock*4+p%4 if i>=n-4 else -1 for i,p in enumerate(pos)],'RING_MAPPING')
            if n==1:check(rawblock==self.pending['slot']//4,'RING_BLOCK_CHANGED')
            cp=[p//4 for p in pos if p%4==3]
            blocks=seq(cmp.block_table[0,:1+max(cp)//32])
            slots=slots_for(cp,blocks,32)
            check(seq(cmp.slot_mapping[:n])==[blocks[p//128]*32+(p//4)%32 if p%4==3 else -1 for p in pos],
                  'COMPRESSED_MAPPING')
            self.scheduled=dict(n=n,frame=r.sequence,request=req,last=pos[-1],raw_slot=ids[-1],
                                compressed=slots[0],compressed_ptr=compressed.data_ptr(),logical=pos)
            return self.scheduled
        e=self.scheduled
        if e is None:return
        check(e['frame']==r.sequence and e['request']==req and e['n']==n,'SCHEDULE_CHANGED')
        if method=='_select':
            check(kw.get('main_key_cache') is None and kw.get('main_value_cache') is None,'FUSED')
            c=self.idx.compressed_key_cache.kv_cache
            slot=e['compressed']
            check(c.data_ptr()==e['compressed_ptr'] and slot//32==int(args[1].block_table[0,e['last']//128 if n==1 else 0].item()),'COMPRESSED_READER')
            target=view(c,slot)
            check(digest(target)==e['compressed_sha'],'COMPRESSED_CHANGED')
            if self.mode=='compressed':
                self.write(target)
                self.pending.update(slot=slot,position=0)
        elif method=='do_kv_cache_update':
            check(args[0] is self.obj and kw.get('source_row_map') is None,'STORE_LAYER')
        elif method=='_dispatch_qsa':
            obj,_,cache,meta,_,rows,logical,_=args
            check(obj is self.obj and meta.num_actual_tokens==n and seq(rows[:n])==[0]*n
                  and seq(logical[:n])==e['logical'],'DISPATCH')
            k,v=cache
            check(e['ptr']==[k.data_ptr(),v.data_ptr()] and k.shape[1]==v.shape[1]==128,'MAIN_CACHE')
            blocks=seq(meta.block_table[0,:1+e['last']//128])
            slots=slots_for(e['logical'],blocks,128)
            check(slots==seq(meta.slot_mapping[:n])==e['stored'],'MAIN_SLOT')
            compact=obj.topk_indices_buffer[:n,:515]
            check(compact.data_ptr()==e['selection_ptr'] and digest(compact)==e['selection'],'LIGHTNING_JOIN')
            if self.mode in ('key','value'):
                check(e['last'] in seq(compact[n-1,-3:]),'NOT_SELECTED')
                pair=[view(t,slots[-1]) for t in cache]
                check([digest(t) for t in pair]==e['writer_sha'],'MAIN_OVERWRITTEN')
                idx=int(self.mode=='value')
                self.write(pair[idx])
                check(digest(pair[1-idx])==e['writer_sha'][1-idx],'SIBLING_CHANGED')
                self.pending.update(slot=slots[-1],position=e['last'],source=e['writer_sha'][idx])
        return e

    def after(self,method,args,e,result):
        n=e['n']
        if method=='_update_and_compress':
            c=self.idx.compressed_key_cache.kv_cache
            e['compressed_sha']=digest(view(c,e['compressed']))
            if self.mode=='raw':
                if n>1:
                    raw=self.idx.raw_key_cache
                    target=view(raw.key_cache,e['raw_slot'])
                    pos=raw.rope_position_cache
                    b,j=divmod(e['raw_slot'],4)
                    rope=digest(pos[b,j]) if pos is not None else None
                    self.write(target)
                    check(rope is None or digest(pos[b,j])==rope,'POSITION_CHANGED')
                    self.pending.update(slot=e['raw_slot'],position=e['last'],rope=rope)
                    self.scheduled=None  # reader is the next step, not this selection
                else:
                    self.pending.update(compression_slot=e['compressed'],compression_sha=e['compressed_sha'])
        elif method=='_select':
            compact=result[:n,:515]
            check(compact.shape==(n,515),'SELECTION_SHAPE')
            e.update(selection=digest(compact),selection_ptr=compact.data_ptr())
        elif method=='do_kv_cache_update':
            _,k,v,cache,mapping=args
            slots=seq(mapping[:n])
            source=[digest(t[n-1]) for t in (k,v)]
            check([digest(view(t,slots[-1])) for t in cache]==source,'MAIN_WRITER')
            e.update(stored=slots,writer_sha=source,ptr=[t.data_ptr() for t in cache])
        elif method=='_dispatch_qsa':
            check(self.pending is not None and self.pending['request']==e['request'],'NO_PENDING')
            check(result is not None and result.shape[0]>=n,'GBSA_INCOMPLETE')
            self.pending.update(reader=READERS[self.mode],selection=e['selection'],
                reader_frame=e['frame'],output=digest(result[n-1]))
            self.r.state_events.append(self.pending)
            self.r.counts[0,1]+=1
            self.pending=self.scheduled=None

    def install(self):
        for obj,methods in ((self.idx,('_update_and_compress','_select')),
                            (self.obj.impl,('do_kv_cache_update','_dispatch_qsa'))):
            for name in methods:
                self.r._pin(obj,name,partial(self.invoke,getattr(obj,name),name))
