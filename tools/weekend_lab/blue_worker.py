import os,hashlib,inspect,functools
from demoncat.runtime.vllm_ascend.worker_extension.b3_extension import B3Extension

def digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(__import__('torch').uint8).numpy().tobytes()).hexdigest()

def seq(x):return x.detach().cpu().reshape(-1).tolist()

def info(t):
    return dict(shape=list(t.shape),dtype=str(t.dtype),ptr=t.data_ptr(),sha=digest(t))

class Trial:
    def __init__(self,r,mode):
        self.r=r;self.mode=mode;self.events=[];self.pins=[];self.step=0
        self.first={};self.req=None;self.wrote=False
    def pin(self,owner,key,fn):
        old=getattr(owner,key);present=key in vars(owner)
        @functools.wraps(old)
        def wrapped(*a,**kw):return fn(old,*a,**kw)
        self.pins.append((owner,key,old,present,wrapped));setattr(owner,key,wrapped)
    def remove(self):
        for obj,key,old,had,new in reversed(self.pins):
            assert getattr(obj,key) is new,key
            if had:setattr(obj,key,old)
            else:delattr(obj,key)
        self.pins.clear()
    def target(self,kind,o):
        return self.first.setdefault(kind,id(o))==id(o)
    def note(self,kind,**kw):
        self.events.append(dict(kind=kind,request=self.req,step=self.step,**kw))
    def execute(self,old,*a,**kw):
        sched=a[0] if a else kw.get('scheduler_output')
        counts=getattr(sched,'num_scheduled_tokens',{})
        if not counts:return old(*a,**kw)
        assert len(counts)==1
        self.step+=1;self.req=next(iter(counts));self.n=int(counts[self.req])
        self.note('scheduled',tokens=self.n)
        return old(*a,**kw)
    def alter(self,t,mode):
        before=info(t)
        if not self.wrote and self.mode==mode:
            assert t.is_floating_point() and self.req
            t.zero_();self.wrote=True
        return dict(before=before,after=info(t))
    def core(self,old,obj,*a,**kw):
        if obj is not self.gdn_target:return old(obj,*a,**kw)
        from vllm.forward_context import get_forward_context
        meta=get_forward_context().attn_metadata[obj.prefix]
        ids=seq(meta.non_spec_state_indices_tensor)
        if len(ids)!=1 or ids[0]<0 or meta.num_spec_decodes!=0:
            self.note('gdn_not_unique',ids=ids);return old(obj,*a,**kw)
        slot=ids[0];conv,ssm=obj.kv_cache[:2]
        before=[info(x[slot]) for x in (conv,ssm)]
        fields={}
        if self.step==2:
            if slot!=getattr(self,'gdn_slot',None):
                self.note('slot_changed',slot=slot);return old(obj,*a,**kw)
            fields=dict(conv=self.alter(conv[slot],'conv'),ssm=self.alter(ssm[slot],'ssm'))
        self.gdn_slot=slot
        out=old(obj,*a,**kw)
        t=a[3] if len(a)>3 else kw['core_attn_out']
        if kw.get('norm_scatter_out') is not None:t=kw['norm_scatter_out']
        self.note('gdn',layer=obj.prefix,slot=slot,before=before,injection=fields,
            output=info(t[:self.n]),after=[info(x[slot]) for x in (conv,ssm)])
        return out
    def store(self,old,obj,layer,key,value,kv_cache,slot_mapping,**kw):
        result=old(obj,layer,key,value,kv_cache,slot_mapping,**kw)
        if self.target('main',layer):
            k,v=kv_cache;slots=seq(slot_mapping[:self.n])
            b,j=divmod(slots[-1],k.shape[1])
            if slots[-1]>=0:
                self.note('store',k=k.data_ptr(),v=v.data_ptr(),slot=slots[-1],
                    source=[digest(t[self.n-1]) for t in (key,value)],written=[digest(t[b,j]) for t in (k,v)])
        return result
    def index_write(self,old,obj,token_k,positions,raw_metadata,compressed_metadata,**kw):
        out=old(obj,token_k,positions,raw_metadata,compressed_metadata,**kw)
        if not self.target('idx',obj):return out
        raw=obj.raw_key_cache;cache=raw.key_cache
        ids=seq(raw_metadata.slot_mapping[:self.n]);cs=seq(compressed_metadata.slot_mapping[:self.n])
        self.ratio=obj.compress_ratio
        self.cslots=[s for s in cs if s>=0]
        index=raw_metadata.num_actual_tokens-1
        if len(ids)>index>=0 and ids[index]>=0:
            b,j=divmod(ids[index],cache.shape[1])
            pos=raw.rope_position_cache
            before_pos=digest(pos[b,j]) if pos is not None else None
            data=self.alter(cache[b,j],'raw')
            self.note('ring',slot=ids[index],fields=data,position_before=before_pos,position_after=digest(pos[b,j]) if pos is not None else None)
        if self.cslots:
            c=obj.compressed_key_cache.kv_cache
            b,j=divmod(self.cslots[-1],c.shape[1])
            self.note('compression',ptr=c.data_ptr(),slot=self.cslots[-1],sha=digest(c[b,j]))
        self.note('index_write',layer=raw.prefix,ratio=self.ratio,raw_slots=ids,compressed_slots=cs,
            rows=seq(raw_metadata.token_to_req[:self.n]),logical=seq(raw_metadata.logical_positions[:self.n]),
            raw_shape=list(cache.shape),compressed_shape=list(obj.compressed_key_cache.kv_cache.shape),
            raw_blocks=seq(raw_metadata.block_table[0,:8]),compressed_blocks=seq(compressed_metadata.block_table[0,:8]))
        return out
    def select(self,old,obj,query,metadata,out,**kw):
        if not self.target('idx',obj):return old(obj,query,metadata,out,**kw)
        c=obj.compressed_key_cache.kv_cache
        fields={}
        if self.step==1 and self.n>=obj.compress_ratio:
            block=int(metadata.block_table[0,0].item())
            assert 0<=block<c.shape[0] and block*c.shape[1] in self.cslots
            fields=dict(block=block,key=self.alter(c[block,0],'compressed'))
        result=old(obj,query,metadata,out,**kw)
        width=obj.token_topk//obj.compress_ratio+obj.compress_ratio-1
        self.note('selection',compact=info(result[:self.n,:width]),last=seq(result[self.n-1,:width]))
        self.note('lightning',fused=kw.get('main_key_cache') is not None,cache=c.data_ptr(),
            fields=fields,selected=info(result),last=seq(result[self.n-1])[:64],topk=obj.token_topk)
        return result
    def main(self,old,obj,layer,query,kv_cache,attn_metadata,output,token_to_req,logical_positions,seq_lens):
        if not self.target('main',layer):
            return old(obj,layer,query,kv_cache,attn_metadata,output,token_to_req,logical_positions,seq_lens)
        k,v=kv_cache
        n=attn_metadata.num_actual_tokens
        slots=seq(attn_metadata.slot_mapping[:n]);logical=seq(logical_positions[:n]);rows=seq(token_to_req[:n])
        assert n==self.n and set(rows)=={0}
        size=v.shape[1];blocks=seq(attn_metadata.block_table[0,:1+max(logical)//size])
        assert slots==[blocks[p//size]*size+p%size for p in logical]
        b,j=divmod(slots[-1],size)
        assert b>=0 and b<v.shape[0]
        fields=dict(key=self.alter(k[b,j],'key'),value=self.alter(v[b,j],'value'))
        result=old(obj,layer,query,kv_cache,attn_metadata,output,token_to_req,logical_positions,seq_lens)
        self.note('gbsa',layer=layer.layer_name,slots=slots,rows=rows,logical=logical,blocks=blocks,
            page=size,k=k.data_ptr(),v=v.data_ptr(),fields=fields,output=info(output[:n]),
            selected=info(layer.topk_indices_buffer[:n]),
            compact=info(layer.topk_indices_buffer[:n,:layer.indexer.token_topk//layer.indexer.compress_ratio+layer.indexer.compress_ratio-1]))
        return result
    def gate(self,old,obj,*a,**kw):
        import torch
        x=old(obj,*a,**kw)
        if not self.target('router',obj):return x
        assert x.is_floating_point() and x.ndim==2
        if 'expert' not in vars(self):
            self.expert=obj.routed_experts
            self.pin(self.expert.quant_method,'apply',self.dispatch)
        before=info(x)
        if self.mode=='router' and not self.wrote:
            scale=x.abs().amax(dim=-1,keepdim=True).clamp_min(1.e-7)/3
            x=torch.round(x/scale)*scale;self.wrote=True
        self.note('gate',producer=old.__name__,layer=str(getattr(self.expert,'layer_name','')),before=before,after=info(x))
        return x
    def dispatch(self,old,*a,**kw):
        ret=old(*a,**kw)
        if kw.get('layer') is self.expert:
            self.note('dispatch',indices=info(kw['topk_ids']),weights=info(kw['topk_weights']),
                routed=info(ret.routed_out),rows=int(kw['x'].shape[0]))
        return ret
    def observe_expert(self,old,obj,*a,**kw):
        if obj is not getattr(self,'expert',None):return old(obj,*a,**kw)
        ret=old(obj,*a,**kw)
        if old.__name__=='_select_experts':
            w,i=ret
            self.note('topk',scores=info(kw['router_logits']),ids=seq(i[0]),indices=info(i),weights=info(w))
        else:
            import torch
            self.note('routed',reader=type(obj.quant_method).__name__,output=info(ret if torch.is_tensor(ret) else ret[0]))
        return ret
    def install(self):
        from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention as G
        from vllm_ascend.models.qwen4_exp.qsa import AscendQSAImpl as A, AscendQSAIndexer as I
        from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner as R
        from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts as E
        self.pin(self.r.runner,'execute_model',self.execute)
        from vllm_ascend.patch.worker.patch_qwen3_5 import _GDN_PATCH_TARGET
        from vllm_ascend.models.qwen4_exp.capabilities import use_qsa_hotpath
        layers=[obj for name,obj in self.r.runner.compilation_config.static_forward_context.items() if name.endswith('.linear_attn')]
        assert layers
        self.gdn_target=layers[0]
        impl=self.gdn_target._forward_core
        assert impl.__func__ is G._forward_core and impl.__self__ is self.gdn_target
        self.note('binding',gdn=type(self.gdn_target).__qualname__,patch=_GDN_PATCH_TARGET.__qualname__,
            method=impl.__func__.__qualname__,hotpath=use_qsa_hotpath())
        self.pin(type(self.gdn_target),'_forward_core',self.core)
        self.pin(A,'do_kv_cache_update',self.store)
        self.pin(I,'_update_and_compress',self.index_write)
        self.pin(I,'_select',self.select)
        self.pin(A,'_dispatch_qsa',self.main)
        for k in ('_compute_router_logits','_apply_router_linear'):self.pin(R,k,self.gate)
        for k in ('_select_experts','forward_impl'):self.pin(E,k,self.observe_expert)

class BlueExtension(B3Extension):
    def demoncat_b3(self,action,payload=None):
        reply=B3Extension.demoncat_b3(self,action,payload)
        if os.getenv('BLUE_LAB_MODE')=='--blue-force-trial' and action in ('enable','evidence','clean','request_state_reset','measurement'):
            import json
            r=self._b3_candidate
            evidence=reply.get('value',{}).get('requests',{}) if action=='evidence' else {}
            row=dict(action=action,rank=r.rank,owner=r.owner,sequence=r.sequence,measurement=r.measurement,
                     requested=(payload or {}).get('request_id'),scheduled=list(r.request_ids),
                     recent=list(r.logits)[-3:],returned=list(evidence),success=reply.get('ok'),reason=reply.get('code'))
            with open('/evidence/request-join-%d.jsonl'%r.rank,'a') as f:f.write(json.dumps(row)+'\n')
        return reply

    def _b3_runtime(self):
        initial=not hasattr(self,'_b3_candidate')
        mode=os.getenv('BLUE_LAB_MODE')
        if initial and mode in ('--blue-force-trial','--blue-holdout'):
            import lab_registry
            lab_registry.setup(mode)
        r=B3Extension._b3_runtime(self)
        if initial and mode=='--blue-glm-sampling':
            import lab_sampler
            lab_sampler.install(r)
        return r
    def blue_state(self,action):
        if os.getenv('BLUE_LAB_MODE')!='--blue-state-trial':raise ValueError('LAB_DISABLED')
        r=self._b3_runtime()
        assert not r.in_step and r.owner is None and not r.quarantined
        if action=='detach':
            t=self._blue_session;t.remove();del self._blue_session
            return dict(rank=r.rank,boot=r.boot_id,events=t.events,wrote=t.wrote,pins=len(t.pins))
        assert action in ('control','key','value','raw','compressed','ssm','conv','router')
        assert not hasattr(self,'_blue_session')
        t=Trial(r,action)
        try:t.install()
        except Exception:
            t.remove();raise
        self._blue_session=t
        return dict(rank=r.rank,boot=r.boot_id,pins=len(t.pins))
