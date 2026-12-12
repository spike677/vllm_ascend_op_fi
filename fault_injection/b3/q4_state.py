"""Opt-in GDN state trial. One live request, one slot and first decode only."""
import hashlib
import os

IMAGE='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
MODEL='cac49aa8fbd2fbfb520a6346bba150b469100e5261bd783b82bff72afeae3e3d'
GDN='e9e31f8b5c4a39555571beb8460a3b5b50aeb9fb64cc7ab549cdbf2b8192ab40'
SITE='language_model.model.layers.0.linear_attn'
TRIALS={'q4.gdn.'+m+'_zero':dict(row=0,kind='q4_state',handler='gdn_slot_zero',
    scope='gdn.layer0',component=m,sharding='column_sharded') for m in ('conv','ssm')}


def check(value,code):
    if not value:raise ValueError('Q4_STATE_'+code)


def resolve(runtime,definition):
    from .daily_policy import enabled
    config=runtime.runner.vllm_config
    par=config.parallel_config
    check(enabled(runtime) and os.environ.get('DCAT_B3_AUTHORITY')=='dedicated-candidate'
          and os.environ.get('DCAT_QWEN4_STATE_TRIAL')=='single-request-v1'
          and os.environ.get('DCAT_MODEL_ARTIFACT_MANIFEST_SHA256')==MODEL
          and runtime.component_registry.image_digest==IMAGE,'SCOPE')
    check(tuple(runtime.control_members)==(0,1) and tuple(runtime.group.members)==(0,1)
          and par.tensor_parallel_size==2 and par.pipeline_parallel_size==par.data_parallel_size==1
          and par.prefill_context_parallel_size==par.decode_context_parallel_size==1,'GROUP')
    check(config.model_config.enforce_eager and not config.cache_config.enable_prefix_caching
          and config.speculative_config is None and config.scheduler_config.max_num_seqs==1,'CONFIG')
    if definition['scope']=='moe.router.layer0':
        from .q4_router import SITE as gate
        return [(gate,runtime.modules[gate])]
    if definition['scope']=='qsa.layer3':
        from .q4_qsa import SITE as layer
        return [(layer,runtime.modules[layer])]
    obj=runtime.runner.compilation_config.static_forward_context[SITE]
    check(runtime.modules.get(SITE) is obj and obj.prefix==SITE,'BINDING')
    return [(SITE,obj)]


def preflight(registry,definition,pairs):
    if definition['scope']=='moe.router.layer0':
        from .q4_router import preflight as router
        return router(registry,definition,pairs)
    if definition['scope']=='qsa.layer3':
        from .q4_qsa import preflight as qsa
        return qsa(registry,definition,pairs)
    from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention as G
    from .composition_gate import from_protocols, patterns_for_role, ADAPTERS
    (site,obj),=pairs
    core=obj._forward_core
    check(site==SITE and core.__self__ is obj and core.__func__ is G._forward_core,'CORE')
    src=registry.source(core.__func__,expected=GDN)
    check(src['path'].endswith('attention/gdn.py'),'SOURCE')
    mode=definition['component']
    reader={'conv':'causal_conv1d_update','ssm':'recurrent_gated_delta_rule'}[mode]
    rule=dict(protocols=[dict(producer='prefill.'+mode,consumers=[reader],source_evidence=[src],
        boundary='first_decode.state_indices',binding=site,recovery='drain_and_reset')])
    result=from_protocols(definition,rule,model_evidence=[registry.source(type(registry.model))],
        patterns=patterns_for_role(definition['scope']),adapters=ADAPTERS,
        sharing_proven=registry.runner.vllm_config.scheduler_config.max_num_seqs==1,
        targets_unique=registry.runner.compilation_config.static_forward_context[site] is obj)
    return dict(result,reader=reader,method=core.__func__.__qualname__)


def digest(t):
    import torch
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def index(x):
    import torch
    check(x.numel()==1 and x.dtype in (torch.int32,torch.int64),'STATE_INDEX')
    return int(x.item())


def views(obj,slot):
    import torch
    conv,ssm=obj.kv_cache[:2]
    check(0<slot<min(len(conv),len(ssm)),'NON_PRIVATE_SLOT')
    a,b=conv[slot],ssm[slot]
    check(a.shape==(3,4096) and b.shape==(16,128,128)
          and a.dtype==torch.bfloat16 and b.dtype==torch.float32,'GEOMETRY')
    check(all(v.is_contiguous() and base.stride(0)>=v.numel()
              for base,v in ((conv,a),(ssm,b))),'STRIDE')
    lo,hi=sorted((v.data_ptr(),v.numel()*v.element_size()) for v in (a,b))
    check(lo[0]+lo[1]<=hi[0],'OVERLAP')
    return a,b


class Chain:
    def __init__(self,rt,obj):
        self.rt,self.obj=rt,obj
        self.mode=rt.recipe['component']
        self.seen=set()
        self.request=None
        self.wrote=False
        self.owner=(rt.owner,rt.generation)

    def enter(self,meta):
        r=self.rt
        check(r.in_step and len(r.request_ids)==1 and (r.owner,r.generation)==self.owner,'REQUEST')
        req=r.request_ids[0]
        n=r.state_scheduled[req]
        check(n>0 and meta.num_spec_decodes==0,'SPEC')
        slot=index(meta.non_spec_state_indices_tensor)
        a,b=views(self.obj,slot)
        ptr=[a.data_ptr(),b.data_ptr()]
        event=dict(request=req,frame=r.sequence,tokens=n,slot=slot,ptr=ptr,mode=self.mode)
        if meta.num_prefills==1 and meta.num_decodes==0:
            check(n>1 and req not in self.seen and len(self.seen)<32,'PREFILL')
            self.seen.add(req)
            self.request=req
            self.wrote=False
            self.slot,self.ptr=slot,ptr
            return dict(event,phase='prefill')
        check(meta.num_prefills==0 and meta.num_decodes==1 and n==1 and self.request==req
              and self.slot==slot and self.ptr==ptr,'SLOT_CHANGED')
        if self.wrote:return None
        check(self.ready_frame+1==r.sequence,'FRAME')
        check(index(meta.non_spec_decode_metadata.causal_conv1d.cache_indices)==slot,'CONV_READER_INDEX')
        before=[digest(a),digest(b)]
        check(before==self.ready,'STATE_CHANGED')
        i=int(self.mode=='ssm')
        target=(a,b)[i]
        prior=target.clone()
        check(bool(prior.isfinite().all().item()) and bool(prior.count_nonzero().item()),'NO_FINITE_CHANGE')
        self.wrote=True
        target.zero_()
        r.counts[0,0]+=1
        written=[digest(a),digest(b)]
        check(written[1-i]==before[1-i] and written[i]!=before[i] and not target.count_nonzero().item(),'WRITE')
        r.effect_changes.observe(SITE,prior,target,frame=r.sequence,request_ids=r.request_ids,component=self.mode)
        return dict(event,phase='first_decode',before=before,written=written,reader_index=slot)

    def leave(self,event,output):
        a,b=views(self.obj,event['slot'])
        check([a.data_ptr(),b.data_ptr()]==event['ptr'],'STORAGE_CHANGED')
        after=[digest(a),digest(b)]
        if event['phase']=='prefill':
            self.ready,self.ready_frame=after,event['frame']
        else:
            i=int(self.mode=='ssm')
            check(after[i]!=event['written'][i],'MISSING_RECURRENT_UPDATE')
            check(output is not None and output.shape[0]>=1,'OUTPUT')
            event.update(output=digest(output[:1]),reader=('causal_conv1d_update','recurrent_gated_delta_rule')[i])
            self.rt.counts[0,1]+=1
        self.rt.state_events.append(dict(event,after=after))

    def fail(self,error):
        self.rt.failure=self.rt.failure or type(error).__name__+':'+str(error)
        self.rt.counts[0,2]+=1

    def call(self,original,*args,**kwargs):
        from vllm.forward_context import get_forward_context
        event=None
        if not self.rt.failure and not self.rt.daily_suspended:
            try:event=self.enter(get_forward_context().attn_metadata[self.obj.prefix])
            except Exception as error:self.fail(error)
        result=original(*args,**kwargs)
        if event is not None:
            try:
                out=kwargs.get('norm_scatter_out')
                if out is None:out=args[3] if len(args)>3 else kwargs.get('core_attn_out')
                self.leave(event,out)
            except Exception as error:self.fail(error)
        return result


def activate(runtime,pairs):
    from functools import partial
    check(resolve(runtime,runtime.recipe)[0][1] is pairs[0][1],'BINDING_CHANGED')
    proof=preflight(runtime.component_registry,runtime.recipe,pairs)
    check(proof['eligible_for_role_trial'],'PREFLIGHT')
    obj=pairs[0][1]
    runtime.state_events=[]
    if runtime.recipe['scope']=='moe.router.layer0':
        from .q4_router import Router
        return Router(runtime,obj).install()
    if runtime.recipe['scope']=='qsa.layer3':
        from .q4_qsa import QSA
        return QSA(runtime,obj).install()
    chain=Chain(runtime,obj)
    runtime._pin(obj,'_forward_core',partial(chain.call,obj._forward_core))
