"""Qwen4 MoE router trial on the reviewed single-request path."""
from functools import partial
import hashlib
import inspect
from pathlib import Path
from .q4_state import check,digest

SITE='language_model.model.layers.0.mlp.experts'
TRIALS={'q4.row13.router_quant_noise':dict(row=13,kind='q4_state',handler='q4_router_noise',
    scope='moe.router.layer0',component='router',sharding='replicated')}
SOURCES={
    'ops/fused_moe/fused_moe.py':'a8201b73c54908c183b2647f70b0b7dc53bab3d84341f6a3b5a5a80f7e2c4666',
    'ops/fused_moe/routed_experts.py':'b8e1e8b222eca58de3edaa0a5f7f758b2d5bcee29538c096da7fe693f68a3147',
    'quantization/method_adapters.py':'ef51d0f5a15b59017ab802a0b3c2a77b79cc70490a4ff21ce341960947e74c42'}


def methods(obj):
    expert=obj.routed_experts
    return ((obj,'_apply_router_linear'),(expert,'_select_experts'),(expert.quant_method,'apply'))


def preflight(registry,definition,pairs):
    from .composition_gate import from_protocols,patterns_for_role,ADAPTERS
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
    from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
    (site,obj),=pairs
    check(site==SITE and obj.routed_experts.layer_name==site,'MOE_BINDING')
    refs=[]
    for (o,name),cls,(suffix,expected) in zip(methods(obj),
            (AscendMoERunner,AscendRoutedExperts,AscendFusedMoEMethod),SOURCES.items()):
        fn=getattr(o,name)
        check(fn.__self__ is o and fn.__func__ is getattr(cls,name),'MOE_METHOD')
        path=Path(inspect.getsourcefile(fn))
        check(path.as_posix().endswith('/vllm_ascend/'+suffix)
              and hashlib.sha256(path.read_bytes()).hexdigest()==expected,'MOE_SOURCE')
        refs.append(dict(path='vllm_ascend/'+suffix,sha256=expected))
    rule=dict(protocols=[dict(producer='_apply_router_linear',consumers=['_select_experts','apply'],
        boundary='prefill_router_logits',binding=site,recovery='remove_pins_drain_and_reset',source_evidence=refs)])
    return from_protocols(definition,rule,model_evidence=[registry.source(type(registry.model))],
        patterns=patterns_for_role(definition['scope']),adapters=ADAPTERS,sharing_proven=True,
        targets_unique=sum(m is obj for _,m in registry.model.named_modules())==1)


def stamp(t):
    return dict(shape=list(t.shape),dtype=str(t.dtype),ptr=t.data_ptr(),sha=digest(t))


class Router:
    def __init__(self,runtime,obj):
        self.r=runtime
        self.obj=obj
        self.active=None
        self.owner=runtime.owner,runtime.generation
        self.seen=set()

    def install(self):
        for obj,name in methods(self.obj):
            self.r._pin(obj,name,partial(self.invoke,getattr(obj,name),name))

    def check_step(self):
        r=self.r
        check(r.in_step and len(r.request_ids)==1 and (r.owner,r.generation)==self.owner,'MOE_OWNER')
        req,=r.request_ids
        n=r.state_scheduled[req]
        return req,n

    def transform(self,x):
        import torch
        req,n=self.check_step()
        if req in self.seen:return x
        check(self.active is None and 1<n<=8192 and len(self.seen)<32,'MOE_PREFILL')
        check(x.shape==(n,256) and x.dtype==torch.float32 and bool(x.isfinite().all().item()),'MOE_SCORES')
        scale=x.abs().amax(dim=-1,keepdim=True).clamp_min(1.e-7)/3
        changed=torch.round(x/scale)*scale
        check(bool((x!=changed).any().item()) and bool(changed.isfinite().all().item()),'MOE_ZERO_EFFECT')
        event=dict(request=req,rows=n,frame=self.r.sequence,mode='router',before=stamp(x),written=stamp(changed))
        self.r.effect_changes.observe(SITE,x,changed,frame=self.r.sequence,request_ids=[req],component='router')
        self.r.counts[0,0]+=1
        self.active=event
        self.seen.add(req)
        return changed

    def fail(self,exc):
        self.r.failure=self.r.failure or type(exc).__name__+':'+str(exc)
        self.r.counts[0,2]+=1

    def invoke(self,original,name,*args,**kwargs):
        r=self.r
        if r.failure or r.daily_suspended:return original(*args,**kwargs)
        if name=='_apply_router_linear':
            x=original(*args,**kwargs)
            try:return self.transform(x)
            except Exception as exc:
                self.fail(exc)
                return x
        e=self.active
        if not e:return original(*args,**kwargs)
        try:
            check(self.check_step()==(e['request'],e['rows']) and r.sequence==e['frame'],'MOE_STEP')
            if name=='_select_experts':
                check('ids' not in e and stamp(kwargs['router_logits'])==e['written'],'MOE_SCORE_READER')
            else:
                check(kwargs['layer'] is self.obj.routed_experts and kwargs['x'].shape[0]==e['rows']
                      and stamp(kwargs['topk_ids'])==e['ids'] and stamp(kwargs['topk_weights'])==e['weights'],
                      'MOE_DISPATCH')
        except Exception as exc:self.fail(exc)
        result=original(*args,**kwargs)
        if r.failure:return result
        try:
            if name=='_select_experts':
                w,i=result
                check(w.shape==i.shape==(e['rows'],8) and bool(((i>=0)&(i<256)).all().item())
                      and bool(w.isfinite().all().item()),'MOE_TOPK')
                e.update(ids=stamp(i),weights=stamp(w),first_topk=i[0].cpu().tolist())
            else:
                check(result.routed_out.shape==(e['rows'],2048),'MOE_OUTPUT')
                e.update(output=stamp(result.routed_out),reader='AscendFusedMoEMethod.apply',reader_frame=r.sequence)
                r.state_events.append(e)
                r.counts[0,1]+=1
                self.active=None
        except Exception as exc:self.fail(exc)
        return result
