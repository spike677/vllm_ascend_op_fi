"""Read-only rank discovery. Hooks only describe metadata and never return a replacement."""
import os,traceback
from collections import Counter
import torch
from vllm.distributed.parallel_state import get_tp_group,get_ep_group

def describe(t):
    if isinstance(t,(tuple,list)):
        return [describe(v) for v in t]
    if not isinstance(t,torch.Tensor):
        return type(t).__name__
    fmt=None
    if t.device.type=='npu':
        try:
            import torch_npu
            fmt=int(torch_npu.get_npu_format(t))
        except (RuntimeError,AttributeError,TypeError):pass
    return dict(dtype=str(t.dtype).split('.')[-1],device=t.device.type,shape=list(t.shape),
                stride=list(t.stride()),contiguous=t.is_contiguous(),format=fmt,
                nz=fmt==29,transpose=t.dim()>1 and t.stride(-2)==1 and t.stride(-1)>1,
                storage=t.untyped_storage().nbytes(),offset=t.storage_offset())

def require(ok,code):
    if not ok:raise ValueError(code)

def inspect_env(self):
    from .position_groups import collect
    cfg=self.model_runner.vllm_config
    require(__debug__ and os.environ.get('DCAT_POSITION_ADMIN') in ('discover','trial','dummy-tp2'),
            'ADMIN_MODE_REQUIRED')
    geometry=collect(self.model_runner)
    require(geometry['rank']==int(self.rank),'RANK_DISAGREEMENT')
    model=cfg.model_config
    family=getattr(model.hf_text_config,'model_type',None) or type(self.model_runner.model).__name__
    return family,geometry


def features(m):
    def scalar(obj,field):
        value=getattr(obj,field,None)
        if type(value) in (str,int,float,bool):return value
        return None
    idx=getattr(m,'indexer',None)
    quant=getattr(m,'quant_method',None)
    attrs={x:scalar(m,x) for x in ('num_heads','head_dim','num_kv_heads','hidden_size','variance_epsilon',
               'input_size','output_size','num_experts','top_k','tp_size','tp_rank','num_experts_per_tok')}
    methods=[key for key in ('_apply_router_linear','_select_experts','_update_and_compress','_select',
             'forward_oot','_forward_core','_forward_attention','get_kv_cache_spec','get_state_shape',
             'get_state_dtype','compute_logits') if callable(getattr(m,key,None))]
    return dict(hash_routing=scalar(m,'hash'),internal_router=scalar(getattr(m,'experts',None),'is_internal_router'),attributes={k:v for k,v in attrs.items() if v is not None},methods=methods,
                children=[k for k,_ in m.named_children()],
                quant_apply=callable(getattr(quant,'apply',None)),
                quant_impl=type(getattr(quant,'quant_method',None)).__name__,
                compressed=scalar(idx,'compress_ratio'),token_topk=scalar(idx,'token_topk'),
                has_expert_selection=callable(getattr(getattr(m,'routed_experts',None),'_select_experts',None)))


class Discovery:
    def census14(self,action):
        result=dict(rank=int(self.rank),pid=os.getpid())
        try:
            family,geometry=inspect_env(self)
            runner=self.model_runner
            model=runner.model
            result.update(family=family,geometry=geometry)
            if action=='start':
                assert not hasattr(self,'_dc14_obs')
                hooks,pins,events=[],[],{}
                self._dc14_obs=(hooks,pins,events)
                def record(key,t):
                    e=events.setdefault(key,dict(calls=0))
                    if not e['calls']:e['first']=describe(t)
                    e['forward_calls']=e.get('forward_calls',0)+1
                    e['calls']=max(e['forward_calls'],e.get('dispatch_calls',0))
                    e['last']=describe(t)
                def observer(key):
                    def note(mod,args,out):
                        if active:active[-1].leave(key)
                        record(key,out)
                        if 'input' not in events[key]:events[key]['input']=describe(args)
                    return note
                for name,m in model.named_modules():
                    def before(mod,args,kwargs,key=name):
                        if active:
                            active[-1].enter(key)
                            active[-1].score_input(key,kwargs.get('router_logits'))
                    hooks.append(m.register_forward_pre_hook(before,with_kwargs=True))
                    hooks.append(m.register_forward_hook(observer(name)))
                active=[]
                def bind(obj,k,name,output=False):
                    if not hasattr(obj,k) or not callable(getattr(obj,k)) or k in vars(obj):return
                    original=getattr(obj,k)
                    def observe(*args,**kwargs):
                        if name in ('@logits','@model','@sample') and not active:
                            from .position_products import Products
                            from .position_paths import step
                            steps=events.setdefault('@steps',dict(calls=0,items=[]))
                            steps['calls']+=1
                            context=dict(boundary=name,**step(runner))
                            if len(steps['items'])<64:steps['items'].append(context)
                            else:steps['truncated']=True
                            tracer=Products(model,events,describe,context)
                            active.append(tracer)
                            try:
                                with tracer:out=original(*args,**kwargs)
                            finally:active.pop()
                        else:
                            out=original(*args,**kwargs)
                            if active and k=='all_gather' and args:active[-1].consumed(args[0],k)
                        record(name,out if output else args[0] if args else tuple(kwargs.values()))
                        return out
                    setattr(obj,k,observe)
                    pins.append((obj,k,observe,original))
                bind(model,'forward','@model',True)
                bind(model,'compute_logits','@logits',True)
                bind(runner,'_sample','@sample')
                if not hasattr(runner,'_sample'):bind(runner,'sample','@sample')
                groups=[('tp',get_tp_group())]
                if runner.vllm_config.parallel_config.enable_expert_parallel:groups.append(('ep',get_ep_group()))
                for tag,g in groups:
                    for k in ('all_reduce','all_gather','reduce_scatter','all_to_all','dispatch','combine'):
                        bind(g,k,'@'+tag+'.'+k)
                        if g.device_communicator is not None:
                            bind(g.device_communicator,k,'@'+tag+'.device.'+k)
                return result
            assert action=='end'
            hooks,pins,events=self._dc14_obs
            for h in hooks:h.remove()
            for obj,k,fn,old in reversed(pins):
                assert vars(obj)[k] is fn
                delattr(obj,k)
                assert getattr(obj,k)==old
            del self._dc14_obs
            mods,params,kv={},{},{}
            ptr=Counter(p.data_ptr() for _,p in model.named_parameters(remove_duplicate=False))
            for key,m in model.named_modules():
                q=getattr(m,'quant_method',None)
                mods[key]=dict(cls=type(m).__module__+'.'+type(m).__qualname__,
                               features=features(m),quant=type(q).__name__,calls=events.get(key,{}).get('calls',0))
                for local,p in m.named_parameters(recurse=False):
                    name=(key+'.' if key else '')+local
                    params[name]=dict(describe(p),module=key,local=local,aliases=ptr[p.data_ptr()],
                        packing=str(getattr(p,'packed_factor',getattr(p,'_packed_factor',None))))
                t=getattr(m,'kv_cache',None)
                if t is not None:kv[key]=describe(t)
            from .position_products import aliases
            result.update(events=events,modules=mods,params=params,kv=kv,aliases=aliases(model),
                          cache_views=describe(getattr(runner,'kv_caches',None)),detached=True)
            from .position_paths import router_sites
            result['external_router_candidates']=router_sites(result)
        except Exception:result.update(error=traceback.format_exc()[-1200:])
        return result
