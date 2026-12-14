"""Rank-local inspection of an eager, dummy-only service. No tensor changes."""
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

def inspect_shards(runner,rank):
    cfg=runner.vllm_config
    pc,mc=cfg.parallel_config,cfg.model_config
    tp,ep=get_tp_group(),get_ep_group()
    require(pc.enable_expert_parallel and mc.enforce_eager and
            pc.pipeline_parallel_size==pc.data_parallel_size==1 and
            not cfg.scheduler_config.async_scheduling and not cfg.cache_config.enable_prefix_caching and
            not cfg.speculative_config and not cfg.lora_config,'CONFIG')
    require('model_runner_v1' in type(runner).__module__ or type(runner).__module__=='vllm_ascend.worker.v1.model_runner','NOT_V1')
    for group in (tp,ep):
        require(group.rank_in_group==rank==torch.distributed.get_rank(group.cpu_group) and
                torch.distributed.get_world_size(group.cpu_group)==len(group.ranks),'GROUP')
    model=runner.model
    inner=getattr(model,'language_model',model)
    name=type(inner).__module__
    family='v41' if '.deepseek_v41.' in name else 'v4' if '.deepseek_v4.' in name else None
    require(family is not None,'WRONG_MODEL:'+name)
    vocab=inner.lm_head.shard_indices
    layers=[m for m in inner.modules() if hasattr(m,'physical_expert_start') and hasattr(m,'n_local_physical_experts')]
    require(bool(layers),'NO_MOE')
    ranges={(m.physical_expert_start,m.physical_expert_end) for m in layers}
    require(len(ranges)==1 and all(m.n_local_physical_experts==m.physical_expert_end-m.physical_expert_start for m in layers),'EXPERT_SPLIT')
    return family,dict(rank=rank,vocab=[vocab.org_vocab_start_index,vocab.org_vocab_end_index],
         kv_heads=mc.get_num_kv_heads(pc),experts=list(next(iter(ranges))),tp=list(tp.ranks),ep=list(ep.ranks))

def inspect_env(self):
    require(__debug__ and os.environ.get('DCAT_POSITION_ADMIN')=='dummy-tp2' and
            self.model_runner.vllm_config.load_config.load_format=='dummy' and torch.distributed.get_world_size()==2,
            'DEDICATED_DUMMY_INSTANCE_REQUIRED')
    return inspect_shards(self.model_runner,int(self.rank))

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
                    e['calls']+=1
                    e['last']=describe(t)
                def observer(key):
                    def note(mod,args,out):
                        record(key,out)
                    return note
                for name,m in model.named_modules():
                    hooks.append(m.register_forward_hook(observer(name)))
                def bind(obj,k,name,output=False):
                    if not hasattr(obj,k) or not callable(getattr(obj,k)) or k in vars(obj):return
                    original=getattr(obj,k)
                    def observe(*args,**kwargs):
                        out=original(*args,**kwargs)
                        record(name,out if output else args[0] if args else tuple(kwargs.values()))
                        return out
                    setattr(obj,k,observe)
                    pins.append((obj,k,observe,original))
                bind(model,'compute_logits','@logits',True)
                bind(runner,'_sample','@sample')
                for tag,g in [('tp',get_tp_group()),('ep',get_ep_group())]:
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
                               quant=type(q).__name__,calls=events.get(key,{}).get('calls',0))
                for local,p in m.named_parameters(recurse=False):
                    name=(key+'.' if key else '')+local
                    params[name]=dict(describe(p),module=key,local=local,aliases=ptr[p.data_ptr()],
                        packing=str(getattr(p,'packed_factor',getattr(p,'_packed_factor',None))))
                t=getattr(m,'kv_cache',None)
                if t is not None:kv[key]=describe(t)
            result.update(events=events,modules=mods,params=params,kv=kv,
                          cache_views=describe(getattr(runner,'kv_caches',None)),detached=True)
        except Exception:result.update(error=traceback.format_exc()[-1200:])
        return result
