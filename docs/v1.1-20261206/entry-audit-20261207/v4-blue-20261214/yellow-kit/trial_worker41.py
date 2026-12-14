"""Development-only worker extension, installed only in a dedicated eager instance."""
import os,traceback
import torch
from control import LOGITS,TP,Session,require
from vllm.distributed.parallel_state import get_tp_group,get_ep_group

def inspect_shards(runner,rank):
    cfg=runner.vllm_config
    pc,mc=cfg.parallel_config,cfg.model_config
    tp,ep=get_tp_group(),get_ep_group()
    require(pc.enable_expert_parallel and mc.enforce_eager and
            pc.pipeline_parallel_size==pc.data_parallel_size==1 and
            not cfg.scheduler_config.async_scheduling and not cfg.cache_config.enable_prefix_caching and
            not cfg.speculative_config and not cfg.lora_config,'CONFIG')
    require(type(runner).__module__=='vllm_ascend.worker.v1.model_runner' and type(runner).__name__=='NPUModelRunner','NOT_V1')
    for group in (tp,ep):
        require(group.rank_in_group==rank==torch.distributed.get_rank(group.cpu_group) and
                torch.distributed.get_world_size(group.cpu_group)==len(group.ranks),'GROUP')
    model=runner.model
    inner=getattr(model,'language_model',model)
    name=type(inner).__module__
    family='v41' if '.deepseek_v41.' in name else 'v4' if '.deepseek_v4.' in name else None
    require(family=='v41','WRONG_MODEL:'+name)
    vocab=inner.lm_head.shard_indices
    layers=[m for m in inner.modules() if hasattr(m,'physical_expert_start') and hasattr(m,'n_local_physical_experts')]
    require(bool(layers),'NO_MOE')
    ranges={(m.physical_expert_start,m.physical_expert_end) for m in layers}
    require(len(ranges)==1 and all(m.n_local_physical_experts==m.physical_expert_end-m.physical_expert_start for m in layers),'EXPERT_SPLIT')
    return family,dict(rank=rank,vocab=[vocab.org_vocab_start_index,vocab.org_vocab_end_index],
         kv_heads=mc.get_num_kv_heads(pc),experts=list(next(iter(ranges))),tp=list(tp.ranks),ep=list(ep.ranks))

class Adapter:
    expected_pins=2
    def __init__(self,runner):
        self.runner=runner
        self.pins=[]
        self.inflight=0
        self.pending=None
        self.counts={}
        self.detail={}
    def pin(self,obj,key,factory):
        bound=getattr(obj,key)
        require(key not in vars(obj) and getattr(bound,'__self__',None) is obj,'FOREIGN_BINDING:'+key)
        fn=factory(bound)
        setattr(obj,key,fn)
        self.pins.append((obj,key,fn,bound))
    def arm(self,mode):
        from fault_injection.b3.generic import logits_transform,RECIPES
        from fault_injection.b3.vision import quant2
        self.counts=dict(writes=0,reads=0,changed=0,failures=0)
        self.detail=dict(pid=os.getpid(),events=[],bypass=[])
        def transform(x):
            if mode==TP:
                require(x.dtype==torch.bfloat16 and x.is_contiguous(),'BF16_BUFFER')
                return quant2(x,1)
            return logits_transform(x,RECIPES[mode],site='model.compute_logits',valid_columns=129280,
                                    call_index=self.counts['writes'])
        def write(x):
            c=self.counts
            require(self.pending is None,'PRIOR_OPERAND_NOT_CONSUMED')
            y=transform(x)
            require(y.shape==x.shape and y.dtype==x.dtype and y.data_ptr()!=x.data_ptr(),'PRIVATE_BUFFER')
            delta=int((y.contiguous().view(torch.uint8)!=x.contiguous().view(torch.uint8)).sum().item())
            c['writes']+=1
            c['changed']+=delta
            self.pending=y
            self.inflight+=1
            self.detail['events'].append(dict(shape=list(y.shape),dtype=str(y.dtype),changed=delta))
            return y
        def reader(fn):
            def read(value,*args,**kw):
                if mode==TP and self.pending is None:
                    # The same communicator can also be called without GroupCoordinator.all_reduce.
                    # Observe the direct call, never treat it as a consumed replacement.
                    self.detail['bypass'].append(dict(shape=list(value.shape),dtype=str(value.dtype),
                        trace=[f'{e.filename.rsplit("/",1)[-1]}:{e.lineno}:{e.name}' for e in traceback.extract_stack(limit=8)[:-1]]))
                    return fn(value,*args,**kw)
                same=self.pending is not None and value.data_ptr()==self.pending.data_ptr() and value.shape==self.pending.shape
                out=fn(value,*args,**kw)
                if same:
                    self.counts['reads']+=1
                    self.pending=None
                    self.inflight-=1
                else:self.counts['failures']+=1
                return out
            return read
        if mode==LOGITS:
            def producer(fn):
                def compute(*args,**kw):
                    return write(fn(*args,**kw))
                return compute
            self.pin(self.runner,'_sample',reader)
            self.pin(self.runner.model,'compute_logits',producer)
        elif mode==TP:
            group=get_tp_group()
            def producer(fn):
                def reduce(input_):
                    return fn(write(input_))
                return reduce
            self.pin(group.device_communicator,'all_reduce',reader)
            self.pin(group,'all_reduce',producer)
        else:raise ValueError('UNREVIEWED')
    def disarm(self):
        while self.pins:
            obj,key,fn,old=self.pins[-1]
            require(vars(obj).get(key) is fn,'OWNER_CHANGED')
            delattr(obj,key)
            new=getattr(obj,key)
            require(new.__func__ is old.__func__ and new.__self__ is old.__self__,'METHOD_RESTORE')
            self.pins.pop()
    def clean(self):
        torch.npu.synchronize()
        require(not self.pins and not self.inflight and self.pending is None,'LIVE_STATE')

class Probe:
    def trial(self,data):
        try:
            rank=int(self.rank)
            family,geometry=inspect_shards(self.model_runner,rank)
            if not hasattr(self,'_trial_1214'):
                self._trial_1214=Session(rank,family,geometry,Adapter(self.model_runner))
            s=self._trial_1214
            require(s.geometry==geometry and s.adapter.runner is self.model_runner,'WORKER_CHANGED')
            return s.handle(data)
        except Exception as exc:
            from control import first_failure
            return dict(rank=int(self.rank),ok=False,**first_failure(exc))
