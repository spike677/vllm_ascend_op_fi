"""Blue-only single request test of the installed QuantMode, not product admission."""
import os,inspect,hashlib
from pathlib import Path
from types import SimpleNamespace
import torch
from fault_injection.b3.quant import QuantMode
from fault_injection.b3.effect_changes import EffectChanges
from fault_injection.b3.runner_source_contracts import verify_runner

SCHEME='a67601ee596d9aa4ae72ea3638f67ff7236cd8df884564bcd19f33653a1e0910'
SITE='model.layers.0.mlp.gate_up_proj'

from address_ranges import overlap

class AddressTrace(QuantMode):
    """Track every dispatched input referencing a replacement in this quant apply."""
    def __init__(self,*args):
        super().__init__(*args)
        self.touch=[]

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        pair=self.pair
        out=super().__torch_dispatch__(func,types,args,kwargs)
        if pair is not None:
            from torch.utils._pytree import tree_leaves
            tensors=[x for x in tree_leaves((args,kwargs)) if isinstance(x,torch.Tensor)]
            hits=[any(overlap(a,t) is True for t in tensors) for a in pair]
            if any(hits):
                self.touch.append(dict(operator=func._schema.name,hits=hits,
                                       alias=any(x.alias_info is not None for x in func._schema.returns)))
        return out

class Probe:
    def quant_trial(self, action):
        assert os.getenv('DCAT_BLUE_TEST')=='1214-w8a8' and torch.distributed.get_world_size()==2
        runner=self.model_runner
        ident=dict(rank=int(self.rank),pid=os.getpid(),site=SITE)
        if action=='remove':
            state=getattr(self,'_probe1214',None)
            if state is None:return dict(**ident,absent=True)
            while state.pins:
                obj,key,fn=state.pins[-1]
                assert vars(obj)[key] is fn
                delattr(obj,key)
                state.pins.pop()
            del self._probe1214
            return dict(**ident,counts=state.counts.cpu().tolist()[0],failed=state.failure,
                        events=state.events,effects=state.effect_changes.report(SITE),pins=len(state.pins))
        assert not hasattr(self,'_probe1214')
        verify_runner(runner,'stored_batch')
        layer=dict(runner.model.named_modules())[SITE]
        inner=layer.quant_method.quant_method
        src=hashlib.sha256(Path(inspect.getsourcefile(type(inner))).read_bytes()).hexdigest()
        assert src==SCHEME and type(inner).__name__=='AscendW8A8DynamicLinearMethod',src
        assert layer.weight.dtype==torch.int8 and inner.act_quant_type==torch.int8
        assert 'apply' not in vars(inner) and 'execute_model' not in vars(runner)
        if action=='check':return dict(**ident,scheme=src,weight=list(layer.weight.shape),pins=0)
        assert action=='arm'
        state=SimpleNamespace(recipe={'handler':'saturation'},failure=None,indices={SITE:0},
                counts=torch.zeros((1,3),dtype=torch.int64,device=layer.weight.device),
                effect_changes=EffectChanges(),events=[],request_ids=[],sequence=0,pins=[])
        execute,apply=runner.execute_model,inner.apply
        def track(*args,**kw):
            schedule=args[0] if args else kw.get('scheduler_output')
            rows=getattr(schedule,'num_scheduled_tokens',{})
            state.request_ids=list(rows)
            state.sequence+=1
            try:return execute(*args,**kw)
            finally:state.request_ids=[]
        def wrap(*args,**kw):
            obj=args[0] if args else kw.get('layer')
            x=args[1] if len(args)>1 else kw.get('x')
            if obj is not layer or len(state.request_ids)!=1 or not isinstance(x,torch.Tensor) or x.ndim!=2:
                state.failure='UNSUPPORTED_APPLY'
                return apply(*args,**kw)
            with AddressTrace(state,SITE,x) as mode:
                out=apply(*args,**kw)
            state.events.append(dict(step=state.sequence,request=state.request_ids[0],qmm=mode.calls,overlaps=mode.touch,
                                     x=list(x.shape),result=list(out.shape)))
            return out
        self._probe1214=state
        for obj,key,fn in ((runner,'execute_model',track),(inner,'apply',wrap)):
            setattr(obj,key,fn)
            state.pins.append((obj,key,fn))
        return dict(**ident,pins=2)
