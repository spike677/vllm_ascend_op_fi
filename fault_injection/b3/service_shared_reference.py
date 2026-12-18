"""One-step observation of a V1 shared expert, with no write capability."""
import json
import sys
import threading

import torch

from .quant import same
from .quant_squeeze_v1 import SqueezeV1
from .quant_squeeze_v1_rows import v1_schedule
from .service_gate import SHARED, SHARED_HASH, MOE, SOURCES, _digest, _method, unsharded
from .service_projection_events import require
from .service_shared_projection import Pair, ReadChain
from .service_v41_prebound import stream
from .service_v41_rows import QueryRows


def physical_index(logical, actual, plan, replay, experts):
    if actual==logical:
        return 'direct'
    require(plan is not None and replay is not None and replay.rows is not None
            and actual==logical-plan['start'],'SHARED_REPLAY_ID')
    from vllm.forward_context import get_forward_context
    ctx=get_forward_context()
    require(ctx.moe_layer_index-1==actual and 0<=actual<len(ctx.all_moe_layers)
            and ctx.no_compile_layers[ctx.all_moe_layers[actual]] is experts,
            'SHARED_REPLAY_CURSOR')
    return 'replay_cursor'


class SharedReaders(SqueezeV1):
    """The same pinned invocation chain for discovery and the installed lease."""
    def __init__(self, inv, root):
        self.inv,self.root,self.runner=inv,root,inv.runner
        self.pins=[]
        self.frame=self.pending=self.thread=None
        self.rank=inv.identity['rank']
        self.records=[]
        self.logical=None
        self.failure=None
        self.rows=QueryRows(self.runner,inv.replay_plan)
        self.pairs={}
        self.experts={}
        self.controls={}

    def resolve_layers(self):
        cache=self.inv.cache
        for key,expected in ((SHARED,SHARED_HASH['v41']),(MOE,SOURCES['v41'][MOE])):
            require(_digest(sys.modules.get(key))==expected,'SHARED_SOURCE_'+key)
        cls=sys.modules[SHARED].AscendSharedExperts
        impl=sys.modules[MOE].AscendMoERunner
        for i in range(cache.geometry['num_hidden_layers']):
            layer=cache.model.get_submodule(f'{cache.prefix}.{i}')
            run=layer.mlp.experts
            ctl=run.ascend_shared_experts
            require(layer.layer_idx==i and unsharded(layer,False)
                    and type(run) is impl and type(ctl) is cls
                    and ctl.layer is layer.mlp.shared_experts and ctl.moe_config is run.moe_config,
                    'SHARED_SOURCE_BINDING')
            pair=Pair.bind(i,ctl,self.rank,self.inv.identity['tp'])
            for name,mod in (('shared_gate_up',pair.gate),('shared_down',pair.down)):
                pin=cache.pins[name,i]
                pin.check_live(cache.model,cache.prefix)
                require(pin.methods[0] is mod,'SHARED_PIN')
            _method(run,'forward',impl.forward)
            for method in ('forward','_prepare_execution_input','_prepare_gate_up_input',
                           '_run_a8_int_mlp','enqueue_gate_up_after_router'):
                _method(ctl,method,getattr(cls,method))
            self.pairs[i],self.experts[i],self.controls[i]=pair,run,ctl
    def stage(self):
        if not self.pairs:
            self.resolve_layers()
        self._bind(self.runner,'_prepare_inputs',self.prepare)
        for i,run in self.experts.items():
            self._bind(run,'forward',self.enter)
            self._bind(run,'_maybe_reduce_shared_expert_output',self.reduce)
            ctl=self.controls[i]
            self._bind(ctl,'_prepare_execution_input',self.inputs)
            self._bind(ctl,'_prepare_gate_up_input',self.prepared)
            self._bind(ctl,'forward',self.output)
        self._bind(self.inv.ops,'npu_quant_matmul',self.matmul)
        self._bind(torch.ops._C_ascend,'npu_dequant_swiglu_quant',self.activation)
        self._bind(torch,'_foreach_add',self.join)

    def check(self, fn, *args):
        if self.failure is None and self.thread==threading.get_ident():
            try:
                fn(*args)
            except Exception as exc:
                reason=str(exc)
                self.failure=dict(phase=fn.__name__,logical=self.logical,
                                  stage=getattr(self.pending,'phase',None),
                                  reason=reason[:128] if isinstance(exc,ValueError)
                                  and reason.startswith(('PROJECTION_EVENT_SHARED_', 'D032_', 'PROJECTION_EVENT_REPLAY_'))
                                  else type(exc).__name__)

    def prepare(self,base,scheduler_output,num_scheduled_tokens,*args,**kw):
        result=base(scheduler_output,num_scheduled_tokens,*args,**kw)
        def scheduled():
            require(self.frame is None,'SHARED_SECOND_PREPARE')
            self.frame=v1_schedule(self.runner,scheduler_output,num_scheduled_tokens,result)
        self.check(scheduled)
        return result

    def enter(self,base,*args,**kw):
        if self.thread!=threading.get_ident() or self.failure is not None:
            return base(*args,**kw)
        def begin():
            require(self.frame is not None and self.logical is None,'SHARED_CONTEXT')
            self.logical=next(i for i,run in self.experts.items() if run is base.__self__)
            require(self.logical==len(self.records),'SHARED_LAYER_ORDER')
        def end():
            require(self.pending is not None and self.pending.phase=='done','SHARED_INCOMPLETE')
        self.check(begin)
        try:
            out=base(*args,**kw)
            self.check(end)
            return out
        finally:
            self.logical=self.pending=self.input=None

    def inputs(self,base,*args,**kw):
        out=base(*args,**kw)
        def map_rows():
            actual=next(i for i,c in self.controls.items() if c is base.__self__)
            require(self.pending is None and self.logical is not None,'SHARED_DUPLICATE')
            self.mapping=physical_index(self.logical,actual,self.inv.replay_plan,
                                        self.inv.replay,self.experts[actual])
            self.input,meta=out
            count=meta[0] if meta is not None else len(self.input)
            spans=self.rows.spans(self.frame,self.logical,count)
            self.pending=ReadChain(self.logical,self.pairs[actual],spans,count,meta)
        self.check(map_rows)
        return out

    def prepared(self,base,*args,**kw):
        out=base(*args,**kw)
        def producer():
            require(self.pending is not None and base.__self__ is self.controls[self.pending.physical.layer]
                    and len(args)==1 and not kw and same(args[0],self.input),'SHARED_PREPARE_SOURCE')
            self.pending.prepared(args[0],out,stream())
            self.input=None
        self.check(producer)
        return out

    def matmul(self,base,*args,**kw):
        out=base(*args,**kw)
        def qmm():
            c=self.pending
            if c is not None and len(args)>=2 and any(same(args[1],t.weight)
                                                        for t in (c.physical.gate,c.physical.down)):
                self.check_lease(c.physical.gate if c.phase=='gate' else c.physical.down)
                c.matmul(args,kw,out,stream())
        self.check(qmm)
        return out

    def activation(self,base,*args,**kw):
        out=base(*args,**kw)
        def dequant():
            c=self.pending
            if c is not None and c.phase=='activation' and same(kw.get('x'),c.submitted):
                self.check_lease(c.physical.gate)
                c.activation(args,kw,out,stream())
        self.check(dequant)
        return out

    def output(self,base,*args,**kw):
        out=base(*args,**kw)
        def returned():
            require(self.pending is not None and base.__self__ is self.controls[self.pending.physical.layer],
                    'SHARED_RETURN_OWNER')
            self.pending.output(out)
        self.check(returned)
        return out

    def reduce(self,base,shared_output,*args,**kw):
        out=base(shared_output,*args,**kw)
        def reduced():
            require(self.pending is not None and base.__self__ is self.experts[self.logical],
                    'SHARED_REDUCE_OWNER')
            self.pending.reduced(shared_output,out)
        self.check(reduced)
        return out

    def join(self,base,*args,**kw):
        out=base(*args,**kw)
        def added():
            c=self.pending
            if c is not None and c.phase=='add' and args and isinstance(args[0],(tuple,list)) and len(args[0])==1 and same(args[0][0],c.operand):
                require(not kw,'SHARED_JOIN_FLAGS')
                self.records.append(dict(c.joined(args,out),mapping=self.mapping))
        self.check(added)
        return out

    def check_lease(self,module):
        pass


class SharedReference(SharedReaders):
    """Observe the first eligible step. An unproven reader never grants a trial."""
    def attach(self):
        require(not self.pins and not self.records and not (self.root/'permit.json').exists(),
                'SHARED_OBSERVER_ALREADY_ATTACHED')
        self._bind(self.runner,'execute_model',self.execute)

    def evidence(self):
        return {}

    def execute(self,base,scheduler_output,*args,**kw):
        if not (self.root/'observe-next').exists() or not scheduler_output.total_num_scheduled_tokens:
            return base(scheduler_output,*args,**kw)
        require(self.thread is None and not (self.root/'permit.json').exists()
                and not (self.root/'isolated').exists(),'SHARED_NO_TRIAL')
        self.thread=threading.get_ident()
        try:
            self.check(self.stage)
            out=base(scheduler_output,*args,**kw)
        finally:
            self.thread=self.pending=self.frame=self.input=None
            self.rows.clear()
            self.detach()
        done=[x['logical'] for x in self.records]
        report=dict(boot=self.inv.identity['boot'],rank=self.rank,
                    scheduled=int(scheduler_output.total_num_scheduled_tokens),reads=self.records,
                    rows=self.rows.report(),pins=len(self.pins),failure=self.failure,
                    complete=self.failure is None and done==list(self.pairs) and bool(done),
                    injections=0,qualification_granted=False,**self.evidence())
        with (self.root/('shared-read-'+str(self.rank))).open('x',encoding='utf8') as f:
            json.dump(report,f)
        return out
