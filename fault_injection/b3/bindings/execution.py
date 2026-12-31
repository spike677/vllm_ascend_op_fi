"""One selected semantic role, using the existing MRv2 row and cleanup protocol."""
from collections import Counter
import threading

from ..quant_squeeze_v2 import require
from .guards import GuardedBinding, consensus
from ..quant_squeeze_join import local_spans
from ..service_catalogue import CONTRACTS
from ..service_scale_history import History
from ..service_projection_dispatch import independent_readers
from .projections import Projections, WriteSet
from .decoder import Decoder
from .paged import Paged
from .outputs import Outputs


class LinearBinding(Projections, Decoder, Outputs, Paged, GuardedBinding):
    declared_linear=True

    def __init__(self, runner, module, ops, spec, *, measure=False):
        self._init_schedule(runner,module,ops,spec,measure)
        self.role=CONTRACTS[module.name].role.key
        self.items=module.items
        self.g=module.geometry
        self.counts=Counter()
        self.per_path=Counter()
        self.details={}
        self.batch=None
        self.history=None
        self.reader=None
        self.source=None
        if spec.mode=='previous_scale':
            self.history=History(independent_readers(tuple(p for p,_ in self.items)),runner.vllm_config.scheduler_config.max_num_seqs)

    @staticmethod
    def operands(target):
        from .linear import pointers
        return dict(scope=target.name,paths=[p for p,_ in target.items],storage=pointers(target.items))

    def lease(self, restart):
        return WriteSet(self.items,self.spec,restart,self.module)

    def bound(self):
        return self.module.owns(self.runner)

    def record(self,path,changed=True,*,skip='SAME_VALUE',**fields):
        self.stats.record('CHANGED' if changed else skip)
        self.completed+=1
        self.per_path[path]+=1
        self.counts.update(fields)

    def active(self):
        return self.thread==threading.get_ident() and self.frame is not None

    def spans(self,n):
        return local_spans(*self.frame,n)

    def attach(self):
        require(self.bound() and not self.pins,'LINEAR_ATTACH')
        try:
            if self.role in ('vocabulary','head_reduction','projection_output') or self.module.branch=='head_gemm':
                self.head_hooks()
                return
            if self.role=='image_patches':
                self.image_hooks()
                return
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs',self.prepare)
            if self.role in ('projection','matmul_inputs'):
                self.projection_hooks()
            elif self.role in ('main_cache','attention_key_mass'):
                self.page_hooks()
            else:
                self.decoder_hooks()
        except BaseException:
            self.detach()
            raise

    def execute(self,base,scheduler_output,*args,**kwargs):
        if self.history:
            self.history.retire(scheduler_output)
        try:
            result=super().execute(base,scheduler_output,*args,**kwargs)
            if self.history and self.history.positions is not None:
                self.history.commit()
            return result
        finally:
            if hasattr(self,'qfa'):
                self.qfa.clear()
            self.source=self.reader=self.batch=self.residual=None
            if self.history and self.history.positions is not None:
                self.history.clear()

    def prepare(self,base,*args,**kwargs):
        self.batch=base(*args,**kwargs)
        if self.thread != threading.get_ident():
            return self.batch
        def schedule():
            super(LinearBinding,self).prepare(lambda *a,**kw:self.batch,*args,**kwargs)
            return tuple(self.frame[1].items())
        try:
            if len(self.module.tp)>1 and (self.role in ('main_cache','attention_key_mass',
                    'residual_destination','tp_local_quant_sum','projection')):
                from vllm.distributed.parallel_state import get_tp_group
                consensus(get_tp_group(),schedule,'LINEAR_SCHEDULE')
            else:
                schedule()
        except Exception:
            self.frame=None
            raise
        return self.batch

    def detach(self):
        require(self.reader is self.source is None,'LINEAR_BUSY')
        super().detach()
        if self.role=='image_patches':
            from ..service_visual_cache import release_local_encoder
            release_local_encoder(self.runner)
        if self.history:
            self.history.clear()

    def report(self):
        return dict(super().report(),role=self.role,reads=dict(self.per_path),
                    counters=dict(self.counts),details=self.details,
                    history=self.history.report() if self.history else None)
