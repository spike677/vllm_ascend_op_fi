"""Recompute the current sample rows, keeping the original GEMM as control."""
import threading
from collections import Counter

from .quant_squeeze_v2 import require
from .service_reduction_read import OrderRead
from .service_reduction_site import local_partition,SITE
from .service_vocabulary import HeadProjection


class TransientHead(HeadProjection):
    """One sample mapping, projected local shard and real TP gather per invocation."""
    def __init__(self,runner,module,ops,spec,*,measure=False):
        from vllm.distributed.parallel_state import get_tp_group
        self._init_schedule(runner,module,ops,spec,measure)
        self.processor=runner.model.get_submodule('language_model.logits_processor')
        self.group=get_tp_group()
        self.member=self.group.rank_in_group
        self.members=tuple(self.group.ranks)
        self.partition=local_partition(module,self.members,self.member)
        self.method=module.quant_method
        self.weight=module.weight
        self.before_version=self.version(self.weight)
        self.joins=self.confirmed_rows=0
        require(self.bound(),'ORDER_TARGET_CHANGED')

    @staticmethod
    def version(t):
        try:
            return t._version
        except RuntimeError:
            # Inference tensors need not track versions. No writable view is
            # requested by this provider, and it owns no persistent changes.
            return None

    @classmethod
    def operands(cls,head):
        w=head.weight
        return dict(weight=dict(shape=list(w.shape),dtype=str(w.dtype),
                                stride=list(w.stride()),version=cls.version(w)))

    def bound(self):
        from vllm.distributed.parallel_state import get_tp_group
        module=self.module
        return (get_tp_group() is self.group and self.group.rank_in_group==self.member and
                tuple(self.group.ranks)==self.members and module.weight is self.weight and
                self.version(self.weight)==self.before_version and module.quant_method is self.method and
                local_partition(module,self.members,self.member)==self.partition and
                self.runner.model.get_submodule(SITE) is module and
                self.runner.model.get_submodule('language_model.logits_processor') is self.processor)

    def normal(self,base,hidden_states,lm_head,embedding_bias=None):
        require(self.thread is None and self.pending is None,'ORDER_REENTRY')
        self.thread=threading.get_ident()
        self.steps+=1
        try:
            try:
                requests,valid=self.mapping()
                require(lm_head is self.module and embedding_bias is None and
                        len(hidden_states)==len(requests) and self.bound(),'ORDER_BATCH')
            except Exception:
                # No write has occurred. Join the same gather as other ranks.
                base(hidden_states,lm_head,embedding_bias)
                raise
            self.pending=self.read(hidden_states,valid)
            result=base(hidden_states,lm_head,embedding_bias)
            key=str(len(valid))
            sample=self.measure and 0<len(valid)<=8 and key not in self.examples
            facts=self.pending.review(result,lm_head,sample=sample)
            require(self.bound(),'ORDER_POST_BINDING')
            self.trace.update(repr((requests,valid)).encode())
            self.batches[key+'-single']+=1
            self.padding+=len(requests)-len(valid)
            self.completed+=len(valid)
            self.joins+=1
            if facts:
                # Accept only the exact bits attested by the downstream reader.
                self.confirmed_rows+=facts['valid_rows']
                changed=self.collect(facts)
                if sample:
                    self.examples[key]=dict(step=self.steps,read=facts)
                self.stats.record('CHANGED' if changed else 'SAME_VALUE')
            else:
                self.stats.record('NO_OUTPUT')
            return result
        except Exception as exc:
            self.first_failure=self.first_failure or str(exc)[:148]
            self.stats.record('FAILED',error=self.first_failure)
            raise
        finally:
            self.pending=self.thread=None


class OrderBinding(TransientHead):
    def __init__(self,runner,module,ops,spec,*,measure=False):
        super().__init__(runner,module,ops,spec,measure=measure)
        self.totals=Counter(order_deltas=0,tree_deltas=0,baseline_deltas=0,output_deltas=0)

    def read(self,hidden,valid):
        return OrderRead(hidden,self.weight,valid=valid,member=self.member,groups=self.spec.gain)

    def collect(self,facts):
        for field in self.totals:
            self.totals[field]+=facts[field]
        return facts['output_deltas']

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader(self.model),
                    reduction=dict(partition=self.partition,member=self.member,joined=self.joins,
                                   reverse_received_rows=self.confirmed_rows,
                                   groups=self.spec.gain,partial_dtype='torch.bfloat16',
                                   accumulator_dtype='torch.bfloat16',**self.totals))


class Q4Reduction(OrderBinding):
    model='q4'


class V41Reduction(OrderBinding):
    model='v41'
