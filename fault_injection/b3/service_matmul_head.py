"""Full-K cancellation at the real unbiased vocabulary operation."""
from collections import Counter

import torch

from .bindings.operators import resolve_operator
from .quant import same
from .quant_squeeze_v2 import require, _hash
from .service_matmul_call import OperandCall
from .service_matmul_result import boundary_counts
from .service_reduction import TransientHead


class RangeRead(OperandCall):
    def __init__(self,x,weight,*,member,**kwargs):
        super().__init__(x,weight,op=resolve_operator(torch.ops.aten.linear, 'aten::linear'),**kwargs)
        self.member=member
        self.gathers=self.local_reads=0
        self.sent=self.before=self.joined=None

    def gather(self,base,local):
        return self.deliver(base,local)

    def deliver(self,base,local):
        self.gathers+=int(base is not None)
        self.local_reads+=int(base is None)
        self.sent=local
        if self.valid:
            try:
                require(self.gathers+self.local_reads==1 and same(local,self.local),'RANGE_GATHER_SOURCE')
                # A value snapshot is needed even when the alias stays unchanged.
                self.before=local.clone()
            except Exception as exc:
                self.failure=self.failure or exc
        self.joined=local if base is None else base(local)
        return self.joined

    def review(self,joined,head,*,sample):
        require((self.gathers,self.local_reads) in ([(1,0),(0,1)] if getattr(head,'tp_size',None)==1 else [(1,0)])
                and same(joined,self.joined) and same(head.weight,self.weight),
                'RANGE_GATHER_COUNT')
        facts=self.confirm(self.sent)
        if not facts:
            return None
        rows,width=self.local.shape
        start=self.member*width
        require(joined.shape==(rows,head.num_embeddings) and joined.dtype==self.local.dtype
                and 0<=start<start+width<=head.org_vocab_size and self.before is not None,
                'RANGE_VOCAB_SLICE')
        shard=joined[:,start:start+width]
        bits=self.before.view(torch.int16)
        require(torch.equal(bits,self.local.view(torch.int16))
                and torch.equal(bits,shard.view(torch.int16)), 'RANGE_RECEIVED_BITS')
        facts.update(start=start,received=boundary_counts(shard),bits_verified=True)
        if sample:
            facts.update(local_sha256=_hash(self.before),received_sha256=_hash(shard))
        return facts


class Q4Range(TransientHead):
    model='q4'

    def __init__(self,runner,module,ops,spec,*,measure=False):
        super().__init__(runner,module,ops,spec,measure=measure)
        self.totals=Counter(operand_reads=0)
        self.partial=0

    def mapping(self):
        ids,valid=super().mapping()
        if len(valid)!=len(ids):
            # A single private weight is shared by all rows. Do not change an
            # invocation with any unfinished prefill or padding.
            self.partial+=1
            return ids,()
        return ids,valid

    def read(self,hidden,valid):
        return RangeRead(hidden,self.weight,member=self.member,valid=valid,gain=self.spec.gain)

    def collect(self,facts):
        self.totals['operand_reads']+=1
        for k in ('nonfinite','positive_inf','negative_inf','nan','zeros','finite_nonzero'):
            self.totals[k]+=facts['received'][k]
        # Count reads of the changed pair independently of numerical overflow.
        return facts['valid_rows']

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader(self.model),
                    cancellation=dict(partition=self.partition,member=self.member,joined=self.joins,
                        received_rows=self.confirmed_rows,partial_skips=self.partial,
                        accumulator_proven=False,output_replaced=False,**self.totals))
