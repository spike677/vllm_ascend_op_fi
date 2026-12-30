"""Qwen4 local vocabulary output proxy. Inspect the real gathered shard."""
import torch

from .quant import same
from .quant_squeeze_v2 import _hash, require
from .service_nonfinite_ops import confirm, substitute
from .service_reduction import TransientHead
from .service_vocabulary_read import HeadRead


class NonfiniteRead(HeadRead):
    def __init__(self, x, weight, *, valid, member, arithmetic=None):
        self.arithmetic=arithmetic
        super().__init__(x, weight)
        self.valid = valid
        self.member = member
        self.failure = None

    def deliver(self, base, local):
        try:
            require(self.calls == 1 and self.exact and same(local, self.local)
                    and local.shape == (len(self.x), len(self.weight))
                    and self.weight.shape[1] == self.x.shape[1],
                    'NONFINITE_LINEAR_SOURCE')
            if self.valid:
                require(bool(torch.isfinite(self.x[list(self.valid)]).all().item())
                        and bool(torch.isfinite(self.weight[0]).all().item()),
                        'NONFINITE_LINEAR_INPUT')
            operand = substitute(local, self.valid, arithmetic=self.arithmetic)
        except Exception as exc:
            # Never leave other TP participants waiting for a skipped collective.
            self.failure = exc
            operand = local
        return super().deliver(base, operand)

    def review(self, joined, head, *, sample):
        if self.failure is not None:
            raise self.failure
        n, width = self.local.shape
        start = self.member * width
        require(self.delivered(head) and self.calls == 1 and self.exact
                and same(head.weight, self.weight) and same(joined, self.received)
                and joined.shape == (n, head.num_embeddings)
                and 0 <= start < start + width <= head.org_vocab_size,
                'NONFINITE_GATHER_VIEW')
        actual = self.received[:, start:start + width]
        require(torch.equal(actual.view(torch.int16), self.sent.view(torch.int16)),
                'NONFINITE_GATHER_MISMATCH')
        facts = confirm(self.local, actual, self.valid, sample=sample, arithmetic=self.arithmetic)
        if facts is not None:
            if self.arithmetic is not None:
                facts.update(global_columns=[start+c for c in facts['peak_columns']])
                return facts
            facts.update(global_column=start, finite_operands=True)
            if sample:
                x = self.x[list(self.valid)].detach().cpu().double()
                w = self.weight[0].detach().cpu().double()
                facts.update(sent=_hash(self.sent), hidden=_hash(self.x[list(self.valid)]),
                             weight_row=_hash(self.weight[0]), k=len(w),
                             absolute_product_sums=(x * w).abs().sum(dim=1).tolist())
        return facts

class Q4Nonfinite(TransientHead):
    model = 'q4'

    def read(self, hidden, valid):
        self.arithmetic={} if self.spec.mode=='fp16_overflow' else None
        return NonfiniteRead(hidden, self.weight, valid=valid, member=self.member, arithmetic=self.arithmetic)

    def collect(self, facts):
        self.changes=getattr(self,'changes',0)+facts['changed']
        return facts['changed']

    def report(self):
        return dict(super().report(), role=self.spec.role.key,
                    reader=self.spec.role.reader(self.model),
                    nonfinite=dict(arithmetic=getattr(self,'arithmetic',None),member=self.member, partition=self.partition,
                                   joined=self.joins, received_rows=self.confirmed_rows,
                                   changed=getattr(self,'changes',0), stage='projection_output',
                                   global_column=(self.member*self.partition['weight_rows']
                                                  if self.spec.mode!='fp16_overflow' else None)))
