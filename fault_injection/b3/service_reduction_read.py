"""Observe the unbiased projection, then deliver a private order variant to TP."""
import torch

from .quant import same
from .quant_squeeze_v2 import require, _hash
from .service_reduction_ops import reduce_vocab
from .service_vocabulary_read import HeadRead


class OrderRead(HeadRead):
    """One real linear call and one real gather, including the no-output case."""
    def __init__(self,x,weight,*,groups,valid,member):
        super().__init__(x,weight)
        self.groups,self.valid,self.member=groups,valid,member
        self.failure=None
        self.products=None

    def compute(self,local):
        n,k=self.x.shape
        require(self.calls==1 and self.exact and same(local,self.local)
                and local.shape==(n,self.weight.shape[0]) and local.dtype==self.x.dtype
                and self.weight.shape[1]==k,'ORDER_LINEAR_SOURCE')
        require(isinstance(self.valid,tuple) and len(set(self.valid))==len(self.valid)
                and all(type(i) is int and 0<=i<n for i in self.valid),'ORDER_ROWS')
        if not self.valid:
            return local
        idx=list(self.valid)
        self.products=reduce_vocab(self.x[idx],self.weight,groups=self.groups)
        _,reverse,_=self.products
        # Preserve every excluded row (including unfinished prefill). Never edit
        # the input, weight or original projection result, even for a full batch.
        if self.valid==tuple(range(n)):
            return reverse
        result=local.clone()
        result[idx]=reverse
        return result

    def deliver(self,base,local):
        # Join the original collective exactly once even if a local evidence
        # check fails. Report the failure after the call, never replay it.
        try:
            selected=self.compute(local)
        except Exception as exc:
            self.failure=exc
            selected=local
        return super().deliver(base,selected)

    def review(self,joined,head,*,sample):
        if self.failure is not None:
            raise self.failure
        original=self.local
        n,columns=original.shape
        first=self.member*columns
        require(self.delivered(head) and self.calls==1 and self.exact and
                same(head.weight,self.weight) and self.received.shape==(n,head.num_embeddings)
                and same(self.received,joined) and self.received.dtype==original.dtype
                and 0<=first<first+columns<=head.org_vocab_size,'ORDER_TRIM_LAYOUT')
        actual=joined[:,first:first+columns]
        require(torch.equal(self.sent,actual),'ORDER_RECEIVER')
        if not self.valid:
            require(self.products is None and same(self.sent,original),'ORDER_EMPTY_WRITE')
            return None
        rest=[i for i in range(n) if i not in self.valid]
        if rest:
            require(torch.equal(original[rest].view(torch.int16),actual[rest].view(torch.int16)),
                    'ORDER_NON_TARGET')
        forward,reverse,tree=self.products
        idx=list(self.valid)
        delivered=actual[idx]
        require(torch.equal(delivered.view(torch.int16),reverse.view(torch.int16)),
                'ORDER_REVERSE_CONSUMER')
        reference=original[idx]
        counts=torch.stack([(reverse!=forward).sum(),(tree!=forward).sum(),
                            (reverse!=reference).sum(),(forward!=reference).sum(),
                            *(torch.isfinite(v).all().long() for v in (reference,forward,reverse,tree))])
        rev,branch,impact,base,*finite=counts.cpu().tolist()
        require(all(finite),'ORDER_NONFINITE')
        facts=dict(valid_rows=len(idx),groups=self.groups,order_deltas=rev,
                   tree_deltas=branch,output_deltas=impact,baseline_deltas=base)
        if sample:
            facts.update(valid=idx,rows=n,local_columns=columns,received=_hash(delivered),
                         original=_hash(reference),forward=_hash(forward),reverse=_hash(reverse),
                         tree=_hash(tree),hidden=_hash(self.x[idx]),dtype=str(forward.dtype))
        return facts
