"""Trace an LM-head parameter read and its own TP gather on the same invocation."""
from itertools import accumulate
from operator import index

import torch
from torch.overrides import TorchFunctionMode

from .quant import same
from .quant_squeeze_v2 import _hash, require


class HeadRead(TorchFunctionMode):
    """Observe the selected apply only. Never call linear or a collective twice."""

    def __init__(self, x, weight):
        self.x, self.weight = x, weight
        self.calls = self.gathers = self.local_reads = 0
        self.local = self.sent = self.received = None
        self.exact = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        result = func(*args, **kw)
        if func is torch.nn.functional.linear:
            self.calls += 1
            value = args[0] if args else kw.get('input')
            weight = args[1] if len(args)>1 else kw.get('weight')
            bias = args[2] if len(args)>2 else kw.get('bias')
            self.exact = bias is None and same(self.x,value) and same(self.weight,weight)
            self.local = result
        return result

    def gather(self, base, local):
        return self.deliver(base,local)

    def deliver(self, base, local):
        self.local_reads += int(base is None)
        self.gathers += int(base is not None)
        self.sent = local
        self.received = local if base is None else base(local)
        return self.received

    def delivered(self,head):
        return (self.gathers,self.local_reads) == ((0,1) if getattr(head,'tp_size',None)==1 else (1,0))

    def review(self, result, patch, *, valid, sample):
        """Review after the collective. Nonowners participate without claiming a write."""
        patch.verify()
        head = patch.module
        local, joined = self.local, self.received
        require(self.calls==1 and self.exact and same(patch.original,self.weight),
                'VOCAB_LINEAR_OPERANDS')
        require(self.delivered(head) and same(self.sent,local) and isinstance(joined,torch.Tensor),
                'VOCAB_GATHER_SOURCE')
        n,width = self.x.shape
        rows = self.weight.shape[0]
        require(tuple(self.weight.shape)==(rows,width) and local.shape==(n,rows)
                and joined.shape==(n,head.num_embeddings_padded)
                and self.x.dtype==self.weight.dtype==joined.dtype==local.dtype==torch.bfloat16
                and same(result,joined[:,:head.org_vocab_size]),'VOCAB_TRIM_LAYOUT')
        require(type(valid) is tuple and all(type(i) is int and 0<=i<n for i in valid)
                and len(set(valid))==len(valid),'VOCAB_LOGIT_ROWS')
        info = dict(rows=n,valid_rows=len(valid),owner=patch.owner,
                    local_rows=list(patch.rows),tokens=list(patch.eligible))
        if not valid:
            return info
        # Fused gathers and split-vocabulary sampling need their own proof.
        block = result.index_select(1,torch.tensor(patch.eligible,device=result.device))
        if valid!=tuple(range(n)):
            block = block[list(valid)]
        require(bool(torch.isfinite(block).all()),'VOCAB_NONFINITE_LOGITS')
        if patch.owner:
            part = local.index_select(1,torch.tensor(patch.rows,device=local.device))
            if valid!=tuple(range(n)):
                part = part[list(valid)]
            require(torch.equal(part,block),'VOCAB_GATHER_MISMATCH')
            a,b=zip(*patch.profile['equal_rows'])
            require(torch.equal(part[:,list(a)],part[:,list(b)]),'VOCAB_LOGIT_COLLISION_MISSING')
        if sample:
            info.update(valid=list(valid),selected=_hash(block),
                        hidden=_hash(self.x[list(valid)]),columns=block.float().cpu().tolist())
        return info

def sample_rows(batch, *, discard=None):
    """Unpadded non-speculative output rows, excluding unfinished prefill."""
    n = int(batch.num_reqs)
    ids = tuple(batch.req_ids[:n])
    require(n>0 and len(set(ids))==len(ids)==n and all(type(r) is str and r for r in ids),
            'VOCAB_REQUEST_MAPPING')
    if discard is None:
        require(batch.logits_indices.shape==(n,), 'VOCAB_SHARDED_SAMPLER')
        done, length, take = (batch.num_computed_prefill_tokens_np,
                              batch.prefill_len_np, batch.num_scheduled_tokens)
        require(all(len(v)==n for v in (done,length,take)) and
                all(0<=int(a)<=int(b) and int(c)>0 for a,b,c in zip(done,length,take)),
                'VOCAB_PREFILL_METADATA')
        # MRv2 emits query_end - num_logits + block. Here only the
        # ordinary one-logit path is supported. FIA may pad the suffix.
        ends = list(accumulate(index(v) for v in take))
        starts = batch.query_start_loc_np
        require(batch.num_draft_tokens == 0 and len(starts) >= n+1
                and [index(v) for v in starts[:n+1]] == [0,*ends]
                and batch.logits_indices.dtype in (torch.int32,torch.int64)
                and batch.logits_indices.tolist() == [end-1 for end in ends]
                and len(batch.positions) >= ends[-1], 'VOCAB_REQUEST_ENDS')
        valid = tuple(i for i in range(n) if int(done[i])+int(take[i])>=int(length[i]))
    else:
        require(len(set(discard))==len(discard) and
                all(type(i) is int and 0<=i<n for i in discard),'VOCAB_DISCARDED_ROWS')
        valid = tuple(i for i in range(n) if i not in discard)
    return ids,valid
