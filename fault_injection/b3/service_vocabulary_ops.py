"""Centered INT8 group quantization for a bounded set of selected LM-head rows.

Weights are read in their floating layout. The adapter owns selecting the rows,
the snapshot, the write and the reader evidence. This routine never edits them.
"""
from itertools import combinations

import torch

from .quant_squeeze import Squeeze, _encode
from .quant_squeeze_v2 import _hash, require


def _pairs(value):
    if len(value)>32:
        # One transfer, linear storage and a spanning set of equality witnesses.
        cpu=value.detach().cpu().contiguous().clone()
        if cpu.is_floating_point():
            cpu[cpu==0]=0
        seen={}
        pairs=[]
        for i,row in enumerate(cpu.view(torch.uint8).numpy()):
            first=seen.setdefault(row.tobytes(),i)
            if first!=i:
                pairs.append((first,i))
        return pairs
    return [(a, b) for a,b in combinations(range(value.shape[0]),2)
            if torch.equal(value[a],value[b])]


def quantized_rows(weight, *, gain):
    """Compare the correct and corrupted codebooks at the same channel centers.

    The group axis is vocabulary and the other axis is hidden features.
    Constant features have zero residual and remain constant at either scale.
    Reuse the signed INT8 encoder. Only the step changes in the fault arm.
    """
    require(isinstance(weight,torch.Tensor) and weight.ndim==2 and
            weight.dtype==torch.bfloat16 and not weight.requires_grad and
            weight.is_contiguous() and weight.shape[0]>=2 and weight.shape[1]>0,
            'VOCAB_DENSE_GROUP')
    spec=Squeeze('requant_scale',gain)
    x=weight.float()
    require(bool(torch.isfinite(x).all()),'VOCAB_NONFINITE')
    center=x.mean(dim=0)
    residual=(x-center).t().contiguous()
    peak=residual.abs().amax(dim=1,keepdim=True)
    step=torch.where(peak==0,torch.ones_like(peak),peak/127)
    require(bool(torch.isfinite(step).all()) and bool((step>0).all()),'VOCAB_STEP')
    clean=torch.round(residual/step).clamp(-128,127).to(torch.int8)
    faulty,bad_step=_encode(residual,clean,step,spec)

    def decode(codes, scale):
        return (center+(codes.float()*scale).t()).to(weight.dtype).contiguous()

    reference=decode(clean,step)
    changed=decode(faulty,bad_step)
    require(bool(torch.isfinite(reference).all()) and bool(torch.isfinite(changed).all()),
            'VOCAB_NONFINITE_RESULT')
    require(not _pairs(weight) and not _pairs(reference) and not _pairs(clean.t()),
            'VOCAB_COLLISION_AT_BASELINE')
    pairs=_pairs(faulty.t())
    require(pairs and pairs==_pairs(changed),'VOCAB_COLLISION_NOT_ESTABLISHED')
    require(bool(changed[[a for a,b in pairs]].ne(0).any(dim=1).all()),'VOCAB_DEGENERATE_ZERO')
    profile=dict(gain=gain,shape=list(weight.shape),dtype=str(weight.dtype),
                 origin=_hash(center),step=_hash(step),fault_step=_hash(bad_step),
                 codes=_hash(clean.t()),fault_codes=_hash(faulty.t()),
                 source=_hash(weight),reference=_hash(reference),result=_hash(changed),
                 equal_rows=[list(pair) for pair in pairs],
                 changed_codes=int((clean!=faulty).sum()),
                 changed_elements=int((weight!=changed).sum()))
    require(profile['changed_codes'] and profile['changed_elements'],'VOCAB_NO_CHANGE')
    return changed,profile

class RowSnapshot:
    """One indexed write per transition. Do not copy or restore unrelated rows."""
    def __init__(self, weight, rows, budget):
        from .storage import SlotLedger
        self.size=len(rows)*weight.shape[1]*weight.element_size()
        require(self.size<=min(budget,4<<20),'B3_SNAPSHOT_BUDGET')
        if weight.device.type=='npu':
            import torch_npu
            require(int(torch_npu.get_npu_format(weight))==2,'VOCAB_ND_REQUIRED')
        self.weight=weight
        self.identity=SlotLedger.identity(weight)
        self.indices=torch.tensor(rows,dtype=torch.long,device=weight.device)
        self.saved=weight.detach().index_select(0,self.indices)
        self.before_sha256=_hash(self.saved)

    def digest(self):
        from .storage import SlotLedger
        require(SlotLedger.identity(self.weight)==self.identity,'VOCAB_STORAGE_DRIFT')
        return _hash(self.weight.index_select(0,self.indices))

    def restore(self):
        self.digest()
        self.weight.index_copy_(0,self.indices,self.saved)
        after=self.digest()
        if after!=self.before_sha256:
            raise RuntimeError('B3_STORAGE_BYTES_NOT_RESTORED')
        return dict(bytes=self.size,before_sha256=self.before_sha256,restored_sha256=after)


class VocabularyPatch:
    """One private undo record for an owned, ordered group of token rows."""

    def __init__(self, module, ownership, rank, spec):
        from .storage import SlotLedger
        self.module = module
        self.original = module.weight
        self.identity = SlotLedger.identity(self.original)
        self.spec = spec
        self.owner = rank==ownership['owner']
        local = ownership['local'][str(rank)]
        self.rows = tuple(local)
        self.eligible = tuple(ownership['tokens'])
        self.changes, self.sealed, self.restored = [], [], []
        self.profile = None
        self.active = False
        self.check()

    def check(self):
        from .storage import SlotLedger
        w = self.module.weight
        require(w is self.original and SlotLedger.identity(w)==self.identity, 'VOCAB_STORAGE_DRIFT')
        shard = self.module.shard_indices
        a,b = shard.org_vocab_start_index,shard.org_vocab_end_index
        require(w.ndim==2 and w.dtype==torch.bfloat16 and w.is_contiguous() and not w.requires_grad
                and 0<=a<=b and b-a<=w.shape[0], 'VOCAB_STORAGE')
        require(len(self.eligible)>=2 and all(type(t) is int and t>=0 for t in self.eligible)
                and all(i<j for i,j in zip(self.eligible,self.eligible[1:]))
                and self.rows==tuple(t-a for t in self.eligible if a<=t<b)
                and len(self.rows)==(len(self.eligible) if self.owner else 0), 'VOCAB_OWNER_DRIFT')

    def install(self):
        self.check()
        require(not self.active and not self.changes and not self.restored, 'VOCAB_ALREADY_INSTALLED')
        if self.owner:
            saved = RowSnapshot(self.original,self.rows,self.spec.snapshot_cap_bytes)
            replacement, profile = quantized_rows(saved.saved,gain=self.spec.gain)
            self.check()
            require(saved.digest()==profile['source']==saved.before_sha256,'VOCAB_SNAPSHOT_DRIFT')
            self.changes.append(saved)
            self.profile = profile
            self.sealed.append(profile['result'])
            self.original.index_copy_(0,saved.indices,replacement)
        self.active = True
        self.verify()

    def verify(self):
        self.check()
        require(self.active and len(self.changes)==int(self.owner)
                and [b.digest() for b in self.changes]==self.sealed,'VOCAB_PATCH_DRIFT')

    def restore(self):
        self.check()
        while self.changes:
            saved = self.changes[-1]
            self.restored.append(saved.restore())
            self.changes.pop()
        self.active = False
