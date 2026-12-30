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

def slices(weight,ids):
    # Each lane spans the complete token group. This preserves the channel
    # center and peak across all rows, even when a single row exceeds 64 KiB.
    width=max(1,65536//(len(ids)*4))
    for start in range(0,weight.shape[1],width):
        view=weight[:,start:start+width]
        yield view,view.index_select(0,ids).cpu()


def row_digest(weight,rows):
    from hashlib import sha256
    ids=torch.tensor(rows,dtype=torch.long,device=weight.device)
    h=sha256()
    for _,data in slices(weight,ids):
        h.update(data.contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def stream_rows(weight,rows,gain):
    """Two bounded passes. Prove the collision before starting the first write."""
    from hashlib import sha256
    if weight.device.type=='npu':
        import torch_npu
        require(int(torch_npu.get_npu_format(weight))==2,'VOCAB_ND_REQUIRED')
    ids=torch.tensor(rows,dtype=torch.long,device=weight.device)
    initial=row_digest(weight,rows)
    hashes=[[sha256() for _ in rows] for _ in range(4)]
    expected=sha256()
    nonzero=False
    changes=0
    def evaluate(x):
        y=x.float()
        center=y.mean(0)
        residue=(y-center).t().contiguous()
        peak=residue.abs().amax(1,keepdim=True)
        step=torch.where(peak==0,torch.ones_like(peak),peak/127)
        q=torch.round(residue/step).clamp(-128,127).to(torch.int8)
        bad,step2=_encode(residue,q,step,Squeeze('requant_scale',gain))
        ref=(center+(q.float()*step).t()).to(x.dtype)
        target=(center+(bad.float()*step2).t()).to(x.dtype).contiguous()
        require(bool(torch.isfinite(ref).all() and torch.isfinite(target).all()),'VOCAB_NONFINITE_RESULT')
        return ref,q.t(),target
    for _,x in slices(weight,ids):
        ref,q,target=evaluate(x)
        for bank,t in zip(hashes,(x,ref,q,target),strict=True):
            for h,b in zip(bank,t.contiguous().view(torch.uint8).numpy(),strict=True):
                h.update(b)
        expected.update(target.view(torch.uint8).numpy())
        nonzero|=bool((target!=0).any())
        changes+=int((target!=x).sum())
    for bank in hashes[:3]:
        require(len({h.digest() for h in bank})==len(ids),'VOCAB_COLLISION_AT_BASELINE')
    seen={}
    pairs=[]
    for i,h in enumerate(hashes[3]):
        first=seen.setdefault(h.digest(),i)
        if first!=i:
            pairs.append([first,i])
    require(pairs and changes and nonzero and row_digest(weight,rows)==initial,'VOCAB_COLLISION_NOT_ESTABLISHED')
    for view,x in slices(weight,ids):
        view.index_copy_(0,ids,evaluate(x)[-1].to(weight.device))
    return dict(source=initial,result=expected.hexdigest(),gain=gain,
                shape=[len(rows),weight.shape[1]],equal_rows=pairs,changed_elements=changes)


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
        self.active = self.streaming = False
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

    def install(self, *, streaming=False):
        self.check()
        require(not self.active and not self.changes and not self.restored, 'VOCAB_ALREADY_INSTALLED')
        self.streaming=streaming
        if self.owner and streaming:
            self.profile=stream_rows(self.original,self.rows,self.spec.gain)
            self.sealed.append(self.profile['result'])
        elif self.owner:
            saved = RowSnapshot(self.original,self.rows,4<<20)  # Offline replay only.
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
        if self.streaming:
            require(self.active and not self.changes and
                    (not self.owner or [row_digest(self.original,self.rows)]==self.sealed),
                    'VOCAB_PATCH_DRIFT')
            return
        require(self.active and len(self.changes)==int(self.owner)
                and [b.digest() for b in self.changes]==self.sealed,'VOCAB_PATCH_DRIFT')

    def reloaded(self):
        self.check()
        if not self.owner:
            return []
        actual=row_digest(self.original,self.rows)
        require(actual==self.profile['source'],'VOCAB_RELOAD_BYTES')
        return [dict(field='weight',bytes=len(self.rows)*self.original.shape[1]*self.original.element_size(),
                     before_sha256=self.profile['source'],restored_sha256=actual)]

    def restore(self):
        self.check()
        require(not self.streaming,'RESTART_REQUIRED')
        while self.changes:
            saved = self.changes[-1]
            self.restored.append(saved.restore())
            self.changes.pop()
        self.active = False
