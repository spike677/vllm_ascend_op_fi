"""D032/41. A scoped mutation of freshly published decode rows only."""
from dataclasses import dataclass

import torch

from .quant_squeeze_v2 import _hash, require
from .service_alias import equal_bits


@dataclass(frozen=True)
class Target:
    page: int
    offset: int
    position: int
    query: int
    published: torch.Tensor
    key: object = None


def barrier(x):
    if x.device.type=='npu':
        torch.npu.current_stream(x.device).synchronize()
    else:
        require(x.device.type=='cpu','TAIL_DEVICE')


class TailLease:
    """An adapter first proves exclusive writers and the live reader's page table.

    Take the rollback copy after comparing the *actual* slot with this
    step's writer. The adapter retains this object on failed verification.
    """
    def __init__(self,pool,targets,width,*,key_pool=None,measure=False):
        require(isinstance(pool,torch.Tensor) and pool.ndim==4 and
                type(width) is int and 0<width<pool.size(-1),'TAIL_WIDTH')
        require(pool.ndim==4 and pool.dtype==torch.bfloat16 and not pool.requires_grad and
                pool.shape[1]>0 and pool.shape[2]>0 and pool.stride(-1)==1 and
                (pool.size(2)==1 or pool.stride(2)==pool.size(3)) and
                pool.stride(1)>=pool.size(2)*pool.size(3) and
                pool.stride(0)>=pool.shape[1]*pool.stride(1),'TAIL_LAYOUT')
        if key_pool is not None:
            from .service_qsa_pages import geometry
            geometry((key_pool,pool))
        self.rows=[]
        self.entries=[]
        self.outstanding=False
        self.used=False
        self.measure=measure
        self.width=width
        self.pool=pool
        self.key_pool=key_pool
        self.changed=0
        occupied=set()
        queries=set()
        for t in targets:
            require(all(type(k) is int for k in (t.page,t.offset,t.position,t.query)) and
                    0<t.page<len(pool) and 0<=t.offset<pool.shape[1] and t.position>=0
                    and t.position%pool.shape[1]==t.offset and t.query>=0 and t.query not in queries
                    and (t.page,t.offset) not in occupied,'TAIL_ADDRESS')
            occupied.add((t.page,t.offset))
            queries.add(t.query)
            original=pool[t.page,t.offset]
            require(isinstance(t.published,torch.Tensor) and t.published.device==pool.device and
                    t.published.untyped_storage().data_ptr()!=pool.untyped_storage().data_ptr()
                    and equal_bits(original,t.published) and bool(torch.isfinite(original).all()),
                    'TAIL_PUBLICATION')
            if key_pool is not None:
                require(isinstance(t.key,torch.Tensor) and t.key.device==pool.device and
                        t.key.untyped_storage().data_ptr() not in (pool.untyped_storage().data_ptr(),
                            key_pool.untyped_storage().data_ptr()) and
                        bool(torch.isfinite(t.key).all()) and equal_bits(key_pool[t.page,t.offset],t.key),
                        'TAIL_KEY_PUBLICATION')
            else:
                require(t.key is None,'TAIL_JOINT_REPRESENTATION')
            normal=original.clone()
            expected=normal.clone()
            changed=int(torch.count_nonzero(normal[:,-width:]).item())
            if not changed:
                continue
            expected[:,-width:].zero_()
            self.rows.append((t,original,normal,expected))
            self.changed+=changed

    def _verify(self,t,live,ref):
        require(live.data_ptr()==self.pool[t.page,t.offset].data_ptr() and
                equal_bits(live,ref),'TAIL_VALUE_DRIFT')
        if self.key_pool is not None:
            require(equal_bits(self.key_pool[t.page,t.offset],t.key),'TAIL_KEY_DRIFT')

    def call(self,reader):
        require(not self.used,'TAIL_REPLAY')
        self.used=True
        if not self.rows:
            return reader()
        for t,live,normal,expected in self.rows:
            self._verify(t,live,normal)
        self.outstanding=True
        touched=[]
        try:
            for t,live,normal,expected in self.rows:
                touched.append((t,live,normal))
                for head in live.unbind(0):
                    head[-self.width:].zero_()
                self._verify(t,live,expected)
            result=reader()
            barrier(self.pool)
            for t,live,normal,expected in self.rows:
                self._verify(t,live,expected)
                if self.measure:
                    self.entries.append(dict(query=t.query,page=t.page,offset=t.offset,
                            position=t.position,width=self.width,heads=live.shape[0],
                            features=live.shape[1],before=_hash(normal),during=_hash(live),
                            published=_hash(t.published),
                            changed=int(torch.count_nonzero(normal[:,-self.width:]).item()),
                            preserved=_hash(live[:,:-self.width]),
                            original_prefix=_hash(normal[:,:-self.width]),
                            zeroed=_hash(live[:,-self.width:]),
                            key=_hash(t.key) if t.key is not None else None))
        finally:
            # Even an exception in the reader must wait for enqueued work. A
            # failed barrier or restore keeps the lease and blocks detachment.
            barrier(self.pool)
            for t,live,normal in touched:
                require(live.data_ptr()==self.pool[t.page,t.offset].data_ptr(),'TAIL_REBOUND')
                for dst,src in zip(live.unbind(0),normal.unbind(0),strict=True):
                    dst[-self.width:].copy_(src[-self.width:])
            barrier(self.pool)
            for i,(t,live,normal) in enumerate(touched):
                self._verify(t,live,normal)
                if self.measure and i<len(self.entries):
                    self.entries[i]['restored']=_hash(live)
                    if self.key_pool is not None:
                        self.entries[i]['key_after']=_hash(self.key_pool[t.page,t.offset])
            self.outstanding=False
        return result
