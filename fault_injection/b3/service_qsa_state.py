"""Bounded decode history. Address controls retain two clean rows per active sequence."""
from dataclasses import dataclass
from collections import Counter

import torch

from .primitives import key_quant
from .service_key_reference import key_reference
from .quant_squeeze_v2 import require, _hash
from .service_alias import equal_bits
from .service_qsa_pages import Row


@dataclass(frozen=True)
class Stored:
    row: Row
    key: torch.Tensor
    value: torch.Tensor
    # The normal rotated operand is kept only for comparison, never used for restoration.
    operand: torch.Tensor
    displaced: object = None
    lattice: object = None
    anchor: object = None
    value_operand: object = None

    def precedes(self, current, fresh):
        old,new=self.row.owner,current.owner
        return (new.sequence==old.sequence and new.sequence not in fresh and
                old.request_slot==new.request_slot and new.position==old.position+1 and
                self.row.page()==current.page() and current.slot()==self.row.slot()+1)

    def prove(self, caches):
        for ref,cache in zip((self.key,self.value),caches,strict=True):
            live=cache[self.row.page(),self.row.slot()%self.row.page_size]
            require(equal_bits(ref,live),'QSA_STORED_ROW_CHANGED')

    def edge(self, following):
        result=dict(request_slot=self.row.owner.request_slot,position=self.row.owner.position,
                    page=self.row.page(),slot=self.row.slot(),next_position=following.owner.position,
                    next_slot=following.slot(),source=_hash(self.operand),key=_hash(self.key),
                    value=_hash(self.value))
        if self.value_operand is not None:
            result['value_source']=_hash(self.value_operand)
        if self.displaced and self.anchor:
            result['seed']=self.anchor.edge(following)
        return result


class MainWrite:
    """Plan before touching memory. Leave prefill, padding and the index stream intact."""
    def __init__(self, spec, caches, rows, key, value, mapping, prior, fresh, *, measure=False):
        self.caches=caches
        require(all(r.page_size==caches[0].shape[1] for r in rows),'QSA_PAGE_DRIFT')
        self.decoded=tuple(row for row in rows if not row.prefill)
        require(len({row.request for row in self.decoded})==len(self.decoded)>0,'QSA_DECODE_COUNT')
        n=len(rows)
        h,w=caches[0].shape[-2:]
        require(value.shape==key.shape and key.shape[0]>=n and
                key.shape[1:] in ((h,w),(h*w,)) and
                key.dtype==value.dtype==caches[0].dtype and mapping.ndim==1 and
                mapping.numel()==key.shape[0] and mapping.device==key.device==value.device==caches[0].device,
                'QSA_STORE_ARGUMENTS')
        require(key.untyped_storage().data_ptr() not in
                {t.untyped_storage().data_ptr() for t in caches} and
                value.untyped_storage().data_ptr() not in
                {t.untyped_storage().data_ptr() for t in caches},'QSA_OPERAND_ALIAS')
        require(mapping.dtype in (torch.int32,torch.int64) and
                (mapping.numel()==n or bool((mapping[n:]<0).all())),'QSA_PADDING_WRITER')
        if spec.mode=='misdirect_kv':
            require(len({r.slot() for r in rows})==n and
                    all(int(mapping[r.query].item())==r.slot() for r in rows),'QSA_ADDRESS_MAPPING')
        self.quant=spec.mode=='key_post_int4'
        self.gain=spec.gain
        self.tail=spec.mode=='tail_column'
        self.joint_address=spec.mode=='misdirect_kv'
        require(self.quant or self.tail or
                ((spec.mode=='misdirect_k' or self.joint_address) and type(spec.gain) is int
                 and spec.gain==1),'QSA_WRITE_SPEC')
        self.writes={}
        self.following={}
        self.key=key.clone() if self.quant else key
        self.value=value
        self.mapping=mapping
        self.seeds=[]
        self.counters=Counter()
        self.checked=set()
        self.changed_queries=set()
        self.read_queries=set()
        self.examples=[]
        targets={row.slot() for row in rows}
        # A row represents a single scheduled decode position. A new request cannot
        # inherit proof from a previous occupant of the request index or page.
        for row in self.decoded:
            seq=row.owner.sequence
            prev=prior.get(seq)
            if prev is not None and prev.precedes(row,fresh):
                prev.prove(caches)
                if prev.displaced:
                    prev.displaced.prove(caches)
                self.following[seq]=prev
            else:
                prev=None
            q=row.query
            k=key[q].reshape(h,w).clone()
            v=value[q].reshape(h,w).clone()
            require(bool(torch.isfinite(k).all() & torch.isfinite(v).all()),'QSA_NONFINITE_OPERAND')
            if self.tail:
                require(spec.gain<w,'QSA_TAIL_WIDTH')
                self.writes[seq]=Stored(row,k,v,k)
                continue
            if self.quant:
                lattice={} if measure else None
                result,valid=key_quant(k.unsqueeze(0),granularity='token',format='integer',
                                       gain=spec.gain,witness=lattice)
                require(bool(valid),'QSA_BAD_KEY')
                self.key[q].copy_(result[0].reshape_as(key[q]))
                self.writes[seq]=Stored(row,result[0],v,k,lattice=lattice)
                changed=not equal_bits(k,result[0])
                if changed:
                    self.changed_queries.add(q)
                self.counters['changed']+=int(changed)
                continue
            if self.joint_address:
                self.route_pair(row,prev,k,v,targets,fresh)
                continue
            # A fresh suffix has no trustworthy old contents. Seed it from this
            # sequence's previous decode only. Never expose uninitialised or recycled bytes.
            # Require another clean decode before choosing a new destination.
            if (prev is None or prev.displaced or equal_bits(prev.key,k) or
                    row.slot()%row.page_size==row.page_size-1):
                self.writes[seq]=Stored(row,k,v,k)
                continue
            require(prev.row.slot() not in targets,'QSA_DUPLICATE_DESTINATION')
            targets.add(prev.row.slot())
            if not self.seeds:
                self.mapping=mapping.clone()
                self.value=value.clone()
            # Both paths share a K/V mapping. Re-write the destination V unchanged
            # and place the actual new V in the logical row before the single store.
            self.mapping[q]=prev.row.slot()
            self.value[q].copy_(prev.value.reshape_as(value[q]))
            moved=Stored(prev.row,k,prev.value,prev.key)
            seeded=Stored(row,prev.key,v,k,moved)
            self.seeds.append(seeded)
            self.writes[seq]=seeded
            self.counters['changed']+=1

    def route_pair(self,row,prev,k,v,targets,fresh):
        from .service_kv_address import adjacent_write
        seq=row.owner.sequence
        # Retain at most one clean predecessor, without linking the full history.
        older=None
        if prev is not None and not prev.displaced:
            older=Stored(prev.row,prev.key,prev.value,prev.operand)
        self.writes[seq]=Stored(row,k,v,k,anchor=older)
        if older is None or prev.anchor is None or row.slot()%row.page_size==row.page_size-1:
            return
        original=prev.anchor
        require(original.precedes(prev.row,fresh) and original.displaced is None
                and original.row.slot() not in targets and prev.row.slot() not in targets,
                'QSA_ADDRESS_HISTORY')
        original.prove(self.caches)
        wrong=adjacent_write((original.key,original.value),(prev.key,prev.value),(k,v),
                             source=row.slot(),destination=prev.row.slot(),
                             seed=original.row.slot(),page_size=row.page_size)
        if wrong is None:
            self.counters['indistinct_address_control']+=1
            return
        targets.update((wrong,original.row.slot()))
        if not self.seeds:
            self.mapping=self.mapping.clone()
        self.mapping[row.query]=wrong
        # Pass unmodified K and V to the same native store. No V repair.
        moved=Stored(prev.row,k,v,prev.key,value_operand=prev.value)
        record=Stored(row,original.key,original.value,k,moved,anchor=original,value_operand=v)
        self.seeds.append(record)
        self.writes[seq]=record
        self.counters['changed']+=1
        self.changed_queries.add(row.query)
        self.counters['address_pairs']+=1

    def seed(self):
        for record in self.seeds:
            pos=record.row.slot()%record.row.page_size
            self.caches[0][record.row.page(),pos].copy_(record.key)
            self.caches[1][record.row.page(),pos].copy_(record.value)
            record.prove(self.caches)

    def before_read(self, rows):
        for row in rows:
            actual=self.writes[row.owner.sequence]
            require(actual.row==row and row.query not in self.checked,'QSA_GBSA_ORDER')
            actual.prove(self.caches)
            if actual.displaced:
                actual.displaced.prove(self.caches)
                if self.joint_address:
                    actual.anchor.prove(self.caches)
            prev=self.following.get(row.owner.sequence)
            if prev and not actual.displaced:
                prev.prove(self.caches)
                if prev.displaced:
                    prev.displaced.prove(self.caches)
                    if self.joint_address:
                        prev.anchor.prove(self.caches)

    def tail_lease(self,rows,visible,sample):
        from .service_tail import TailLease, Target
        targets=[]
        for row,positions in zip(rows,visible,strict=True):
            if row.owner.position in positions:
                r=self.writes[row.owner.sequence]
                targets.append(Target(row.page(),row.slot()%row.page_size,row.owner.position,row.query,r.value,r.key))
        return TailLease(self.caches[1],targets,self.gain,key_pool=self.caches[0],measure=sample)

    def consumed(self, rows, visible, *, sample):
        for row,position_set in zip(rows,visible,strict=True):
            require(row.query not in self.checked,'QSA_DUPLICATE_READ')
            self.checked.add(row.query)
            self.counters['writers']+=1
            if row.owner.position in position_set:
                self.counters['current_visible']+=1
            if self.tail:
                self.writes[row.owner.sequence].prove(self.caches)
                continue
            prev=self.following.get(row.owner.sequence)
            if (not prev or prev.row.owner.position not in position_set or
                    (not self.joint_address and equal_bits(prev.key,prev.operand))):
                continue
            if self.quant:
                self.read_queries.add(row.query)
                self.counters['read_quantized']+=1
            else:
                if not prev.displaced or prev.displaced.row.owner.position not in position_set:
                    continue
                self.read_queries.add(row.query)
                self.counters['read_misdirected']+=1
                if self.joint_address:
                    self.counters['read_address_pairs']+=1
            if sample and len(self.examples)<8:
                result=prev.edge(row)
                if prev.displaced:
                    result['destination']=prev.displaced.edge(row)
                if self.quant:
                    # A bounded, independent CPU reference on the sampled operand.
                    # Keep only digests and counts. Do not replay the model operator.
                    result['reference']=key_reference(prev.operand,prev.key,self.gain,lattice=prev.lattice)
                self.examples.append(result)
