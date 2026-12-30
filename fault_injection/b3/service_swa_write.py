"""Uncompressed SWA writer. The single published row is used as both key and value."""
from collections import Counter
from dataclasses import dataclass

import torch

from .primitives import key_quant
from .service_key_reference import key_reference
from .quant_squeeze_v2 import require, _hash
from .service_alias import equal_bits


@dataclass(frozen=True)
class JointRow:
    position: int
    page: int
    offset: int
    normal: torch.Tensor
    written: torch.Tensor
    moved: object = None
    lattice: object = None
    anchor: object = None
    sequence: object = None

    def previous(self,pos,page,offset):
        return self.position+1==pos and page==self.page and self.offset+1==offset

    def verify(self,pool):
        require(equal_bits(pool[self.page,self.offset,0],self.written),'TEXT_JOINT_CHANGED')
        if self.moved is not None:
            self.moved.verify(pool)
            if self.anchor is not None:
                self.anchor.verify(pool)

    def evidence(self):
        return dict(position=self.position,page=self.page,offset=self.offset,
                    normal=_hash(self.normal),written=_hash(self.written))


class JointWrite:
    """Only decode slots of one generation. Proof is retired on cancellation or a gap."""
    def __init__(self, spec, cache, indices, normal, state, prompt_lengths, prior, fresh, *, measure=False):
        self.quant=spec.mode=='key_post_int4'
        self.tail=spec.mode=='tail_column'
        self.full_address=spec.mode=='misdirect_kv'
        require(self.tail or self.quant or
                ((self.full_address or spec.mode=='misdirect_k') and type(spec.gain) is int
                 and spec.gain==1),'TEXT_JOINT_RULE')
        spans=state['info'][0]
        n=state['shape']
        proof=state['proof']
        coords=state['coords']
        width=normal.size(-1)
        page_size=cache.size(1)
        self.first=state.get('rotary_start')
        require(not self.quant or type(self.first) is int and 0<=self.first<width,'TEXT_JOINT_ROTARY')
        require(cache.ndim==4 and page_size>0 and cache.shape[2:]==(1,width)
                and cache.dtype==normal.dtype==torch.bfloat16 and normal.shape==(n,width)
                and cache.stride(-1)==1 and cache.stride(1)==width and cache.stride(0)>=page_size*width
                and indices.shape==(n,2) and indices.cpu().tolist()==coords
                and normal.untyped_storage().data_ptr()!=cache.untyped_storage().data_ptr()
                and proof['left']>=2 and len(prompt_lengths)==len(spans),'TEXT_JOINT_ARGUMENTS')
        self.pool=cache
        self.indices=indices
        self.payload=normal
        self.expected=normal
        self.records={}
        self.tail_targets=[]
        self.eligible=[]
        self.seeds=[]
        self.gain=spec.gain
        self.counts=Counter()
        touched=set(map(tuple,coords))
        require(len(touched)==n,'TEXT_JOINT_OVERLAP')
        for i,part in enumerate(spans):
            seq=part.sequence
            q=part.start
            pos=proof['lengths'][i]-1
            if part.stop-q!=1 or pos<prompt_lengths[i]:
                self.counts['prefill']+=1
                continue
            page,offset=coords[q]
            block=pos//page_size
            first,pages=proof['live'][i]
            require(pos%page_size==offset and first<=block<first+len(pages)
                    and pages[block-first]==page,'TEXT_JOINT_PAGE')
            src=normal[q].clone()
            require(bool(torch.isfinite(src).all()),'TEXT_JOINT_NONFINITE')
            prev=prior.get(seq)
            if prev is None or seq in fresh or not prev.previous(pos,page,offset):
                prev=None
            if prev is not None:
                if self.full_address:
                    require(prev.sequence==seq,'TEXT_JOINT_SEQUENCE')
                prev.verify(cache)
                if not equal_bits(prev.normal,prev.written) and (self.quant or prev.moved is not None):
                    self.eligible.append((q,prev))
            self.counts['writers']+=1
            if self.tail:
                from .service_tail import Target
                self.records[seq]=JointRow(pos,page,offset,src,src)
                self.tail_targets.append(Target(page,offset,pos,q,src.view(1,-1)))
            elif self.quant:
                if self.payload is normal:
                    self.expected=self.payload=normal.clone()
                lattice={} if measure else None
                tail,finite=key_quant(src[None,None,self.first:],granularity='token',format='integer',
                                      gain=spec.gain,witness=lattice)
                require(bool(finite),'TEXT_JOINT_ENCODING')
                self.payload[q,self.first:].copy_(tail[0,0])
                dst=self.payload[q].clone()
                require(equal_bits(src[:self.first],dst[:self.first]),'TEXT_JOINT_PREFIX')
                self.records[seq]=JointRow(pos,page,offset,src,dst,lattice=lattice)
                self.counts['changed']+=int(not equal_bits(src,dst))
            elif self.full_address:
                self.route_joint(seq,q,pos,page,offset,prev,src,touched,indices,normal)
            elif prev is not None and prev.moved is None and offset!=page_size-1 and not equal_bits(prev.written,src):
                target=(page,prev.offset)
                require(target not in touched,'TEXT_JOINT_COLLISION')
                touched.add(target)
                if self.indices is indices:
                    self.indices=indices.clone()
                    self.expected=normal.clone()
                self.indices[q,1]=prev.offset
                self.expected[q].copy_(prev.written)
                moved=JointRow(prev.position,page,prev.offset,prev.written,src)
                current=JointRow(pos,page,offset,src,prev.written,moved)
                self.records[seq]=current
                self.seeds.append(current)
                self.counts['changed']+=1
            else:
                self.records[seq]=JointRow(pos,page,offset,src,src)

    def route_joint(self,seq,q,pos,page,offset,prev,src,touched,indices,normal):
        from .service_kv_address import adjacent_write
        older=None
        if prev is not None and prev.moved is None:
            require(prev.sequence==seq,'TEXT_JOINT_SEQUENCE')
            older=JointRow(prev.position,page,prev.offset,prev.normal,prev.written,sequence=seq)
        self.records[seq]=JointRow(pos,page,offset,src,src,anchor=older,sequence=seq)
        if older is None or prev.anchor is None or offset==self.pool.size(1)-1:
            return
        original=prev.anchor
        require(original.sequence==seq and original.previous(prev.position,page,prev.offset) and original.moved is None
                and (page,original.offset) not in touched and (page,prev.offset) not in touched,
                'TEXT_JOINT_HISTORY')
        original.verify(self.pool)
        wrong=adjacent_write((original.written,),(prev.written,),(src,),
                             source=offset,destination=prev.offset,seed=original.offset,page_size=self.pool.size(1))
        if wrong is None:
            self.counts['indistinct_address_control']+=1
            return
        touched.update(((page,wrong),(page,original.offset)))
        if self.indices is indices:
            self.indices=indices.clone()
            self.expected=normal.clone()
        self.indices[q,1]=wrong
        self.expected[q].copy_(original.written)
        moved=JointRow(prev.position,page,prev.offset,prev.written,src)
        current=JointRow(pos,page,offset,src,original.written,moved,anchor=original,sequence=seq)
        self.records[seq]=current
        self.seeds.append(current)
        self.counts.update(changed=1,address_pairs=1)

    def seed(self):
        for record in self.seeds:
            # Only the newly assigned slot, never its uninitialised previous contents.
            buf=self.pool[record.page,record.offset,0]
            buf.copy_(record.written)
            require(equal_bits(buf,record.written),'TEXT_JOINT_SEED')

    def joined(self, sample):
        # Called only after the framework joins its native write stream.
        for record in self.records.values():
            record.verify(self.pool)
        reads=[]
        for query,prev in self.eligible:
            prev.verify(self.pool)
            self.counts['read_quantized' if self.quant else 'read_misdirected']+=1
            if self.full_address:
                self.counts['read_address_pairs']+=1
            if sample and len(reads)<8:
                row=prev.evidence()
                row.update(query=query,next_position=prev.position+1,next_offset=prev.offset+1)
                if self.quant:
                    ref=key_reference(prev.normal,prev.written,self.gain,first=self.first,lattice=prev.lattice)
                    row.update(reference=ref['key'],prefix=_hash(prev.normal[:self.first]),proof=ref,
                               saved_prefix=_hash(prev.written[:self.first]),scale=ref['scale'],
                               changed=ref['changed'])
                else:
                    row['destination']=prev.moved.evidence()
                    if self.full_address:
                        row['seed']=prev.anchor.evidence()
                reads.append(row)
        return reads
