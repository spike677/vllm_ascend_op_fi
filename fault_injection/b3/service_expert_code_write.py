"""In-place, whole-writer expert code offsets on proven, unpadded fields.

The preflight/reader has no write operation. This internal adapter is
intended only for drained, pre-committed physical owners, never the
read-only Worker extension. No caller-provided pointers, paths or byte
offsets, and no implicit full-weight backup or strategy change.
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256

from .environment import fingerprint
from .service_expert_ownership import require
from .service_persistent_write import Offset, translate_codes


CODE_BLOCK_BYTES = 65536


class _WeightBlocks:
    """The local allocation itself determines the finite sequence of blocks."""
    block=CODE_BLOCK_BYTES

    def __init__(self, value, offset, size):
        import torch
        require(value.dtype==(torch.int32 if offset.bits==4 else torch.int8)
                and value.ndim in ((3,) if offset.bits==4 else (2,3))
                and not value.requires_grad and value.storage_offset()==0
                and value.is_contiguous() and 0<size==value.numel()*value.element_size()
                and value.untyped_storage().nbytes()==size,'EP_CODE_ALLOCATION')
        self.tensor=value
        self.size=size
        self.reader=None
        if value.device.type=='cpu':
            # A dtype view created under inference_mode can have its own
            # inference identity even when the writer is versioned. Preserve
            # the original dtype and shared version counter for CPU copies.
            self.width=value.element_size()
            require(self.block%self.width==0,'EP_CODE_WIDTH')
            self.flat=value.reshape(-1)
        else:
            from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageReader
            self.reader=PhysicalStorageReader(value,maximum_bytes=size,packed_nz_int32=offset.bits==4)
            require(self.reader.size==size and
                    (self.reader.format==29 or (offset.bits==8 and self.reader.format==2)),
                    'EP_CODE_FORMAT')

    def inputs(self):
        if self.reader is not None:
            yield from self.reader.chunks(block_bytes=self.block)
            return
        for i in range(0,self.size,self.block):
            yield self.flat[i//self.width:(i+self.block)//self.width].numpy().tobytes()

    def write(self, at, raw, target):
        import torch
        n=len(raw)
        require(type(at) is int and 0<=at<self.size and at%self.block==0
                and n==len(target)==min(self.block,self.size-at),'EP_CODE_RANGE')
        if self.reader is None:
            require(at%self.width==n%self.width==0,'EP_CODE_WIDTH')
            portion=self.flat[at//self.width:(at+n)//self.width]
            require(portion.numpy().tobytes()==raw,'EP_CODE_SOURCE')
            portion.copy_(torch.frombuffer(bytearray(target),dtype=self.flat.dtype))
            require(portion.numpy().tobytes()==target,'EP_CODE_READBACK')
            return
        # The persistent adapter owns this transfer. The reader checks
        # the original tensor, backing, format, stream and range on both
        # sides of the synchronous H2D transfer. No alternate storage.
        import ctypes
        witness=self.reader
        require(witness._copy_to_host(at,n)==raw,'EP_CODE_SOURCE')
        result=witness.copy(witness.storage.data_ptr()+at,n,ctypes.create_string_buffer(target),n,1)
        require(result==0,'EP_CODE_TRANSFER')
        witness.stream.synchronize()
        require(witness._copy_to_host(at,n)==target,'EP_CODE_READBACK')


def write_linear_codes(tensor, offset, before, target, changed):
    """Apply the same pointwise translation to a complete, audited linear backing."""
    require(offset.bits == 8 and tensor.ndim == 2, 'LINEAR_CODE_FORMAT')
    transport = _WeightBlocks(tensor, offset, before['nbytes'])
    table, delta = translate_codes(offset)
    old, new = sha256(), sha256()
    at = writes = untouched = edits = 0
    for raw in transport.inputs():
        translated = raw.translate(table)
        old.update(raw)
        new.update(translated)
        if raw != translated:
            transport.write(at, raw, translated)
            edits += raw.translate(delta).count(1)
            writes += 1
        else:
            untouched += 1
        at += len(raw)
    require(at == transport.size == target['nbytes'] and edits == changed
            and old.hexdigest() == before['sha256'] and new.hexdigest() == target['sha256']
            and bool(writes) == bool(edits), 'LINEAR_CODE_DIGEST')
    return dict(versions=writes if transport.reader is None else 0,
                written_blocks=writes, unchanged_blocks=untouched, changed_codes=edits)


def inspect(layer):
    offset=Offset(layer.bits,layer.spec.gain)
    fields={}
    for d in layer.domains:
        sizes=[layer.fields[k].numel()*layer.fields[k].element_size() for k in d.weights]
        require(0<max(sizes)<=512<<20,'EP_CODE_OBJECT')
        results=d.inspect_weights(layer.fields,offset,maximum_bytes=max(sizes))
        fields[d.projection]={k:asdict(v) for k,v in results.items()}
    require(fingerprint(fields)==layer.proposal,'EP_CODE_STALE')
    return fields


def _count_slots(counts,delta,start,stride):
    """Accumulate per-expert changed codes from the block already in memory."""
    at=0
    while at<len(delta):
        index,offset=divmod(start+at,stride)
        end=min(at+stride-offset,len(delta))
        counts[index]+=delta.count(1,at,end)+2*delta.count(2,at,end)
        at=end


def install(layer):
    """Validate the source and result of every physical field in its own order."""
    from .service_projection_binding import slot_layout
    offset=Offset(layer.bits,layer.spec.gain)
    table,changes=translate_codes(offset)
    increments=Counter()
    for domain in layer.domains:
        for key in domain.weights:
            expected=layer.expected[domain.projection][key]
            value=layer.fields[key]
            before=slot_layout(key,value)
            transport=_WeightBlocks(value,offset,expected['nbytes'])
            # Only split a verified ND stack or an independently backed
            # list element. Equal byte counts alone do not locate an NZ slot.
            n=1 if '_list.' in key else domain.slots
            require(transport.size%n==0 and (n==1 or value.shape[0]==n),'EP_CODE_SLOT_SHAPE')
            known=n==1 or transport.reader is None or transport.reader.format==2
            counts=[0]*n if known else None
            pos=changed=0
            original,target=sha256(),sha256()
            for raw in transport.inputs():
                payload=raw.translate(table)
                original.update(raw)
                target.update(payload)
                if payload!=raw:
                    delta=raw.translate(changes)
                    changed+=delta.count(1)+2*delta.count(2)
                    if known:
                        _count_slots(counts,delta,pos,transport.size//n)
                    layer.attempted+=1
                    transport.write(pos,raw,payload)
                    if transport.reader is None:
                        increments[before[:2]]+=1
                    layer.written+=1
                else:
                    layer.unchanged_blocks+=1
                pos+=len(raw)
            require(pos==expected['nbytes'] and original.hexdigest()==expected['before']
                    and target.hexdigest()==expected['target'] and changed==expected['changed'],
                    'EP_CODE_DIGEST')
            if known:
                require(sum(counts)==changed,'EP_CODE_SLOT_COUNT')
            layer.deltas[key]=counts
    return increments


def verify(layer):
    from .service_reload_evidence import bytes_of
    blocks=total=changed=0
    for d in layer.domains:
        for key in d.weights:
            proof=layer.expected[d.projection][key]
            current=bytes_of(layer.fields[key],expert_weight=True)
            require(current['sha256']==proof['target'] and current['nbytes']==proof['nbytes'],
                    'EP_CODE_DIGEST')
            total+=proof['nbytes']
            changed+=proof['changed']
            step=_WeightBlocks.block
            blocks+=(proof['nbytes']+step-1)//step
    require(layer.attempted==layer.written and layer.written+layer.unchanged_blocks==blocks
            and bool(changed)==bool(layer.written),'EP_CODE_BLOCK_COUNT')
    return dict(bytes_verified=total,changed_codes=changed,
                unchanged_blocks=layer.unchanged_blocks,slot_copies=layer.written)
