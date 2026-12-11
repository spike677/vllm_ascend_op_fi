"""Control-boundary snapshots of owned live allocations, including NZ padding.

Only used while the dedicated pilot API is drained and its scheduler paused.
No restoration from a caller-provided address, shape, byte string or old owner.
"""
import ctypes
import hashlib


def proof_limit_for_targets(count):
    # Daily API accepts at most eight requests, eight generated tokens.
    # Keep a bounded full cohort; reaching the cap still invalidates proof.
    if type(count) is not int or count<=0:raise ValueError('B3_KV_TARGET_COUNT_INVALID')
    return min(8192,max(256,count*8*8))


class SlotLedger:
    """Only owned new K slots. All D2H checks run at the actual free barrier."""
    def __init__(self, budget, proof_limit=8192):
        if type(proof_limit) is not int or not 1<=proof_limit<=8192:
            raise ValueError('B3_KV_PROOF_LIMIT_INVALID')
        self.budget = budget
        self.bytes = 0
        self.peak_bytes = 0
        self.entries = {}
        self.proofs = []
        self.proof_limit=proof_limit
        self.proof_records_total=0
        self.proof_records_dropped=0

    @staticmethod
    def identity(t):
        return (id(t), t.device, t.dtype, t.data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()))

    def capture(self, site, cache, slot_ids, notice, validation):
        import torch
        rid, generation = notice['request_id'], notice['request_generation']
        from .kv_slot_access import validate, read
        validate(cache)
        if not slot_ids or len(set(slot_ids)) != len(slot_ids) or min(slot_ids) < 0 or max(slot_ids) >= cache.shape[0]*cache.shape[1]:
            raise ValueError('B3_KV_SLOT_BOUNDS')
        allocation = notice['allocation_block_size']
        if type(allocation) is not int or allocation <= 0 or allocation % cache.shape[1]:
            raise ValueError('B3_KV_ALLOCATION_KERNEL_BLOCK_RATIO')
        owned = {page for group, page in notice['pages'] if group == notice['group_id']}
        if any(slot//allocation not in owned for slot in slot_ids):
            raise ValueError('B3_KV_SLOT_NOT_OWNED')
        key = (site, rid)
        from .kv_slot_ownership import check as check_slot_ownership
        check_slot_ownership(self.entries,key,cache,slot_ids)
        entry = self.entries.get(key)
        if entry is not None and (entry['generation'] != generation or entry['identity'] != self.identity(cache)):
            raise RuntimeError('B3_KV_REQUEST_OR_STORAGE_CHANGED')
        if entry is not None and entry['slots'].intersection(slot_ids):
            raise ValueError('B3_KV_LATER_LEGAL_REWRITE_REFUSED')
        size = len(slot_ids)*cache.shape[2]*cache.shape[3]*cache.element_size()
        if self.bytes + size > self.budget:
            raise ValueError('B3_KV_NEW_SLOT_BUDGET')
        index = torch.tensor(slot_ids, dtype=torch.int64, device=cache.device)
        saved = read(cache, index)
        if entry is None:
            entry = dict(cache=cache, identity=self.identity(cache), generation=generation,
                         slots=set(), writes=[], saved_slot_ids=[], read_count=torch.zeros((),dtype=torch.int64,device=cache.device))
            self.entries[key] = entry
        entry['slots'].update(slot_ids)
        entry['writes'].append((index, saved, validation, size))
        entry['saved_slot_ids'].append(list(slot_ids))
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)

    def supersede_by_legal_writer(self, site, notice, slot_ids):
        """An upcoming real writer owns these slots; never restore older bytes.

        A failed real writer subsequently quarantines the engine. This method
        does not fabricate recovery evidence for the discarded older lease.
        """
        import torch
        entry=self.entries.get((site,notice['request_id']))
        if entry is None:return
        if entry['generation']!=notice['request_generation']:
            raise RuntimeError('B3_KV_LEGAL_WRITER_GENERATION_CHANGED')
        overwritten=set(slot_ids);kept_writes=[];kept_ids=[]
        for ids,(index,saved,valid,size) in zip(entry['saved_slot_ids'],entry['writes']):
            keep=[i for i,slot in enumerate(ids) if slot not in overwritten]
            if len(keep)==len(ids):
                kept_writes.append((index,saved,valid,size));kept_ids.append(ids);continue
            retained=[ids[i] for i in keep]
            new_size=len(keep)*saved.shape[1]*saved.shape[2]*saved.element_size()
            self.bytes-=size-new_size
            if keep:
                choose=torch.tensor(keep,dtype=torch.int64,device=saved.device)
                kept_writes.append((index.index_select(0,choose),saved.index_select(0,choose),valid,new_size))
                kept_ids.append(retained)
        entry['writes'],entry['saved_slot_ids']=kept_writes,kept_ids
        entry['slots'].difference_update(overwritten)
        if not entry['slots']:del self.entries[(site,notice['request_id'])]

    def consumed(self, site, rid):
        entry = self.entries.get((site, rid))
        if entry is not None:
            entry['read_count'].add_(1)

    def release(self, notice):
        import torch
        from .kv_slot_access import read, write, validate
        rid = notice['request_id']
        selected = [(key,e) for key,e in self.entries.items() if key[1] == rid]
        owned = {page for group,page in notice['pages'] if group == notice['group_id']}
        # Prevalidate the entire request before writing any restoration bytes.
        for key,e in selected:
            validate(e['cache'])
            if e['generation'] != notice['request_generation'] or e['identity'] != self.identity(e['cache']):
                raise RuntimeError('B3_KV_FREE_GENERATION_OR_STORAGE_CHANGED')
            if any(slot//notice['allocation_block_size'] not in owned for slot in e['slots']):
                raise RuntimeError('B3_KV_FREE_PAGE_OWNERSHIP_CHANGED')
            if any(not bool(valid.item()) for _,_,valid,_ in e['writes']):
                raise RuntimeError('B3_KV_ACTUAL_SLOT_MAPPING_UNPROVEN')
            if int(e['read_count'].item()) <= 0:
                raise RuntimeError('B3_KV_REAL_CACHE_CONSUMER_MISSING')
        proofs = []
        for key,e in selected:
            for index,saved,valid,size in e['writes']:
                write(e['cache'],index,saved)
                restored=read(e['cache'],index)
                # Integer views compare NaN payloads and signed zeros exactly.
                if not torch.equal(saved.view(torch.int16),restored.view(torch.int16)):
                    raise RuntimeError('B3_KV_NEW_SLOT_BYTES_NOT_RESTORED')
                raw=saved.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                after=restored.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                if raw != after:
                    raise RuntimeError('B3_KV_NEW_SLOT_SHA_MISMATCH')
                proofs.append(dict(site=key[0],request_id=rid,generation=e['generation'],bytes=size,
                    before_sha256=hashlib.sha256(raw).hexdigest(),restored_sha256=hashlib.sha256(after).hexdigest(),
                    consumer_reads=int(e['read_count'].item()),boundary='ACTUAL_ENGINE_BEFORE_FREE'))
                self.bytes-=size
            del self.entries[key]
        self.proofs.extend(proofs)
        self.proof_records_total+=len(proofs)
        excess=max(0,len(self.proofs)-self.proof_limit)
        if excess:
            del self.proofs[:excess]
            self.proof_records_dropped+=excess
        return proofs


class DenseRegionSnapshot:
    """A contiguous ND subregion. Never restores the parent's unrelated bytes."""
    def __init__(self, tensor, budget):
        import torch
        if not tensor.is_contiguous() or tensor.requires_grad:
            raise ValueError('B3_DENSE_REGION_REQUIRED')
        if tensor.device.type == 'npu':
            import torch_npu
            if int(torch_npu.get_npu_format(tensor)) != 2:
                raise ValueError('B3_DENSE_REGION_ND_REQUIRED')
        self.tensor = tensor
        self.identity = SlotLedger.identity(tensor)
        self.size = tensor.numel() * tensor.element_size()
        if self.size > budget:
            raise ValueError('B3_SNAPSHOT_BUDGET')
        self.saved = tensor.detach().clone()
        self.before_sha256 = self.digest()

    def digest(self):
        import torch
        if SlotLedger.identity(self.tensor) != self.identity:
            raise RuntimeError('B3_STORAGE_IDENTITY_CHANGED')
        raw = self.tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    def restore(self):
        self.digest()
        self.tensor.copy_(self.saved)
        after = self.digest()
        if after != self.before_sha256:
            raise RuntimeError('B3_STORAGE_BYTES_NOT_RESTORED')
        return dict(bytes=self.size, before_sha256=self.before_sha256, restored_sha256=after)


class Snapshot:
    def __init__(self, tensor, budget):
        import torch
        self.tensor = tensor
        self.storage = tensor.untyped_storage()
        self.identity = self._identity()
        self.cpu = tensor.device.type == 'cpu'
        if self.cpu:
            self.size = tensor.numel() * tensor.element_size()
            if self.size > budget:
                raise ValueError('B3_SNAPSHOT_BUDGET')
            self.saved = tensor.clone()
        else:
            from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageWitness
            self.witness = PhysicalStorageWitness(tensor, maximum_bytes=budget)
            self.size = self.witness.size
            self.saved = self.witness.before
        self.before_sha256 = self.digest()

    def _identity(self):
        t = self.tensor
        return (id(t), t.device, t.dtype, t.data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()))

    def check(self):
        if self._identity() != self.identity or self.tensor.untyped_storage().data_ptr() != self.storage.data_ptr():
            raise RuntimeError('B3_STORAGE_IDENTITY_CHANGED')

    def digest(self):
        self.check()
        if self.cpu:
            raw = self.tensor.detach().contiguous().view(__import__('torch').uint8).numpy().tobytes()
        else:
            raw = self.witness.read()
        return hashlib.sha256(raw).hexdigest()

    def restore(self):
        self.check()
        if self.cpu:
            self.tensor.copy_(self.saved)
        else:
            # read() revalidates allocation length, format and owning stream.
            self.witness.read()
            data = ctypes.create_string_buffer(self.saved)
            code = self.witness.copy(self.storage.data_ptr(), self.size, data, self.size, 1)
            if code:
                raise RuntimeError('B3_RESTORE_COPY_FAILED:' + str(code))
            self.witness.stream.synchronize()
        after = self.digest()
        if after != self.before_sha256:
            raise RuntimeError('B3_STORAGE_BYTES_NOT_RESTORED')
        return dict(bytes=self.size, before_sha256=self.before_sha256, restored_sha256=after)
