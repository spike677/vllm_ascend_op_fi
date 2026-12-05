"""Control-boundary snapshots of owned live allocations, including NZ padding.

Only used while the dedicated pilot API is drained and its scheduler paused.
No restoration from a caller-provided address, shape, byte string or old owner.
"""
import ctypes
import hashlib


class SlotLedger:
    """Only owned new K slots. All D2H checks run at the actual free barrier."""
    def __init__(self, budget):
        self.budget = budget
        self.bytes = 0
        self.peak_bytes = 0
        self.entries = {}
        self.proofs = []

    @staticmethod
    def identity(t):
        return (id(t), t.device, t.dtype, t.data_ptr(), t.storage_offset(), tuple(t.shape), tuple(t.stride()))

    def capture(self, site, cache, slot_ids, notice, validation):
        import torch
        rid, generation = notice['request_id'], notice['request_generation']
        if cache.ndim != 4 or not cache.is_contiguous() or cache.dtype != torch.bfloat16:
            raise ValueError('B3_KV_CONTIGUOUS_BFLOAT16_4D_REQUIRED')
        if not slot_ids or len(set(slot_ids)) != len(slot_ids) or min(slot_ids) < 0 or max(slot_ids) >= cache.shape[0]*cache.shape[1]:
            raise ValueError('B3_KV_SLOT_BOUNDS')
        allocation = notice['allocation_block_size']
        owned = {page for group, page in notice['pages'] if group == notice['group_id']}
        if any(slot//allocation not in owned for slot in slot_ids):
            raise ValueError('B3_KV_SLOT_NOT_OWNED')
        key = (site, rid)
        entry = self.entries.get(key)
        if entry is not None and (entry['generation'] != generation or entry['identity'] != self.identity(cache)):
            raise RuntimeError('B3_KV_REQUEST_OR_STORAGE_CHANGED')
        if entry is not None and entry['slots'].intersection(slot_ids):
            raise ValueError('B3_KV_LATER_LEGAL_REWRITE_REFUSED')
        size = len(slot_ids)*cache.shape[2]*cache.shape[3]*cache.element_size()
        if self.bytes + size > self.budget:
            raise ValueError('B3_KV_NEW_SLOT_BUDGET')
        index = torch.tensor(slot_ids, dtype=torch.int64, device=cache.device)
        flat = cache.view(-1, cache.shape[2], cache.shape[3])
        saved = flat.index_select(0, index)
        if entry is None:
            entry = dict(cache=cache, identity=self.identity(cache), generation=generation,
                         slots=set(), writes=[], read_count=torch.zeros((),dtype=torch.int64,device=cache.device))
            self.entries[key] = entry
        entry['slots'].update(slot_ids)
        entry['writes'].append((index, saved, validation, size))
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)

    def consumed(self, site, rid):
        entry = self.entries.get((site, rid))
        if entry is not None:
            entry['read_count'].add_(1)

    def release(self, notice):
        import torch
        rid = notice['request_id']
        selected = [(key,e) for key,e in self.entries.items() if key[1] == rid]
        owned = {page for group,page in notice['pages'] if group == notice['group_id']}
        # Prevalidate the entire request before writing any restoration bytes.
        for key,e in selected:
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
            flat=e['cache'].view(-1,e['cache'].shape[2],e['cache'].shape[3])
            for index,saved,valid,size in e['writes']:
                flat.index_copy_(0,index,saved)
                restored=flat.index_select(0,index)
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
