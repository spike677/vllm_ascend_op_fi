"""Join 0.30 overlap preparation to its later QMM without guessing provenance.

The runtime adapter records the actual producer return and consumes it once.
A producer must record an actual return
from prepare_input_for_overlap; reading PreparedLinearInput alone cannot
prove the original floating input, frame, request, or owner.
"""
from dataclasses import dataclass
import torch


def pair(value, declared_type):
    if type(value) is not declared_type:
        raise ValueError('M4_PREPARED_TYPE_UNPROVEN')
    q, scale, output_dtype = value.quantized, value.scale, value.output_dtype
    if not isinstance(q, torch.Tensor) or not isinstance(scale, torch.Tensor):
        raise ValueError('M4_PREPARED_TENSORS_REQUIRED')
    if q.dtype != torch.int8 or scale.dtype != torch.float32 or q.device != scale.device:
        raise ValueError('M4_PREPARED_DTYPE_DEVICE_UNPROVEN')
    if output_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError('M4_PREPARED_OUTPUT_DTYPE_UNPROVEN')
    # Mirror the actual 0.30 apply branch. squeeze must be a view, never a copy.
    if scale.ndim == 2:
        if q.ndim != 3 or q.shape[1] != 1 or scale.shape[1] != 1:
            raise ValueError('M4_PREPARED_SQUEEZE_LAYOUT_UNPROVEN')
        q, scale = q.squeeze(1), scale.squeeze(1)
    if q.ndim != 2 or scale.ndim != 1 or q.shape[0] != scale.shape[0] or not q.numel():
        raise ValueError('M4_PREPARED_ROW_JOIN_UNPROVEN')
    return q, scale, output_dtype


def tensor_identity(tensor):
    return (tensor.device, tensor.dtype, tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()))


@dataclass
class Record:
    prepared: object
    source: torch.Tensor
    context: tuple
    tensor_ids: tuple
    snapshots: tuple
    bytes: int


class PreparedInputLedger:
    """Bounded owner/frame ledger, consumed once by that scheme's apply."""
    def __init__(self, limit=256, byte_limit=64*1024*1024):
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError('M4_PREPARED_LEDGER_LIMIT')
        self.limit = limit
        if type(byte_limit) is not int or not 1 <= byte_limit <= 64*1024*1024:
            raise ValueError('M4_PREPARED_BYTE_LIMIT')
        self.byte_limit = byte_limit
        self.bytes = 0
        self.records = {}

    def record(self, value, source, *, declared_type, site, owner, generation, frame, request_ids):
        q, scale, dtype = pair(value, declared_type)
        if (not isinstance(source, torch.Tensor) or source.ndim != 2 or source.dtype != dtype
                or source.device != q.device or source.shape != q.shape):
            raise ValueError('M4_PREPARED_FLOAT_SOURCE_UNPROVEN')
        if not site or not owner or type(generation) is not int or generation < 1 or type(frame) is not int or frame < 1:
            raise ValueError('M4_PREPARED_CONTEXT_REQUIRED')
        ids = tuple(request_ids)
        if not ids or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError('M4_PREPARED_REQUEST_JOIN_UNPROVEN')
        if id(value) in self.records or len(self.records) >= self.limit:
            raise ValueError('M4_PREPARED_LEDGER_CAPACITY_OR_DUPLICATE')
        tensors = (q, scale, source)
        if any(not t.is_contiguous() for t in tensors):
            raise ValueError('M4_PREPARED_CONTIGUOUS_STORAGE_REQUIRED')
        required = sum(t.numel()*t.element_size() for t in tensors)
        if self.bytes + required > self.byte_limit:
            raise ValueError('M4_PREPARED_BYTE_BUDGET')
        # Inference-mode tensors have no version counter. Preserve bytes instead
        # of trusting _version or reconstructing the original float input.
        self.records[id(value)] = Record(value, source, (site, owner, generation, frame, ids),
            tuple(tensor_identity(t) for t in tensors), tuple(t.detach().clone() for t in tensors), required)
        self.bytes += required

    def consume(self, value, *, declared_type, site, owner, generation, frame, request_ids):
        record = self.records.get(id(value))
        if record is None or record.prepared is not value:
            raise ValueError('M4_PREPARED_PRODUCER_NOT_OBSERVED')
        if record.context != (site, owner, generation, frame, tuple(request_ids)):
            raise ValueError('M4_PREPARED_CONTEXT_CHANGED')
        q, scale, _ = pair(value, declared_type)
        tensors = (q, scale, record.source)
        if record.tensor_ids != tuple(tensor_identity(t) for t in tensors):
            raise ValueError('M4_PREPARED_STORAGE_CHANGED')
        if any(not torch.equal(t.view(torch.uint8), saved.view(torch.uint8)) for t,saved in zip(tensors,record.snapshots)):
            raise ValueError('M4_PREPARED_STORAGE_CHANGED')
        del self.records[id(value)]
        self.bytes -= record.bytes
        return record.snapshots[2], q, scale

    def assert_empty(self):
        if self.records:
            raise ValueError('M4_PREPARED_UNCONSUMED_INPUT')

    def clear_after_recovery(self):
        self.records.clear()
        self.bytes = 0
