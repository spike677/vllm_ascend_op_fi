"""Observe the TP operand before a possibly in-place reduction and the HC operand after it."""
import base64
import hashlib
import zlib

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .quant import same
from .quant_squeeze_v2 import require, _hash
from .service_matmul_result import boundary_counts


def bits_equal(x, y):
    return (x.device == y.device and x.dtype == y.dtype == torch.bfloat16
            and x.shape == y.shape and torch.equal(x.view(torch.int16), y.view(torch.int16)))


def column_proof(value):
    """Bounded position evidence, separate from full BF16 byte equality.

    Encode row-major finite/+Inf/-Inf/NaN states. A truncated sample
    cannot be used to infer a SUM at the missing positions.
    """
    import numpy as np
    bits = value.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    state = np.zeros(bits.shape, dtype=np.uint8)
    state[bits == 0x7f80] = 1
    state[bits == 0xff80] = 2
    state[(bits & 0x7fff) > 0x7f80] = 3
    raw = state.tobytes()
    uniform = bool((state == state[:1]).all())
    coded = zlib.compress(state[0].tobytes() if uniform else raw, level=1)
    return dict(sha256=hashlib.sha256(raw).hexdigest(), uniform=uniform,
                values=base64.b64encode(coded).decode('ascii') if len(coded)<=4096 else None)


class ReduceRead(TorchDispatchMode):
    """One projection. Never retry a collective or throw out of its preparation."""
    def __init__(self, projected, group_name, *, reduce_op, sample):
        self.projected = projected
        self.group_name = group_name
        self.reduce_op = reduce_op
        self.sample = sample
        self.failure = self.call = self.sent = self.reduced = self.after = self.facts = None
        self.reductions = self.copies = 0

    def fail(self, exc):
        self.failure = self.failure or exc

    def capture(self, args, kwargs):
        self.reductions += 1
        require(self.reductions == 1 and self.call is not None and
                ((len(args) == 2 and not kwargs and args[1] == self.group_name)
                 or (len(args) == 1 and kwargs == dict(group_name=self.group_name))),
                'RANGE_TP_ID')
        self.sent = args[0]
        # Inspect before the collective. The backend may reuse this storage.
        require(same(self.sent, self.call.local), 'RANGE_TP_SOURCE')
        self.facts = self.call.confirm(self.sent)
        require(self.facts and self.sent.shape == self.projected.shape,
                'RANGE_TP_GEOMETRY')
        if self.sample:
            self.facts['local_sha256'] = _hash(self.sent)
            self.facts['local_columns'] = column_proof(self.sent)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is self.reduce_op:
            try:
                self.capture(args, kwargs)
            except Exception as exc:
                self.fail(exc)
            result = func(*args, **kwargs)
            try:
                self.reduced = result
                self.after = result.clone()
            except Exception as exc:
                self.fail(exc)
            return result
        if func is torch.ops.aten.copy_.default and args and same(args[0], self.projected):
            self.copies += 1
            try:
                require(self.copies == 1 and self.reductions == 1 and same(args[1], self.reduced)
                        and bits_equal(args[1], self.after), 'RANGE_TP_COPY_SOURCE')
            except Exception as exc:
                self.fail(exc)
        return func(*args, **kwargs)

    def received(self, x):
        if self.failure is not None:
            raise self.failure
        require(self.copies == self.reductions == 1 and self.facts and same(x,self.projected)
                and bits_equal(x,self.after), 'RANGE_TP_READBACK')
        self.facts.update(received=boundary_counts(x), reduction=str(self.reduce_op),
                          in_place=same(self.sent,self.reduced), group_name=self.group_name,
                          copy_verified=True, bits_verified=True)
        if self.sample:
            self.facts.update(received_sha256=_hash(x), reduced_sha256=_hash(self.after),
                              received_columns=column_proof(x))
        return self.facts


class HCRead(TorchDispatchMode):
    """Constrain HC to argument zero of the live attention post-operation."""
    def __init__(self, op, x, expected=None):
        self.op = op
        self.x = x
        self.expected = x.clone() if expected is None else expected
        self.calls = 0
        self.output = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        matched = False
        if func is self.op:
            self.calls += 1
            matched = (args and same(args[0], self.x.unsqueeze(0))
                       and bits_equal(args[0].squeeze(0), self.expected))
        output = func(*args, **(kwargs or {}))
        if matched:
            self.output = output
        return output

    def verify(self, value):
        require(self.calls == 1 and isinstance(self.output,torch.Tensor)
                and same(value,self.output.squeeze(0)), 'RANGE_HC_READER')
