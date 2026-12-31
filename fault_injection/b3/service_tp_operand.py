"""A private BF16 operand for the local INT8 round trip before a TP sum.

No communication is started here. A caller must agree on the step with the
entire target group before substituting its local operand. The source and
its lifetime remain owned by the model.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import struct

import torch

from fault_injection.engines.collective_quant_error import quantize_dequantize, round_trip
from .quant_squeeze_v2 import require

MAX_ELEMENTS = 32 * 1024 * 1024  # Historical sampling size, not an admission condition.
_TILE = 1 << 20
VERSION = 'local-int8-bf16-sum.1'


@dataclass(frozen=True)
class Prepared:
    tensor: torch.Tensor
    original_sha256: str
    send_sha256: str
    step_fp32: str
    changed: int
    source_sample: dict | None = None

    def verify_source(self, original):
        require(original.data_ptr() != self.tensor.data_ptr()
                and original.shape == self.tensor.shape
                and original.dtype == self.tensor.dtype == torch.bfloat16
                and original.device == self.tensor.device
                and _hash(original) == self.original_sha256, 'TP_SOURCE_CHANGED')


def _hash(tensor):
    digest=sha256()
    for part in tensor.detach().view(-1).split(_TILE):
        digest.update(part.view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def _stream(original, valid_rows=None):
    # Both passes cover the full physical send including padding. In particular
    # never choose a different scale per tile or change the collective shape.
    flat=original.detach().view(-1)
    maximum=torch.tensor(0.,dtype=torch.float32)
    old=sha256()
    live = flat.numel() if valid_rows is None else valid_rows * original.shape[1]
    def tiles():
        for offset,part in enumerate(flat.split(_TILE)):
            host = part.cpu()
            values = host.float()
            split = max(0, live - offset*_TILE)
            if split < len(values):
                values[split:].nan_to_num_(nan=0., posinf=0., neginf=0.)
            yield host, values
    for host,values in tiles():
        old.update(host.view(torch.uint8).numpy())
        require(bool(torch.isfinite(values).all()),'ROW38_NONFINITE_INPUT')
        maximum=torch.maximum(maximum,values.abs().amax())
    step=maximum/127
    nonzero=bool(maximum)
    require(not nonzero or step>0,'TP_QUANT_RANGE')
    private=torch.empty_like(original)
    changed=0
    new=sha256()
    for (host,values),target in zip(tiles(),private.view(-1).split(_TILE),strict=True):
        result=round_trip(values,step,host.dtype) if nonzero else values.to(host.dtype)
        require(bool(torch.isfinite(result).all()),'TP_QUANT_RANGE')
        bits=int((host.view(torch.int16)!=result.view(torch.int16)).sum())
        require(bits==int((host!=result).sum()),'TP_QUANT_BITS')
        changed+=bits
        new.update(result.view(torch.uint8).numpy())
        target.copy_(result)
    require(private.data_ptr()!=original.data_ptr() and _hash(private)==new.hexdigest(),'TP_PRIVATE_SEND')
    evidence = None if valid_rows is None else _domain(original, private, valid_rows)
    if evidence is not None:
        require(evidence['valid_changed'] + evidence['padding_changed'] == changed, 'TP_DOMAIN_CHANGED')
    return Prepared(private,old.hexdigest(),new.hexdigest(),struct.pack('>f',step.item()).hex(),changed,evidence)


def _domain(host, projected, valid):
    """Bound the receipt, not the scale domain. The suffix is physically sent."""
    rows, width = host.shape
    require(type(valid) is int and 0 < valid <= rows, 'TP_VALID_PREFIX')
    length = host.numel()
    n = min(64, length)
    words = []
    def region(start, end):
        peak = None
        changes = sanitized = 0
        source = host[start:end].detach().view(-1)
        sent = projected[start:end].detach().view(-1)
        offset = start*width
        for part, out in zip(source.split(_TILE), sent.split(_TILE), strict=True):
            if not part.numel():
                continue
            raw, result = part.cpu(), out.cpu()
            bits = raw.view(torch.int16)
            while len(words) < n:
                i = len(words)*(length-1)//max(1,n-1) - offset
                if i >= len(bits):
                    break
                words.append(int(bits[i]))
            pos = int(raw.abs().view(torch.int16).argmax())
            if peak is None or (int(bits[pos]) & 0x7fff) > (peak['word'] & 0x7fff):
                peak = dict(index=offset+pos,word=int(bits[pos]),send=int(result.view(torch.int16)[pos]))
            changes += int((bits != result.view(torch.int16)).sum())
            if start:
                sanitized += int((~torch.isfinite(raw)).sum())
            offset += len(bits)
        return peak, changes, sanitized
    active, changed, _ = region(0,valid)
    tail, padded, sanitized = region(valid,rows)
    evidence = dict(valid=valid, padding=rows-valid, words=words,
                    valid_peak=active, padding_peak=tail,
                    valid_changed=changed, padding_changed=padded)
    if sanitized:
        evidence['padding_sanitized'] = sanitized
    return evidence


def prepare(original, rows, width, *, capture=None, valid_rows=None):
    """Apply the existing primitive to the entire physical operand once."""
    require(type(rows) is int and type(width) is int and min(rows, width) > 0, 'TP_BUFFER_SHAPE')
    require(isinstance(original, torch.Tensor) and original.layout == torch.strided
            and original.dtype == torch.bfloat16 and tuple(original.shape) == (rows, width)
            and original.is_contiguous(), 'TP_SEND_LAYOUT')
    if valid_rows is not None:
        require(capture is None, 'TP_CAPTURE_PROTOCOL')
        require(type(valid_rows) is int and 0 < valid_rows <= rows, 'TP_VALID_PREFIX')
    if capture is None and original.numel()>_TILE:
        return _stream(original, valid_rows)
    # Reproduce the original FP32 division and round-to-nearest-even on the
    # host. In particular do not substitute the device reciprocal path.
    host = original.detach().to('cpu', copy=True)
    scale_input = host
    # Replace nonfinite padding only in the private send buffer.
    if valid_rows is not None and valid_rows < rows and not torch.isfinite(host[valid_rows:]).all():
        scale_input = host.clone()
        scale_input[valid_rows:].nan_to_num_(nan=0., posinf=0., neginf=0.)
    projected, info = quantize_dequantize(scale_input)
    step = info['step']
    require(math.isfinite(step) and bool(torch.isfinite(projected).all())
            and (step > 0 or not bool(scale_input.count_nonzero())), 'TP_QUANT_RANGE')
    bits_changed = int((host.view(torch.int16) != projected.view(torch.int16)).sum())
    sanitized = 0 if scale_input is host else int((~torch.isfinite(host[valid_rows:])).sum())
    require(bits_changed == info['changed_elements'] + sanitized, 'TP_QUANT_BITS')
    private = projected.to(original.device, copy=True)
    digest = _hash(projected)
    require(private.is_contiguous() and private.data_ptr() != original.data_ptr()
            and _hash(private) == digest, 'TP_PRIVATE_SEND')
    source_sha = _hash(host)
    evidence = None if capture is None else capture(host, original.data_ptr())
    if valid_rows is not None:
        evidence = _domain(host, projected, valid_rows)
        require(evidence['valid_changed'] + evidence['padding_changed'] == bits_changed, 'TP_DOMAIN_CHANGED')
    return Prepared(private, source_sha, digest, struct.pack('>f', step).hex(), bits_changed, evidence)


def ballot(members, rank, key, step, shape, ready):
    """Fixed-size CPU record. A group may have different maxima and zero ranks."""
    require(type(ready) is bool and type(rank) is int and 0 <= rank < 2**32
            and type(step) is int and step > 0 and type(key) is str and key
            and rank in members and len(members) > 1 and len(set(members)) == len(members)
            and all(type(r) is int and 0 <= r < 2**32 for r in members), 'TP_BALLOT')
    payload = json.dumps([VERSION, list(members), key, step, list(shape)],
                         separators=(',', ':'), allow_nan=False).encode()
    return struct.pack('>IB', rank, ready) + sha256(payload).digest()


def unanimous(members, key, step, shape, replies):
    """Require the actual ordered process-group replies, including empty senders."""
    return (len(members) > 1 and len(replies) == len(members)
            and all(type(reply) is bytes and reply == ballot(members, rank, key, step, shape, True)
                    for rank, reply in zip(members, replies, strict=True)))

def agree(members, key, step, shape, replies):
    """Only a complete, same-step refusal can safely take the unchanged path."""
    require(len(replies) == len(members) and len(members) > 1, 'TP_VOTE_MISSING')
    if unanimous(members, key, step, shape, replies):
        return True
    for rank, reply in zip(members, replies, strict=True):
        require(type(reply) is bytes
                and reply in (ballot(members, rank, key, step, shape, True),
                              ballot(members, rank, key, step, shape, False)),
                'TP_VOTE_DRIFT')
    return False


def cpu_exchange(group, record):
    """One synchronous fixed-size gather over the *existing* ordered TP CPU group."""
    import torch.distributed as dist
    members = tuple(group.ranks)
    host = group.cpu_group
    require(str(dist.get_backend(host)) == 'gloo'
            and tuple(dist.get_process_group_ranks(host)) == members
            and members[group.rank_in_group] == dist.get_rank()
            and len(members) == group.world_size == dist.get_world_size(group=host),
            'TP_CONTROL_GROUP')
    src = torch.tensor(list(record), dtype=torch.uint8, device='cpu')
    peers = [torch.empty_like(src) for _ in members]
    dist.all_gather(peers, src, group=host)
    return [bytes(v.tolist()) for v in peers]


def decide(source, group, key, step, rows, width, eligible, *, exchange=cpu_exchange, capture=None, valid_rows=None):
    """Return a private input only after unanimous agreement.

    Local data errors become a negative vote. A transport error or a stale
    step is indeterminate and propagates. Never retry a vote or the TP SUM.
    """
    members = tuple(group.ranks)
    rank = members[group.rank_in_group]
    shape = tuple(source.shape) if isinstance(source, torch.Tensor) else ()
    item, failure = None, None
    if eligible is True:
        try:
            item = prepare(source, rows, width, capture=capture, valid_rows=valid_rows)
            item.verify_source(source)
        except Exception as exc:
            item = None
            failure = (type(exc).__name__ + ':' + str(exc))[:160]
    record = ballot(members, rank, key, step, shape, item is not None)
    votes = exchange(group, record)
    require(votes[group.rank_in_group:group.rank_in_group+1] == [record], 'TP_VOTE_SELF')
    if not agree(members, key, step, shape, votes):
        return None, failure or ('TP_LOCAL_BRANCH' if item is None else 'TP_PEER_REFUSED')
    require(item is not None, 'TP_LOCAL_REFUSED')
    return item, None
