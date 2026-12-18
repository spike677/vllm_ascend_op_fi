"""Project real routed-token metadata into one dynamic INT8 production event.

Only the dispatcher knows the physical order. Pack *one copy per local
route* by sequence and caller position, using its actual inverse map.
The activation output of an expert is already in physical order. It must
never be indexed as if it were the original router input.
"""
from dataclasses import dataclass

import torch

from .quant_squeeze import Span, validate_spans
from .service_projection_events import encode, require, storage
from .service_projection_plan import UNITS


@dataclass(frozen=True)
class RoutedBatch:
    slots: tuple
    origins: tuple
    experts: tuple
    spans: tuple
    previous: tuple
    total: int
    tokens: int

    @classmethod
    def from_rows(cls, rows, spans, tokens):
        validate_spans(spans, tokens)
        require(rows.source_rows == sum(s.stop-s.start for s in spans), 'ROUTED_SPAN')
        routes = {}
        require(len(rows.indices) == len(set(rows.indices)) == len(rows.owners), 'ROUTED_DEST')
        for slot, (row, choice, expert) in zip(rows.indices, rows.owners, strict=True):
            require(0 <= slot < rows.total and 0 <= row < tokens and expert >= 0 and choice >= 0,
                    'ROUTED_ADDRESS')
            record = routes.setdefault(row, {})
            require(expert not in record, 'ROUTED_DUPLICATE_EXPERT')
            record[expert] = slot
        slots, origins, experts, runs, previous = [], [], [], [], []
        for seq in spans:
            start = len(slots)
            for row in range(seq.start, seq.stop):
                for expert, slot in routes.get(row, {}).items():
                    slots.append(slot)
                    origins.append(row)
                    experts.append(expert)
            if start < len(slots):
                runs.append(Span(seq.sequence, start, len(slots)))
            # A previous position must refer to the same logical expert.
            # A missing predecessor is never replaced by another expert's
            # row, the last available dispatch row, or the previous request.
            end = seq.stop - 1
            if end > seq.start:
                for expert, dest in routes.get(end, {}).items():
                    if expert in routes.get(end - 1, {}):
                        previous.append((dest, routes[end - 1][expert]))
        require(len(slots) == len(rows.indices), 'ROUTED_OUTSIDE')
        return cls(tuple(slots), tuple(origins), tuple(experts), tuple(runs),
                   tuple(previous), rows.total, tokens)

    def encode(self, spec, source, raw, *, before_dispatch):
        """Return private replacements only at a proven production boundary."""
        require(UNITS.get(spec.mode) == 'producer' and type(before_dispatch) is bool,
                'ROUTED_MODE')
        q, scale = raw
        require(q.dtype == torch.int8 and q.ndim == 2 and len(q) == self.total
                and scale.dtype == torch.float32 and scale.shape in ((self.total,), (self.total,1))
                and source.shape == (self.tokens if before_dispatch else self.total, q.shape[1])
                and all(t.is_contiguous() and not t.requires_grad and t.device == q.device
                        for t in (source,q,scale))
                and len({storage(t) for t in (source,q,scale)}) == 3, 'ROUTED_LAYOUT')
        if not self.slots:
            return raw, dict(reason='NO_LOCAL_ROWS', members=0, codes=0, scales=0, changed=0)
        index = torch.tensor(self.slots, dtype=torch.int64, device=q.device)
        origins = torch.tensor(self.origins, dtype=torch.int64, device=q.device) if before_dispatch else index
        x = source.index_select(0, origins)
        src = q.index_select(0, index)
        s = scale.index_select(0, index)
        nq, ns, reason = encode(spec, x, (src, s), self.spans)
        check = torch.isfinite(ns) & (ns > 0)
        require(check.all().item(), 'ROUTED_RESULT')
        altered = (nq != src).any(dim=1)
        rescaled = (ns != s).reshape(-1)
        different = (altered | rescaled)
        metrics = dict(members=len(self.spans), reason=reason,
                       codes=int(altered.sum().item()), scales=int(rescaled.sum().item()),
                       changed=int(different.sum().item()))
        if reason is not None:
            require(not metrics['changed'], 'ROUTED_SKIP')
            return raw, metrics
        # Keep all non-routed or inactive values verbatim, including NaN
        # payloads from dummy rows. Do not replace an unchanged scale.
        replacement = q.clone()
        replacement.index_copy_(0, index, nq)
        factor = scale
        if ns is not s:
            factor = scale.clone()
            factor.index_copy_(0, index, ns)
        require(torch.equal(replacement.index_select(0, index), nq)
                and torch.equal(factor.index_select(0, index), ns), 'ROUTED_RESTORE_MAP')
        return (replacement, factor), metrics

class Emission:
    """Proof of one real producer output, live only through its GMM call."""

    def __init__(self, batch, spec, source, raw, *, before_dispatch, sources=None):
        if sources is None:
            pair, metrics = batch.encode(spec, source, raw, before_dispatch=before_dispatch)
        else:
            from .service_expert_shared import shared_packet
            require(before_dispatch and spec.mode=='shared_int8','EP_SOURCE_REQUIRED')
            pair,metrics=shared_packet(spec,source,raw,batch,*sources)
        self.pair, self.metrics = pair, metrics
        self.reference = tuple(t.clone() for t in pair)
        self.consumed = False

    def accept(self, q, scale):
        from .quant import same
        codes, factors = self.pair
        require(not self.consumed and same(q, codes) and same(scale, factors)
                and torch.equal(self.reference[0], q)
                and torch.equal(self.reference[1].view(torch.int32), scale.view(torch.int32)),
                'ROUTED_ARGUMENT')
        self.consumed = True
        return self.metrics


def previous_call(op, batch, q, reference, *, stream, current_stream, terminal_skip=None):
    """Use only proved predecessor slots. Restore before dispatch can dispose q."""
    require(current_stream() == stream and q.ndim == 2 and q.dtype == torch.int8
            and q.is_contiguous() and not q.requires_grad and q.storage_offset() == 0
            and q.untyped_storage().nbytes() == q.numel()
            and storage(q) != storage(reference) and torch.equal(q, reference)
            and len(q) == batch.total, 'ROUTED_BUFFER')
    # The only destructive reader currently reviewed is the terminal W4A8
    # down projection. Ineligible calls issue a private identical input.
    # The address-sensitive mutation must still target the original object.
    terminal = terminal_skip is not None
    skip = terminal_skip if terminal else op
    def extent():
        return (storage(q),tuple(q.shape),q.stride(),q.storage_offset(),q.dtype,
                q.untyped_storage().nbytes())
    identity = extent()
    pairs = batch.previous
    if not pairs:
        return skip(), 0
    dest, source = zip(*pairs, strict=True)
    require(len(set(dest)) == len(dest) and not set(dest).intersection(source)
            and set(dest+source).issubset(batch.slots), 'ROUTED_BORROW')
    # Read from the original packet; no index refers to a row already borrowed.
    target = torch.tensor(dest, device=q.device, dtype=torch.int64)
    indices = torch.tensor(source, device=q.device, dtype=torch.int64)
    saved = reference.index_select(0, target)
    values = reference.index_select(0, indices)
    delta = int((saved != values).any(dim=1).sum().item())
    if not delta:
        return skip(), 0
    expected = reference.clone()
    expected.index_copy_(0, target, values)
    try:
        q.index_copy_(0, target, values)
        require(torch.equal(q, expected) and current_stream() == stream, 'ROUTED_PUBLISH')
        result = op()
        if terminal:
            require(isinstance(result,(tuple,list)) and len(result)==1
                    and storage(result[0])!=storage(q),'ROUTED_OUTPUT_ALIAS')
        else:
            require(torch.equal(q, expected), 'ROUTED_OVERRUN')
    finally:
        # Never queue a copy on a different stream or claim a failed undo.
        try:
            require(current_stream() == stream, 'ROUTED_STREAM')
            require(extent()==identity, 'ROUTED_STORAGE_DRIFT')
            if terminal:
                # qprod77r: GMM2 itself overwrites even non-target bytes.
                # This local packet has no remaining framework reader.
                q.copy_(reference)
            else:
                q.index_copy_(0, target, saved)
            require(torch.equal(q, reference), 'ROUTED_BYTES')
        except Exception as exc:
            raise RuntimeError('GROUP_INPUT_CHANGED') from exc
    return result, delta
