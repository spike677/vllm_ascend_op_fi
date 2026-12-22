"""Step-scoped dynamic INT8 producers and actual QMM inputs.

The model adapter supplies a closed list of consumers for a production
event. Keep one modified packet until its last declared read. A projection
can consume a prefix, but cannot borrow rows belonging to another step.
No permission, scheduler or hooks are installed by this module.
"""
from collections import Counter
from weakref import WeakValueDictionary
from dataclasses import dataclass

import torch

from .primitives import activation_quant
from .quant import same
from .quant_squeeze import Squeeze, transform, validate_spans, _layout
from .service_projection import Projection, transform_projection
from .service_projection_plan import UNITS


def require(ok, reason):
    if not ok:
        raise ValueError("PROJECTION_EVENT_" + reason)


@dataclass(frozen=True)
class Edge:
    path: str
    module: object
    rows: int


@dataclass
class Packet:
    codes: torch.Tensor
    scales: torch.Tensor
    stream: object
    pending: dict
    spans: tuple
    changed: tuple
    reference: tuple | None
    source: torch.Tensor | None = None
    prefix_counts: tuple | None = None


def storage(tensor):
    return tensor.device, tensor.untyped_storage().data_ptr()


def live_prefix(tensor, original, rows):
    return (isinstance(tensor, torch.Tensor) and tensor.is_contiguous()
            and same(tensor, original[:rows]))


def _pair_layout(source, raw, spans):
    require(isinstance(raw, (tuple, list)) and len(raw) == 2, 'PAIR')
    q, scales = raw
    _layout(source, q, scales)
    validate_spans(spans, len(q))
    require(len({storage(source), storage(q), storage(scales)}) == 3, 'ALIAS')


def validate_pair(source, raw, spans):
    _pair_layout(source, raw, spans)
    _, scales = raw
    finite=[]
    for span in spans:
        region=slice(span.start,span.stop)
        s=scales[region]
        finite.append(torch.isfinite(source[region]).all() & (torch.isfinite(s) & (s>0)).all())
    require(bool(torch.stack(finite).all().item()), 'INVALID_ACTIVE_VALUES')


def encode(spec, source, raw, spans):
    validate_pair(source, raw, spans)
    q, scales = raw
    if type(spec) is Squeeze:
        return transform(source, q, scales, spans, spec)
    return transform_projection(source, q, scales, spans, spec)


class ProductionStep:
    """One runner step. Reject a missed, repeated or unrecognised call.

    The caller supplies trusted prebound objects, not address strings or
    selectors from a request. Each physical reader may occur once in a step.
    """
    units = ('producer',)
    retain_input = False

    def _transform(self, source, raw, spans):
        return encode(self.spec, source, raw, spans)

    def __init__(self, spec, modules, *, measure=False, contiguous_saturation=False):
        require(type(spec) in (Squeeze, Projection) and UNITS.get(spec.mode) in self.units,
                'NOT_PRODUCER')
        require(modules and all(isinstance(key, str) and key for key in modules), 'PATHS')
        require(not contiguous_saturation or (type(self) is ProductionStep and spec.mode == 'saturation'),
                'PREFIX_MODE')
        self.contiguous_saturation = contiguous_saturation
        self.spec = spec
        self.measure = measure
        self.targets = {key:(module, module.weight, module.weight_scale)
                        for key,module in modules.items()}
        require(len({storage(w) for _,w,_ in self.targets.values()})==len(modules), 'DUPLICATE_STORE')
        self.pending = {}
        # A surviving prefix view may be passed to an unrelated QMM even after
        # the final planned consumer. Track live stores without pinning bytes
        # for the rest of a long step or flagging later allocator reuse.
        self.live_stores = WeakValueDictionary()
        self.consumed = set()
        self.in_progress = set()
        self.events = Counter()
        self.readbacks = {}
        self.first_error = None
        self.closed = False

    def _fail(self, exc):
        if self.first_error is None:
            self.first_error = str(exc)[:160]
            self.events['failed'] += 1
        self.pending.clear()

    def _ready(self):
        require(not self.closed and self.first_error is None, 'CLOSED')

    def _saturate_prefix(self, source, raw, spans, readers):
        """One per-row operation, with a common valid interval for every read."""
        _pair_layout(source, raw, spans)
        end = spans[-1].stop
        require(spans[0].start == 0 and all(a.stop == b.start for a,b in zip(spans,spans[1:]))
                and all(r.rows >= end for r in readers), 'PREFIX_DOMAIN')
        q, scale = raw
        x, s = source[:end], scale[:end]
        require(bool((torch.isfinite(x).all() & (torch.isfinite(s) & (s>0)).all()).item()),
                'INVALID_ACTIVE_VALUES')
        codes, scales = activation_quant(x, s, self.spec.mode, gain=self.spec.gain)
        valid = (torch.isfinite(scales) & (scales>0)).all()
        changed = ((codes != q[:end]).any(dim=1) | (scales != s).reshape(-1)).sum()
        count = int(torch.where(valid, changed, -1).item())
        require(count >= 0, 'INVALID_SCALE')
        # Neither finite checks nor arithmetic see padding. Preserve its bits
        # for a longer physical read, without borrowing either source tensor.
        if end < len(source):
            codes = torch.cat((codes, q[end:]))
            scales = torch.cat((scales, scale[end:]))
        return codes, scales, (end, count)

    def _validate_scales(self, scales, spans):
        for span in spans:
            s=scales[span.start:span.stop]
            require(bool((torch.isfinite(s) & (s>0)).all().item()),'INVALID_SCALE')

    def produce(self, source, raw, spans, readers, stream):
        self._ready()
        try:
            spans, readers = tuple(spans), tuple(readers)
            require(stream is not None and readers and all(type(r) is Edge for r in readers), 'ROUTE')
            require(len({r.path for r in readers}) == len(readers), 'DUPLICATE_READER')
            for r in readers:
                require(r.path in self.targets and r.path not in self.pending
                        and r.path not in self.consumed, 'UNDECLARED_OR_REPEATED')
                obj, weight, scale = self.targets[r.path]
                require(r.module is obj and obj.weight is weight and obj.weight_scale is scale
                        and weight.ndim==2 and weight.dtype==torch.int8 and
                        weight.shape[0]==source.shape[1], 'OBJECT_CHANGED')
                require(type(r.rows) is int and 0 < r.rows <= len(source), 'INVALID_PREFIX')
            require(any(r.rows == len(source) for r in readers), 'NO_FULL_READER')
            prefix_counts = skip = None
            if self.contiguous_saturation:
                codes, scales, prefix_counts = self._saturate_prefix(source, raw, spans, readers)
            else:
                codes, scales, skip = self._transform(source, raw, spans)
                self._validate_scales(scales,spans)
            changed = []
            for s in (() if self.retain_input or prefix_counts else spans):
                rows=slice(s.start,s.stop)
                changed.append(((codes[rows]!=raw[0][rows]).any(dim=1) |
                                (scales[rows]!=raw[1][rows]).reshape(-1)))
            reference=(codes.clone(),scales.clone()) if self.measure or self.retain_input else None
            packet=Packet(codes,scales,stream,{r.path:r.rows for r in readers},spans,tuple(changed),
                          reference,prefix_counts=prefix_counts)
            if self.retain_input:
                packet.source=source
            for other in self.pending.values():
                require(not {storage(other.codes),storage(other.scales)} &
                        {storage(codes),storage(scales)}, 'PACKET_REUSE')
            for tensor in (codes,scales):
                self.live_stores[storage(tensor)]=tensor.untyped_storage()
            self.events['producers'] += 1
            self.events['declared_reads'] += len(readers)
            if skip:
                self.events[skip] += 1
            for reader in readers:
                self.pending[reader.path]=packet
            return codes,scales
        except Exception as exc:
            self._fail(exc)
            raise

    def outside(self, code, scale):
        """No extra consumer may borrow a live shared payload."""
        self._ready()
        for tensor in (code,scale):
            if isinstance(tensor, torch.Tensor) and storage(tensor) in self.live_stores:
                exc=ValueError('PROJECTION_EVENT_UNDECLARED_READER')
                self._fail(exc)
                raise exc

    def consume(self, path, stream, op, *args, **kwargs):
        """Join the real arguments once. Never retry or replay a QMM."""
        self._ready()
        try:
            require(path in self.pending and path not in self.in_progress, 'NO_LIVE_PACKET')
            p=self.pending[path]
            rows=p.pending[path]
            require(p.stream==stream, 'STREAM')
            fields=('x1','x2','scale')
            require(len(args)<=len(fields) and not any(k in kwargs for k in fields[:len(args)]),
                    'SIGNATURE')
            actual=dict(kwargs)
            actual.update(zip(fields,args))
            obj, w, s=self.targets[path]
            require(obj.weight is w and obj.weight_scale is s and same(actual.get('x2'),w)
                    and same(actual.get('scale'),s) and
                    all(actual.get(k) is None for k in ('bias','offset','group_sizes','y_scale')),
                    'WEIGHTS')
            code,scale=actual.get('x1'),actual.get('pertoken_scale')
            require(live_prefix(code,p.codes,rows) and isinstance(scale,torch.Tensor)
                    and scale.shape in ((rows,), (rows,1)) and scale.is_contiguous()
                    and same(scale.view(-1),p.scales[:rows].view(-1)), 'READER_PAIR')
            if p.reference is not None:
                require(torch.equal(code,p.reference[0][:rows]) and
                        torch.equal(scale.view(-1).view(torch.int32),
                                    p.reference[1][:rows].view(-1).view(torch.int32)), 'PAIR_DRIFT')
            self.in_progress.add(path)
            try:
                out,counts=self._deliver(p, rows, obj, op, args, kwargs)
            finally:
                self.in_progress.remove(path)
            require(self.first_error is None and isinstance(out,torch.Tensor)
                    and out.device==code.device and out.shape==(rows,w.shape[1]), 'OUTPUT')
            self.consumed.add(path)
            del self.pending[path]
            del p.pending[path]
            self.events['readers'] += 1
            valid,changed=p.prefix_counts or self._statistics(counts)
            self.events['valid_rows_read'] += valid
            self.readbacks[path]=dict(valid=valid,physical=rows,
                                      changed=changed,members=len(counts))
            if changed:
                self.events['changed_reads'] += 1
            if not p.pending:
                self.events['closed_producers'] += 1
            return out
        except Exception as exc:
            self._fail(exc)
            raise

    def _statistics(self,counts):
        return sum(len(c) for c in counts),int(torch.cat(counts).sum().item()) if counts else 0

    def _deliver(self,p,rows,obj,op,args,kwargs):
        if p.prefix_counts is not None:
            return op(*args,**kwargs),p.spans
        counts=[c[:min(rows,r.stop)-r.start] for r,c in zip(p.spans,p.changed,strict=True)
                if rows>r.start]
        return op(*args,**kwargs),counts

    def finish(self):
        self._ready()
        self.closed=True
        if self.pending or self.in_progress:
            error=ValueError('PROJECTION_EVENT_UNCONSUMED')
            self._fail(error)
            raise error
        return dict(events=dict(self.events),consumed=sorted(self.consumed),
                    not_triggered=sorted(set(self.targets)-self.consumed))
