"""D032 operand joining for both models. Session ownership belongs to the existing runtime."""
from collections import Counter, deque
import torch

from .quant import same
from .service_projection import Projection, projection_metrics, transform_projection
from .quant_squeeze import Squeeze, Span, validate_spans, transform


def local_spans(rows, scheduled, local_rows):
    """Return all valid runs of one unsharded, non-speculative prepared token axis."""
    if (rows.get('status') != 'OBSERVED' or rows.get('token_row_status') != 'OBSERVED'
            or type(scheduled) is not dict or type(local_rows) is not int):
        raise ValueError('D032_TOKEN_RANGES_UNPROVEN')
    ids, intervals = rows.get('request_ids'), rows.get('token_row_ranges')
    if (not isinstance(ids, (tuple, list)) or not isinstance(intervals, dict)
            or set(ids) != set(scheduled) or set(ids) != set(intervals)):
        raise ValueError('D032_INCOMPLETE_SCHEDULE')
    spans = []
    for key in ids:
        run = intervals[key]
        if (not isinstance(run, (tuple, list)) or len(run) != 2
                or type(scheduled[key]) is not int or any(type(n) is not int for n in run)
                or run[1] - run[0] != scheduled[key]):
            raise ValueError('D032_SCHEDULE_DRIFT')
        spans.append(Span(key, *run))
    validate_spans(spans, local_rows)
    return tuple(spans)


def _as_token_scale(a,b):
    return (isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor)
            and a.is_contiguous() and b.is_contiguous() and same(a.view(-1),b.view(-1)))


class SqueezeCounters:
    """One per active binding and rank. Sample retention does not grow with traffic."""
    def __init__(self):
        self.counts = Counter(attempts=0,consumed=0,hits=0,skips=0,failed=0)
        self.skipped = Counter()
        self.first_error = None
        self.history = deque(maxlen=4)

    def record(self, code, **facts):
        self.counts['attempts'] += 1
        if code == 'FAILED':
            self.counts['failed'] += 1
            if self.first_error is None:
                self.first_error = facts.get('error','UNKNOWN')
        else:
            self.counts['consumed'] += 1
            if code == 'CHANGED':
                self.counts['hits'] += 1
            else:
                self.counts['skips'] += 1
                self.skipped[code] += 1
        self.history.append(dict(code=code, **facts))


def _restore_rows(q, saved):
    # A device exception during copy or readback is just as serious as an
    # unequal result. Attempt every saved row before escalating the failure.
    failure = None
    for i, value in saved:
        try:
            q[i].copy_(value)
            if not torch.equal(q[i], value):
                raise RuntimeError('QMM_ROW_MISMATCH')
        except Exception as exc:
            failure = failure or exc
    if failure is not None:
        raise RuntimeError('QMM_INPUT_RESTORATION') from failure


def invoke_qmm(base, args, kwargs, *, module, source, produced, spans, spec, stats, sample=False, persistent=None, scale_read=None, columns=None, requantize=None):
    """Use on the selected projection only, after binding and schedule verification.

    Match both DQ operands and layer parameters at the consumer, then call it
    once per required packet. A precondition failure reaches the runtime guard.
    """
    try:
        if type(spec) not in (Projection, Squeeze) or not isinstance(produced, (list,tuple)) or len(produced)!=2:
            raise ValueError('D032_PRODUCER')
        fields = ('x1','x2','scale')
        if len(args)>3 or any(k in kwargs for k in fields[:len(args)]):
            raise ValueError('D032_AMBIGUOUS_ARGUMENTS')
        values = dict(kwargs)
        values.update(zip(fields,args))
        q, scale = values.get('x1'), values.get('pertoken_scale')
        if not same(values.get('x2'),module.weight) or not same(values.get('scale'),module.weight_scale):
            raise ValueError('D032_PROJECTION')
        if (not same(q,produced[0]) or not _as_token_scale(scale,produced[1])
                or any(values.get(k) is not None for k in ('offset','group_sizes','y_scale'))):
            raise ValueError('D032_PAIR')
        spans = tuple(spans)
        if scale_read is not None and spec.mode != 'previous_scale':
            raise ValueError('D032_FOREIGN_SCALE')
        from .service_projection import COMPUTE_MODES, linear_compute
        if spec.mode in COMPUTE_MODES:
            if persistent is not None:
                raise ValueError('D032_PERSISTENT_COMPUTE')
            if spec.mode=='input_fp16_cast':
                from .service_projection import narrowed_packet
                if requantize is None:
                    import torch_npu
                    requantize=torch_npu.npu_dynamic_quant
                nq,ns,facts=narrowed_packet(source,q,scale,spans,requantize)
                packet=dict(kwargs,pertoken_scale=ns)
                if not args:
                    packet['x1']=nq
                # A joint QSA projection has a second, independent index reader.
                # Compute its unchanged columns only if the new packet differs.
                split=columns is not None and columns<module.weight.shape[1] and facts['changed_elements']
                original=base(*args,**kwargs) if split else None
                result=base(*((nq,*args[1:]) if args else ()),**packet)
                if original is not None:
                    private=original.clone()
                    private[:,:columns].copy_(result[:,:columns])
                    result=private
                facts.update(columns=columns or result.shape[1],bias=values.get('bias') is not None,
                             x2_offset=values.get('x2_offset') is not None)
            else:
                native=base(*args,**kwargs)
                result,facts=linear_compute(native,source,module.weight,spans,spec.mode,q=q,
                        scales=scale,channels=module.weight_scale,columns=columns,
                        bias=values.get('bias'),x2_offset=values.get('x2_offset'))
            stats.record('CHANGED' if facts['changed_elements'] else 'NO_NUMERICAL_CHANGE',
                         mode=spec.mode,requests=len(spans),tokens=facts['rows'],
                         changed_requests=facts['changed_requests'],metrics=facts)
            return result
        if spec.mode == 'previous_scale':
            from .service_scale_history import Read
            if sample or persistent is not None or type(spec) is not Projection:
                raise ValueError('D032_PREDECESSOR_CONTEXT')
            nq,ns,reason = q,scale,'UNMODIFIED_READER'
            if scale_read is not None:
                if type(scale_read) is not Read or scale_read.original is not scale:
                    raise ValueError('D032_PREDECESSOR_SOURCE')
                ns=scale_read.operand
                if (ns.shape!=scale.shape or ns.dtype!=scale.dtype or ns.device!=scale.device or
                        not ns.is_contiguous() or same(ns,scale)):
                    raise ValueError('D032_PREDECESSOR_LAYOUT')
                reason=None
        elif type(spec) is Projection:
            nq,ns,reason = transform_projection(source,q,scale,spans,spec)
        else:
            nq,ns,reason = transform(source,q,scale,spans,spec)
        changed = None
        if spec.mode in ('weight','weight_scale'):
            if persistent is None or persistent.spec != spec:
                raise ValueError('QMM_NO_PERSISTENT_OPERAND')
            if sample or not stats.counts['attempts']:
                persistent.verify()
            changed = [True for _ in spans]
        elif scale_read is None and reason is None:
            changed = [bool(((q[r.start:r.stop]!=nq[r.start:r.stop]).any() |
                           (scale[r.start:r.stop]!=ns[r.start:r.stop]).any()).item()) for r in spans]
            if not any(changed):
                reason='NO_NUMERICAL_CHANGE'
        metrics = None
        if sample and type(spec) is Projection:
            metrics = projection_metrics(source,q,scale,nq,ns,spans,spec,persistent)
        if sample and type(spec) is Squeeze:
            from .quant_squeeze_evidence import measure
            metrics = measure(source,q,scale,nq,ns,spans,spec)
        if reason is None:
            kwargs = dict(kwargs, pertoken_scale=ns)
            if args:
                args = (nq, *args[1:])
            else:
                kwargs['x1'] = nq
        if spec.mode == 'previous' and reason is None:
            # The real activation buffer is replaced only for this consumer.
            # Keep each sequence's last valid row separate, excluding padding.
            destinations = [r.stop-1 for r in spans if r.stop-r.start >= 2]
            saved = [(i, q[i].clone()) for i in destinations]
            if args:
                args = (q, *args[1:])
            else:
                kwargs['x1'] = q
            try:
                for i, _ in saved:
                    q[i].copy_(nq[i])
                result = base(*args,**kwargs)
            finally:
                _restore_rows(q, saved)
        else:
            result = base(*args,**kwargs)
        if (not isinstance(result,torch.Tensor) or result.ndim!=2 or result.device!=source.device
                or result.shape!=(source.shape[0],module.weight.shape[1])):
            raise ValueError('D032_CONSUMER_RESULT')
        if scale_read is not None and not scale_read.counts['changed_scale']:
            reason='NO_NUMERICAL_CHANGE'
        stats.record(reason or 'CHANGED',requests=len(spans),changed_requests=(
                     scale_read.counts['changed_requests'] if scale_read is not None else sum(changed or ())),
                     tokens=sum(r.stop-r.start for r in spans),mode=spec.mode,metrics=metrics)
        return result
    except Exception as exc:
        message = str(exc)
        stats.record('FAILED',error=message if message.startswith('D032_') else type(exc).__name__)
        raise
