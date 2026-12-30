"""Trace one live QMM through the shared-expert join on a V4.1 forward."""
import threading

import torch

from .quant import same
from .quant_squeeze_v2 import _hash, require
from .service_nonfinite_ops import confirm, substitute, peak_columns, features
from .service_nonfinite_rows import terminal_rows


def producer(live, controller):
    """Resolve the source actually called inside the terminal runner, without advancing the cursor."""
    if controller is live.ctl:
        return live.module, live.site
    alt = live.alt
    require(alt is not None and controller is alt[3] and live.replay.rows is not None,
            'NONFINITE_UNEXPECTED_SOURCE')
    from vllm.forward_context import get_forward_context
    ctx = get_forward_context()
    idx = ctx.moe_layer_index - 1
    require(idx == live.domain[6]-1-live.domain[4] and ctx.all_moe_layers is not None
            and 0 <= idx < len(ctx.all_moe_layers)
            and ctx.no_compile_layers[ctx.all_moe_layers[idx]] is alt[2],
            'NONFINITE_REPLAY_CURSOR')
    return alt[1].down_proj, alt[0]


class SharedRead:
    def __init__(self, live):
        self.live = live

    def current(self):
        live = self.live
        if live.thread == threading.get_ident() and live.frame is not None:
            return live.pending
        return None

    def reject(self, exc):
        live = self.live
        if live.pending is not None:
            reason = str(exc)[:150] if str(exc).startswith(('NONFINITE_', 'D032_', 'FUSED_SOURCE_UNEXPOSED')) else type(exc).__name__
            live.first_failure = live.first_failure or reason
            live.stats.record('FAILED', error=reason)
            live.pending = None

    def experts(self, base, *args, **kwargs):
        live = self.live
        if live.thread != threading.get_ident() or live.frame is None:
            return base(*args, **kwargs)
        if live.pending is not None:
            self.reject(ValueError('NONFINITE_NESTED_EXPERT'))
            return base(*args, **kwargs)
        live.pending = {}
        try:
            try:
                require(not getattr(getattr(live,'experts',None),'_megamoe_shared_expert_fused',False),
                        'FUSED_SOURCE_UNEXPOSED')
            except Exception as exc:
                self.reject(exc)
            result = base(*args, **kwargs)
            if live.pending is not None and not live.pending.get('read'):
                self.reject(ValueError('NONFINITE_ADD_NOT_REACHED'))
            return result
        except Exception as exc:
            self.reject(exc)
            raise
        finally:
            live.pending = None

    def qmm(self, base, *args, **kwargs):
        step = self.current()
        live = self.live
        match = (step is not None and step.get('inside') and len(args) >= 2
                 and same(args[1], step['down'].weight))
        y = base(*args, **kwargs)
        if match:
            try:
                require('local' not in step and len(args)==3
                        and args[0].dtype==torch.int8 and args[0].ndim==2
                        and args[0].shape[1]==args[1].shape[0]
                        and same(args[2],step['down'].weight_scale)
                        and kwargs.get('bias') is None and y.dtype==torch.bfloat16
                        and y.shape==(len(args[0]),args[1].shape[1]), 'NONFINITE_PROJECTION')
                scales = kwargs['pertoken_scale']
                require(scales.numel()==len(y) and bool(torch.isfinite(args[2]).all().item()),
                        'NONFINITE_QMM_SCALES')
                step.update(local=y, codes=args[0], scales=scales)
            except Exception as exc:
                self.reject(exc)
        return y

    def shared(self, base, *args, **kwargs):
        step = self.current()
        if step is None:
            return base(*args, **kwargs)
        live = self.live
        try:
            step['down'],step['origin'] = producer(live,base.__self__)
        except Exception as exc:
            self.reject(exc)
            return base(*args, **kwargs)
        step['inside'] = True
        result = base(*args, **kwargs)
        step['inside'] = False
        if self.current() is not None:
            try:
                require(live.bound() and 'local' in step and 'shared' not in step,
                        'NONFINITE_SHARED_SOURCE')
                selected, original, valid = terminal_rows(live.frame, live.replay, len(result))
                y = step['local']
                size = len(result)
                if live.layout=='TENSOR_PARALLEL':
                    require(same(result, y), 'NONFINITE_DIRECT_SOURCE')
                    start = 0
                else:
                    # The original forward pads and gathers the replicated MLP by TP rank.
                    tp = len(live.members)
                    require(live.layout=='SHARED_EXPERT_DATA_PARALLEL_ONLY'
                            and len(y)==(size+tp-1)//tp,'NONFINITE_DP_SLICE')
                    start = live.member*len(y)
                    length = max(0, min(valid-start, len(y)))
                    require(torch.equal(result[start:start+length].view(torch.int16),
                                        y[:length].view(torch.int16)), 'NONFINITE_DP_GATHER')
                local_rows = [i-start for i in selected if start <= i < start+len(y)]
                if local_rows:
                    require(bool(torch.isfinite(step['scales'].reshape(-1)[local_rows]).all().item())
                            and bool(torch.isfinite(y[local_rows] if self.live.spec.mode=='fp16_overflow' else y[local_rows,0]).all().item()),
                            'NONFINITE_QMM_VALUE')
                step.update(shared=result, valid=valid, rows=selected, original=original,
                            offset=start, local_rows=local_rows)
            except Exception as exc:
                self.reject(exc)
        return result

    def reduce(self, base, shared_output, *args, **kwargs):
        step = self.current()
        result = base(shared_output, *args, **kwargs)
        if step is not None:
            try:
                require('shared' in step,'NONFINITE_NO_PRODUCER')
                require('operand' not in step and same(step['shared'], shared_output),
                        'NONFINITE_REDUCTION_INPUT')
                require(result.shape==shared_output.shape and result.dtype==shared_output.dtype,
                        'NONFINITE_REDUCTION_SHAPE')
                step['columns']=(peak_columns(result,step['rows'])
                                 if self.live.spec.mode=='fp16_overflow' else None)
                step['reduced']=features(result,step['rows'],step['columns']).clone()
                step.update(operand=result, same_address=same(result,shared_output))
            except Exception as exc:
                self.reject(exc)
        return result

    def tail(self, base, shared_output, fused_output, **kwargs):
        # Keep the native call, including routing scale and downstream reductions.
        if self.current() is None or shared_output is None:
            return base(shared_output, fused_output, **kwargs)
        try:
            run = self.live.experts
            require(not run._megamoe_shared_expert_fused and
                    (bool(run._explicit_muls_add) == (self.live.reader == 'torch.ops.vllm.muls_add')) and
                    (fused_output.dtype in (torch.bfloat16, torch.float32) if run._explicit_muls_add
                     else bool(run._plain_tail_add) == (self.live.reader == 'Tensor.__add__')),
                    'NONFINITE_TAIL_DRIFT')
        except Exception as exc:
            self.reject(exc)
            return base(shared_output, fused_output, **kwargs)

        def once(xs, ys):
            return (base(xs[0], ys[0], **kwargs),)
        return self.add(once, [shared_output], [fused_output])[0]

    def add(self, base, *args, **kwargs):
        step = self.current()
        # Do not alter earlier adds, other layers or a different consumer.
        if (step is None or 'operand' not in step or step.get('read') or not args
                or not isinstance(args[0], (list, tuple)) or len(args[0])!=1
                or not same(args[0][0],step['operand'])):
            return base(*args,**kwargs)
        live = self.live
        source = step['operand']
        rows = step['rows']
        try:
            require(len(args)==2 and not kwargs and len(args[1])==1
                    and args[1][0].shape==source.shape and args[1][0].dtype==source.dtype
                    and bool(torch.isfinite(features(args[1][0],rows,step['columns'])).all().item()),
                    'NONFINITE_ADD_CONTRACT')
            require(torch.equal(features(source,rows,step['columns']).view(torch.int16),step['reduced'].view(torch.int16)),
                    'NONFINITE_POST_REDUCTION_SCALE')
            self.live.arithmetic={} if self.live.spec.mode=='fp16_overflow' else None
            private = substitute(source, rows, arithmetic=self.live.arithmetic)
        except Exception as exc:
            self.reject(exc)
            return base(*args,**kwargs)
        # Exactly one original addition. A discrepancy after consumption is a
        # failed observation and must not repeat the computation or collective.
        result = base([private],args[1])
        try:
            require(len(result)==1 and result[0].shape==source.shape,'NONFINITE_ADD_RESULT')
            sent=features(private,rows,step['columns'])
            read=features(result[0],rows,step['columns'])
            require(bool((~torch.isinf(sent) | (read==sent)).all()),'NONFINITE_ADD_RESULT')
            self.record(step,source,private,result[0])
            step['read'] = True
        except Exception as exc:
            self.reject(exc)
        return result

    def record(self, step, source, private, output):
        live = self.live
        n = len(step['rows'])
        key = (str(n) if n<=8 else '9+') + ('-single' if sum(live.frame[1].values())==n else '-multi')
        sample = live.measure and key not in live.examples
        facts = confirm(source, private, step['rows'], sample=sample, arithmetic=live.arithmetic)
        if sample:
            facts.update(logical=list(step['original']), local=step['local_rows'], offset=step['offset'],
                         shard_rows=len(step['local']), active=step['valid'], same_address=step['same_address'],
                         qmm=_hash(step['local']), codes=_hash(step['codes']), scale=_hash(step['scales']),
                         output=_hash(output), output_inf=bool(facts['changed']), finite_operands=True)
            live.examples[key] = dict(step=live.steps, read=facts)
        origin = step.get('origin')
        if origin is not None:
            bucket = origin + ('/compact' if step['valid'] < sum(live.frame[1].values()) else '/full')
            proof = live.origins.setdefault(bucket,dict(steps=0,rows=0,scheduled=sum(live.frame[1].values()),
                valid=step['valid'],shape=list(source.shape),logical=list(step['original'][:8]),
                selected=list(step['rows'][:8]),same_address=step['same_address'],
                reduction_input_verified=True,add_feature_exact=True))
            proof['steps'] += 1
            proof['rows'] += n
        live.trace.update(repr((origin,live.frame[0]['request_ids'],step['original'],step['rows'])).encode())
        live.batches[key] += 1
        live.completed += n
        live.changed += facts['changed']
        live.padding += len(source)-step['valid']
        live.joins += 1
        live.stats.record('CHANGED' if facts['changed'] else 'NO_OVERFLOW')
