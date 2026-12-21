"""Intervene only at a confirmed shared-expert SwiGLU reader in a scheduled step."""
import torch

from .quant import same
from .quant_squeeze_v2 import _hash, require
from .service_gate_ops import reduce_gate, dispatch_rows
from .service_prepared_text import TextOperand


def expected_rows(full, width, tp, mode):
    if mode == 'TENSOR_PARALLEL':
        return [sum(s.stop-s.start for s in full)]*tp
    require(mode=='SHARED_EXPERT_DATA_PARALLEL_ONLY', 'GATE_LAYOUT')
    return [sum(max(0,min((i+1)*width,s.stop)-max(i*width,s.start)) for s in full)
            for i in range(tp)]


class GateCall(TextOperand):
    """Bracket one submitted Gate-Up, never select another layer by shape."""

    def current(self):
        return self.live.pending if self.in_step() else None

    def refuse(self, exc):
        live = self.live
        if live.pending is not None:
            reason = str(exc)[:144] if str(exc).startswith(('GATE_', 'D032_')) else type(exc).__name__
            live.stats.record('FAILED', error=reason)
            live.first_failure = live.first_failure or reason
            live.pending = None

    def finish_shared(self, base, submitted_gate_up, milestones):
        if not self.in_step():
            return base(submitted_gate_up, milestones)
        live = self.live
        if self.current() is not None:
            self.refuse(ValueError('GATE_REENTRY'))
            return base(submitted_gate_up, milestones)
        step = live.pending = {}
        try:
            require(live.bound() and submitted_gate_up.path.name == live.dispatch,
                    'GATE_PATH_DRIFT')
            t = submitted_gate_up.gate_up
            require(t.ndim == 2 and t.shape[1] == live.width and t.is_contiguous()
                    and submitted_gate_up.hidden_states.shape == (len(t), live.hidden),
                    'GATE_SUBMISSION')
            full, local, start, size = dispatch_rows(
                live.frame, rows=len(t), mode=live.layout, metadata=submitted_gate_up.local_dp_metadata,
                tp=live.tp, member=live.member,prepared=getattr(live,'prepared_rows',None))
            info = self.frame_info(full)
            require(info[0] == full, 'GATE_GLOBAL_FRAME')
            # A single decode can leave an entire member with only padding.
            # A later call in the same bucket may have real rows on this member.
            if live.measure and live.examples.get(info[2],{}).get('detail',{}).get('code')=='EMPTY_SHARD':
                info = (*info[:3],True)
            step.update(submitted=submitted_gate_up, local=local, start=start, size=size,
                        info=info, reader=False)
        except Exception as exc:
            self.refuse(exc)
        try:
            # Framework stream waits, quantization, activation and projection run once.
            y = base(submitted_gate_up, milestones)
        except Exception as exc:
            self.refuse(exc)
            raise
        if live.pending is not None:
            try:
                require(step.get('reader') and (not live.fused or step.get('down')),
                        'GATE_MISSING_READER')
                require(y.shape == (len(t), live.hidden), 'GATE_OUTPUT_SHAPE')
                self.record_step(step, y)
            except Exception as exc:
                self.refuse(exc)
            finally:
                live.pending = None
        return y

    def record_step(self, step, output):
        live = self.live
        source = step['submitted'].gate_up
        full, valid, key, sample = step['info']
        local = step['local']
        m = step['metrics']
        if sample:
            require(_hash(source) == step['before'], 'GATE_SOURCE_DRIFT')
            output_hash=_hash(output)
            fragments=[_hash(output[s.start:s.stop]) for s in local]
            m.update(offset=step['start'], total=step['size'], local_rows=len(source),
                     tp=live.tp, member=live.member, path=live.dispatch, layout=live.layout,
                     consumer=live.spec.role.reader(live.model), activation=step['activation'],
                     output_shape=list(output.shape), post_source=_hash(source),
                     down=step.get('down_digest'), scale=step.get('scale'))
        code = 'EMPTY_SHARD' if not local else 'CHANGED' if m['changed'] else 'NO_OPERAND_CHANGE'
        # Per-member totals are reconstructed from the global schedule on each
        # worker. A rank that processed only padding must not claim a hit.
        expected = expected_rows(full, len(source), live.tp, live.layout)
        require(expected[live.member] == m['valid_rows'], 'GATE_SHARD_ROWS')
        totals = live.coverage
        totals['expected'] = [a+b for a,b in zip(totals['expected'],expected)]
        totals['valid'] += m['valid_rows']
        totals['changed'] += m['changed_rows']
        totals['parts'] += len(local)
        totals['empty'] += int(not local)
        live.trace.update(repr([(s.sequence,s.start,s.stop) for s in full]).encode())
        live.batches[key] += 1
        live.completed += len(local)
        live.padding += len(source) - m['valid_rows']
        live.stats.record(code, metrics=m if sample else {})
        if sample and (key not in live.examples or code == 'CHANGED'):
            live.examples[key] = dict(step=live.steps, source=step['before'], output=output_hash,
                                      per_request_output=fragments,
                                      detail=live.stats.history[-1])

    def operand(self, step, x):
        require(not step['reader'] and same(x, step['submitted'].gate_up), 'GATE_WRONG_SOURCE')
        local, sample = step['local'], step['info'][-1]
        if sample:
            step['before'] = _hash(x)
        if local:
            value, metrics = reduce_gate(x, local, self.live.spec, sample=sample)
        else:
            value = x
            metrics = dict(changed=0, changed_rows=0, valid_rows=0, width=x.shape[1]//2,
                           significant_bits=self.live.spec.gain, input_dtype=str(x.dtype), segments=[])
        step['metrics'] = metrics
        return value

    def activation(self, base, *args, **kwargs):
        step = self.current()
        if step is None:
            return base(*args, **kwargs)
        live = self.live
        try:
            if live.fused:
                require(not args and kwargs.get('activate_left') is True and
                        kwargs.get('bias') is None and kwargs.get('group_index') is None and
                        kwargs.get('quant_mode') == kwargs.get('swiglu_mode') == 1 and
                        same(kwargs.get('weight_scale'), live.module.gate_up_proj.weight_scale_fp32)
                        and same(kwargs.get('activation_scale'), step['submitted'].gate_up_input_scale),
                        'GATE_DEQUANT_INPUT')
                x = kwargs['x']
                require(x.dtype == torch.int32, 'GATE_INT_DTYPE')
                kwargs = dict(kwargs, x=self.operand(step, x))
            else:
                require(len(args) == 1 and not kwargs and args[0].dtype == torch.bfloat16,
                        'GATE_FLOAT_INPUT')
                x = args[0]
                args = (self.operand(step, x),)
        except Exception as exc:
            self.refuse(exc)
            return base(*args, **kwargs)
        result = base(*args, **kwargs)
        try:
            if live.fused:
                codes, scale = result
                require(codes.dtype == torch.int8 and scale.numel() == len(x), 'GATE_REQUANT')
                step.update(codes=codes, scales=scale)
            else:
                codes = result
                require(codes.dtype == x.dtype, 'GATE_SILU_DTYPE')
            require(codes.shape == (len(x), x.shape[1]//2), 'GATE_ACTIVATION_SHAPE')
            if step['info'][-1]:
                step['activation'] = _hash(codes)
                if live.fused:
                    step['scale'] = _hash(scale)
            step['reader'] = True
        except Exception as exc:
            self.refuse(exc)
        return result

    def down_qmm(self, base, *args, **kwargs):
        step = self.current()
        if step is None or len(args)<2 or not same(args[1], self.live.module.down_proj.weight):
            return base(*args, **kwargs)
        try:
            require(step['reader'] and not step.get('down') and same(args[0],step['codes'])
                    and same(kwargs.get('pertoken_scale'),step['scales'])
                    and len(args)==3 and same(args[2],self.live.module.down_proj.weight_scale),
                    'GATE_QMM_OPERANDS')
            if step['info'][-1]:
                require(_hash(args[0])==step['activation'] and
                        _hash(kwargs['pertoken_scale'])==step['scale'], 'GATE_CODES_CHANGED')
        except Exception as exc:
            self.refuse(exc)
            return base(*args, **kwargs)
        y = base(*args, **kwargs)
        try:
            require(y.shape==(len(args[0]),self.live.hidden) and
                    y.dtype==step['submitted'].hidden_states.dtype, 'GATE_DOWN_OUTPUT')
            if step['info'][-1]:
                step['down_digest']=_hash(y)
            step['down']=True
        except Exception as exc:
            self.refuse(exc)
        return y
