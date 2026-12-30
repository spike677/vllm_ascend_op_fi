"""D032 V2 adapter for an isolated, already reviewed projection.

One binding spans all model steps. The caller must fence the whole group
before installing/removing wrappers. This module supplies no RPC or authority.
"""
from .service_catalogue import COMPUTE_MODES
from collections import Counter
import functools
import hashlib
import inspect
import threading

import torch

from .quant import same
from .quant_squeeze import Squeeze
from .service_projection import Projection
from .quant_squeeze_join import local_spans, invoke_qmm, SqueezeCounters
from .readonly_v2_rows import request_rows


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _hash(t):
    b = t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(b).hexdigest()


def idle_execution(base):
    """Identify MRv2's explicit dummy/profile call, never infer it from missing rows."""
    signature = inspect.signature(base)
    slots = [k for k,p in signature.parameters.items()
             if p.kind in (p.POSITIONAL_ONLY,p.POSITIONAL_OR_KEYWORD)]
    flags = tuple((key,slots.index(key) if key in slots else None)
                  for key in ('dummy_run','is_profile') if key in signature.parameters)
    return lambda a,kw: any((a[i] if i is not None and i<len(a) else kw.get(key)) is True
                            for key,i in flags)


class SqueezeV2:
    """One worker, only supported for unsharded and non-speculative token rows."""
    def __init__(self, runner, projection, ops, spec, *, measure=False):
        require(type(spec) in (Squeeze, Projection), 'D032_VARIANT')
        self._init_schedule(runner, projection, ops, spec, measure)
        self.weight, self.scale = projection.weight, projection.weight_scale

    def _init_schedule(self, runner, module, ops, spec, measure):
        self.persistent = None
        self.runner, self.module, self.ops = runner, module, ops
        self.spec = spec
        self.measure = measure
        self.stats = SqueezeCounters()
        self.max_consumed_reqs = 0
        self.pins = []
        self.thread = self.pending = self.frame = None
        self.steps = self.missing = self.completed = self.padding = 0
        self.batches = Counter()
        self.rejected = 0
        self.examples = {}
        self.trace = hashlib.sha256()
        self.first_failure = None

    def _bind(self, obj, name, call):
        base = getattr(obj, name)
        require(callable(base) and not hasattr(base, '_d032_v2'), 'D032_BUSY')
        owned = name in vars(obj)
        if not owned:
            require(getattr(base, '__self__', None) is obj and
                    base.__func__ is getattr(type(obj), name), 'D032_FOREIGN_BINDING')

        from .bindings.interfaces import identity_guard
        verify = identity_guard(obj, name, base, owned)
        if name == 'npu_dynamic_quant' and self.spec.mode == 'input_fp16_cast':
            # An independent producer for private rows. Never retain or replay
            # the single-use guard of the completed activation call.
            self._encode_rows = base
        from .bindings.guards import observe, reject
        from .bindings.config import settings
        native = settings() is not None

        # A joined MoE call still contributes the original rows to the DP/EP
        # communication. Its own reader masks dummy spans after the collective.
        idle = (idle_execution(base) if name == 'execute_model' and
                not getattr(self,'joins_dummy',False) else None)

        @functools.wraps(base)
        def dispatch(*args, **kwargs):
            checked = getattr(self,'dispatch_checked',None)
            if not native and checked is None:
                # The offline replay harness asserts exact exception sentinels.
                verify(dispatch)
                if idle is not None and idle(args,kwargs):
                    self.idle_calls = getattr(self,'idle_calls',0) + 1
                    return base(*args,**kwargs)
                return call(base,*args,**kwargs)
            try:
                verify(dispatch)
                skip = idle is not None and idle(args,kwargs)
            except Exception as exc:
                reject(self,exc,name)
                return base(*args,**kwargs)
            if skip:
                self.idle_calls = getattr(self,'idle_calls',0) + 1
                return base(*args,**kwargs)
            # Match a consumed (changed or conditionally skipped) attempt to
            # this exact scheduled forward. Never infer a batch from HTTP concurrency.
            scheduled = None
            if name == 'execute_model':
                output = args[0] if args else kwargs.get('scheduler_output')
                scheduled = getattr(output, 'num_scheduled_tokens', None)
            prior = self.stats.counts['consumed'] if isinstance(scheduled,dict) else None
            if checked is not None:
                result = checked(name,call,base,lambda:None,args,kwargs)
            else:
                result = observe(self,name,call,base,args,kwargs)
            if prior is not None and self.stats.counts['consumed'] > prior:
                self.max_consumed_reqs = max(self.max_consumed_reqs,
                    sum(1 for n in scheduled.values() if isinstance(n,int) and n>0))
            return result
        dispatch._d032_v2 = True
        setattr(obj, name, dispatch)
        self.pins.append((obj, name, dispatch, base, owned))

    def attach(self):
        require(not self.pins and not self.steps, 'D032_ALREADY_ATTACHED')
        try:
            self._bind(self.runner, 'execute_model', self.execute)
            self._bind(self.runner, 'prepare_inputs', self.prepare)
            self._bind(self.ops, 'npu_dynamic_quant', self.dq)
            self._bind(self.ops, 'npu_quant_matmul', self.qmm)
        except Exception:
            self.detach()
            raise

    def detach(self):
        require(self.thread is None and self.pending is None and self.frame is None, 'D032_IN_FLIGHT')
        require(all(getattr(o,k) is h for o,k,h,_,_ in self.pins), 'D032_BINDING_CHANGED')
        for obj, key, _, base, owned in reversed(self.pins):
            if owned:
                setattr(obj,key,base)
                require(getattr(obj,key) is base, 'D032_RESTORE_ATTRIBUTE')
            else:
                delattr(obj,key)
                now = getattr(obj,key)
                require(key not in vars(obj) and now.__self__ is obj and
                        now.__func__ is base.__func__, 'D032_RESTORE_METHOD')
        self.pins.clear()

    def execute(self, base, scheduler_output, *args, **kwargs):
        require(self.thread is None, 'D032_OVERLAP')
        self.thread = threading.get_ident()
        prior = self.stats.counts['attempts']
        try:
            return base(scheduler_output, *args, **kwargs)
        except Exception as exc:
            self.first_failure = self.first_failure or (str(exc)[:160] if str(exc).startswith('D032_')
                                                        else type(exc).__name__)
            raise
        finally:
            if self.frame is not None and self.stats.counts['attempts'] == prior:
                self.missing += 1
            self.thread = self.pending = self.frame = None

    def prepare(self, base, scheduler_output, *args, **kwargs):
        batch = base(scheduler_output, *args, **kwargs)
        if self.thread != threading.get_ident():
            return batch
        self.steps += 1
        try:
            require(self.frame is None, 'D032_DUPLICATE_FRAME')
            self.frame = (request_rows(self.runner, batch), dict(scheduler_output.num_scheduled_tokens))
        except Exception as exc:
            from .bindings.guards import reject
            self.frame = self.pending = None
            reject(self,exc,'prepare_inputs')
        return batch

    def dq(self, base, x, *args, **kwargs):
        pair = base(x,*args,**kwargs)
        if self.thread == threading.get_ident() and self.frame is not None:
            self.pending = None
            if isinstance(x,torch.Tensor) and x.ndim == 2 and x.shape[1] == self.weight.shape[0]:
                # Never reinterpret a smooth, group-indexed or multi-scale activation as raw.
                if not args and not any(v is not None for k,v in kwargs.items() if k!='dst_type'):
                    if self.spec.mode=='input_fp16_cast':
                        from functools import partial
                        self.requantize=partial(self._encode_rows,**kwargs)
                    self.pending = (x,pair)
        return pair

    def qmm(self, base, *args, **kwargs):
        if self.thread != threading.get_ident() or not same(
                args[1] if len(args)>1 else kwargs.get('x2'), self.weight):
            return base(*args,**kwargs)
        # One target call runs on the owner thread. The inner consumer records its
        # own failures, whereas matching guards can reject before reaching it.
        prior_failed = self.stats.counts['failed']
        executed = False
        output = None
        def consumer(*a,**kw):
            nonlocal executed, output
            executed = True
            output = None
            output = base(*a,**kw)
            return output
        try:
            return self._paired(consumer, args, kwargs)
        except Exception as exc:
            # Keep the first error. A real consumer exception has no legal
            # substitute. Never replay a completed or attempted matmul.
            from .bindings.guards import irreversible, reject
            if irreversible(exc) or executed and output is None:
                raise
            reject(self,exc,'npu_quant_matmul',counted=self.stats.counts['failed'] != prior_failed)
            self.pending = None
            if not executed:
                return base(*args,**kwargs)
            if output is not None:
                return output
            raise

    def scale_read(self, kwargs, spans):
        require(self.spec.mode != 'previous_scale', 'D032_PREDECESSOR_UNBOUND')

    def _paired(self, base, args, kwargs):
        require(self.module.weight is self.weight and self.module.weight_scale is self.scale, 'D032_REBOUND')
        require(self.frame and self.pending, 'D032_CURRENT_BATCH_PAIR_MISSING')
        source, produced = self.pending
        self.pending = None
        rows, planned = self.frame
        spans = local_spans(rows, planned, source.shape[0])
        valid = sum(t.stop-t.start for t in spans)
        grouped = len(spans)
        label = (str(grouped) if grouped <= 8 else '9+') + ('-single' if valid==grouped else '-multi')
        sample = self.measure and label not in self.examples
        self.trace.update(repr([(s.sequence,s.start,s.stop) for s in spans]).encode())
        result = invoke_qmm(base,args,kwargs,module=self.module,source=source,
                     produced=produced,spans=spans,spec=self.spec,stats=self.stats,sample=sample,
                     persistent=self.persistent,scale_read=self.scale_read(kwargs,spans),
                     columns=getattr(self,"main_columns",None),requantize=getattr(self,"requantize",None))
        self.batches[label] += 1
        self.padding += source.shape[0]-valid
        self.completed += grouped
        if sample:
            # Only the first frame of each size class on the development instance.
            self.examples[label] = dict(step=self.steps,source=_hash(source),output=_hash(result),
                                        per_request_output=[_hash(result[s.start:s.stop]) for s in spans],
                                        detail=self.stats.history[-1])
        return result

    def report(self):
        return dict(max_consumed_reqs=self.max_consumed_reqs,
                    compute=self.stats.history[-1].get('metrics') if self.stats.history and
                    self.spec.mode in COMPUTE_MODES else None,
                    mode=self.spec.mode,gain=self.spec.gain,steps=self.steps,attempts=dict(self.stats.counts),
                    persistent_writes=int(bool(self.persistent and self.persistent.sealed)),
                    persistent_sha256=list(self.persistent.sealed) if self.persistent else [],
                    skipped=dict(self.stats.skipped),first_failure=self.first_failure or self.stats.first_error,
                    missing=self.missing,idle_calls=getattr(self,'idle_calls',0),rejected=self.rejected,readers=self.completed,batches=dict(self.batches),padding=self.padding,
                    membership_sha256=self.trace.hexdigest(),examples=dict(self.examples),pins=len(self.pins),
                    idle=not self.pins and self.thread is None and self.frame is None and self.pending is None)
