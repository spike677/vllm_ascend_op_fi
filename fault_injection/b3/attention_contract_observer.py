"""Observe real attention methods inside opaque operators without replay.

This capture helper does not bind C11/C12 or authorize any fault. Exact source,
natural base/view, valid rows and numerical-consumer joins are still required.
"""
import contextlib
import copy
import sys

from .contract_observer import ReadonlyObserver, ObserveMode, request_rows
from .foundation_binding import require
from .kv_backend_observer import KVOptions


class AttentionMode(ObserveMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        o = self.observer
        # Outer and actual-method scopes may both be visible. Preserve product
        # modes but record each real operator only once, at the inner boundary.
        if getattr(o.local, 'dispatch_depth', 0):
            return func(*args, **(kwargs or {}))
        o.local.dispatch_depth = 1
        try:
            result=super().__torch_dispatch__(func, types, args, kwargs)
            observed=getattr(o,'native_operator_result',None)
            if observed is not None:
                try:observed(func,args,kwargs or {},result)
                except Exception as error:o.capture_error('NATIVE_OPERATOR:'+str(error))
            return result
        finally:
            o.local.dispatch_depth = 0


class AttentionOptions(KVOptions):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if getattr(self.o.local, 'dispatch_depth', 0):
            return func(*args, **(kwargs or {}))
        return super().__torch_dispatch__(func, types, args, kwargs)


class AttentionCalls:
    def __init__(self, observer, methods):
        self.o = observer
        self.codes = {}
        self.pending = {}
        self.order = []
        for site, obj, kind, fn in methods:
            require(kind in ('writer', 'compute') and fn.__self__ is obj, 'ATTENTION_BOUND_METHOD_REQUIRED')
            entries = self.codes.setdefault(fn.__func__.__code__, {})
            require(id(obj) not in entries, 'ATTENTION_DUPLICATE_BOUNDARY')
            entries[id(obj)] = (site, obj, kind)
        self.callback = self.profile

    def profile(self, frame, event, arg):
        extra=getattr(self.o,'alias_profile',None)
        if extra is not None:extra.profile(frame,event,arg)
        entries = self.codes.get(frame.f_code)
        if entries is None or event not in ('call', 'return'):
            return
        entry = entries.get(id(frame.f_locals.get('self')))
        if entry is None:
            return
        o = self.o
        try:
            if event == 'call':
                require(o.local.depth > 0, 'ATTENTION_OUTSIDE_CAPTURE')
                site, obj, kind = entry
                values = frame.f_locals
                call = o.next_id()
                context = contextlib.ExitStack()
                previous_depth = getattr(o.local, 'dispatch_depth', 0)
                # A real Python backend may run inside an opaque custom-op
                # kernel while the outer observation is still on the stack.
                o.local.dispatch_depth = 0
                context.callback(setattr, o.local, 'dispatch_depth', previous_depth)
                context.enter_context(AttentionMode(o))
                context.enter_context(AttentionOptions(o))
                self.pending[id(frame)] = (call, site, kind, context)
                self.order.append(id(frame))
                o.boundaries.append(call)
                metadata = values.get('attn_metadata')
                fields = {}
                for name in ('num_actual_tokens', 'num_prefills', 'num_decodes',
                             'seq_lens_list', 'actual_seq_lengths_q', 'causal'):
                    value = getattr(metadata, name, None)
                    require(value is None or type(value) in (int, bool, list), 'ATTENTION_METADATA_TYPE')
                    fields[name] = copy.deepcopy(value)
                o.append(dict(kind='attention_begin', frame=o.local.frame, call=call,
                    site=site, boundary=kind, metadata=fields,
                    rows=request_rows(o.runner),
                    geometry={name:getattr(obj,name,None) for name in ('num_heads','num_kv_heads','head_size','scale')},
                    mask=o.values(getattr(metadata,'attn_mask',None)),
                    inputs={name:o.values(values.get(name)) for name in ('query','key','value','output','kv_cache')},
                    cache={name:o.values(getattr(obj, name, None)) for name in ('key_cache','value_cache')}))
            elif id(frame) in self.pending:
                call, site, kind, context = self.pending[id(frame)]
                try:
                    require(self.order[-1] == id(frame) and o.boundaries[-1] == call,
                            'ATTENTION_BOUNDARY_ORDER')
                    o.append(dict(kind='attention_end', frame=o.local.frame, call=call,
                        site=site, boundary=kind, outputs=o.values(arg)))
                finally:
                    context.close()
                    self.pending.pop(id(frame))
                    self.order.pop()
                    o.boundaries.pop()
        except Exception as error:
            o.capture_error('ATTENTION_OBSERVATION:' + str(error))

    @contextlib.contextmanager
    def scope(self):
        require(sys.getprofile() is None, 'ATTENTION_FOREIGN_PROFILER')
        sys.setprofile(self.callback)
        try:
            yield
        finally:
            if sys.getprofile() is self.callback:
                sys.setprofile(None)
            else:
                self.o.capture_error('ATTENTION_PROFILER_REPLACED')
            if self.pending:
                self.o.capture_error('ATTENTION_INCOMPLETE_CALL')
            for key in reversed(self.order):
                self.pending[key][3].close()
            self.pending.clear()
            self.order.clear()
            self.o.boundaries.clear()
            extra=getattr(self.o,'alias_profile',None)
            if extra is not None:extra.close()


class AttentionObserver(ReadonlyObserver):
    def configure(self, methods, schemas):
        self.schemas = frozenset(schemas)
        self.option_stack = []
        self.boundaries = []
        self.calls = AttentionCalls(self, methods)

    def append(self, event):
        if event['kind'] == 'operator':
            event['attention_boundary'] = self.boundaries[-1] if self.boundaries else None
            if event['schema'] in self.schemas:
                if self.option_stack:
                    event.update(self.option_stack[-1]['metadata'])
                    self.option_stack[-1]['observed'] += 1
                else:
                    self.capture_error('ATTENTION_OPTIONS_MISSING')
        super().append(event)

    @contextlib.contextmanager
    def scope(self, boundary, args, kwargs):
        require(getattr(self.local, 'depth', 0) == 0, 'ATTENTION_NESTED_EXECUTE')
        self.local.depth = 1
        self.local.modules = []
        with self.lock:
            self.active_threads += 1
            self.frame_sequence += 1
            self.local.frame = self.frame_sequence
        notices = [getattr(x, 'num_scheduled_tokens') for x in list(args)+list(kwargs.values())
                   if isinstance(getattr(x, 'num_scheduled_tokens', None), dict)]
        self.local.scheduled = notices[0] if len(notices) == 1 else None
        self.append(dict(kind='frame_begin', frame=self.local.frame, boundary=boundary,
            rank=self.rank, rows=request_rows(self.runner), scheduler_notices=copy.deepcopy(notices)))
        try:
            require(self.active_threads == 1, 'ATTENTION_CONCURRENT_CAPTURE')
            with self.calls.scope(), AttentionMode(self):
                yield
        finally:
            self.append(dict(kind='frame_end', frame=self.local.frame, boundary=boundary, rows=request_rows(self.runner)))
            self.local.depth = 0
            self.local.modules = []
            with self.lock:
                self.active_threads -= 1
