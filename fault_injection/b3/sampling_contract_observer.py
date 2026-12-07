"""Observe the real exponential producer, wait, division and unchanged noise."""
import contextlib
import hashlib
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

from .contract_observer import ReadonlyObserver, request_rows
from .foundation_binding import require
from .sampling_stream_observer import StreamCalls

EXP = 'aten::exponential_(Tensor(a!) self, float lambd=1., *, Generator? generator=None) -> Tensor(a!)'
DIV = 'aten::div_.Tensor(Tensor(a!) self, Tensor other) -> Tensor(a!)'
ARGMAX = 'aten::argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor'


def digest(value):
    with _disable_current_modes():
        return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class SamplingProfile(StreamCalls):
    def __init__(self, observer, function, stream_type, identity):
        super().__init__(observer, stream_type, identity)
        self.code = function.__code__
        self.active = None

    def profile(self, frame, event, arg):
        super().profile(frame, event, arg)
        o = self.observer
        try:
            if frame.f_code is self.code and event == 'call':
                require(self.active is None, 'SAMPLING_NESTED_RANDOM_CALL')
                probs = frame.f_locals['probs']; generators = frame.f_locals['generators']
                require(probs.ndim == 2 and probs.dtype == torch.float32 and probs.is_contiguous(), 'SAMPLING_PROBS_LAYOUT')
                require(type(generators) is dict and all(type(i) is int and 0 <= i < probs.shape[0]
                    and isinstance(g, torch.Generator) for i, g in generators.items()), 'SAMPLING_GENERATORS')
                self.active = dict(call=o.next_id(), probs=probs, generators=generators, q=None, snapshot=None)
                o.append(dict(kind='sampling_begin', frame=o.local.frame, call=self.active['call'],
                    inputs=o.values(probs), rows=request_rows(o.runner), generator_rows=sorted(generators)))
            elif (event == 'return' and self.codes.get(frame.f_code) == 'wait_stream'
                    and frame.f_back is not None and frame.f_back.f_code is self.code):
                require(self.active is not None, 'SAMPLING_WAIT_WITHOUT_RANDOM_CALL')
                q = frame.f_back.f_locals['q']; active = self.active
                require(active['q'] is None and q.shape == active['probs'].shape and q.dtype == torch.float32
                    and q.is_contiguous(), 'SAMPLING_NOISE_LAYOUT')
                with _disable_current_modes():
                    snapshot = q.detach().cpu().clone()
                active.update(q=q, snapshot=snapshot)
                o.append(dict(kind='sampling_noise_ready', frame=o.local.frame, call=active['call'],
                    noise=o.values(q), noise_sha256=digest(snapshot)))
            elif frame.f_code is self.code and event == 'return':
                active = self.active
                require(active is not None and active['q'] is frame.f_locals.get('q')
                    and active['snapshot'] is not None, 'SAMPLING_NOISE_SOURCE_MISSING')
                with _disable_current_modes():
                    after = active['q'].detach().cpu()
                    unchanged = digest(after) == digest(active['snapshot'])
                require(unchanged, 'SAMPLING_ORIGINAL_NOISE_CHANGED')
                o.append(dict(kind='sampling_end', frame=o.local.frame, call=active['call'],
                    outputs=o.values(arg), original_noise_unchanged=True, noise_sha256=digest(after)))
                self.active = None
        except Exception as error:
            o.capture_error('SAMPLING_CALL_OBSERVATION:' + str(error))
            if frame.f_code is self.code and event == 'return':
                self.active = None

    @contextlib.contextmanager
    def scope(self):
        try:
            with super().scope():
                yield
        finally:
            if self.active is not None:
                self.observer.capture_error('SAMPLING_RANDOM_CALL_INCOMPLETE')
            self.active = None


class SamplingOptions(TorchDispatchMode):
    def __init__(self, observer):
        super().__init__(); self.o = observer

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}; o = self.o
        schema = str(func._schema)
        if schema not in (EXP, DIV, ARGMAX) or o.profile_calls.active is None:
            return func(*args, **kwargs)
        metadata = {}
        try:
            active = o.profile_calls.active
            require(active is not None, 'SAMPLING_OPERATOR_OUTSIDE_RANDOM_CALL')
            values = {f.name: v for f, v in zip(func._schema.arguments, args)}
            require(not set(values) & set(kwargs), 'SAMPLING_DUPLICATE_ARGUMENT')
            values.update(kwargs)
            for field in func._schema.arguments:
                if field.name not in values:
                    require(field.has_default_value(), 'SAMPLING_REQUIRED_ARGUMENT')
                    values[field.name] = field.default_value
            metadata = dict(sampling_call=active['call'], stream=o.stream_identity(o.current_stream()), actual_options_complete=True)
            if schema == EXP:
                generator = values['generator']
                # Dispatcher materializes a new Python Generator wrapper. Join
                # the live GeneratorImpl, not Python wrapper identity or seed.
                metadata.update(lambd=values['lambd'], generator_rows=[i for i, g in active['generators'].items()
                    if isinstance(generator, torch.Generator) and g._cdata == generator._cdata and g.device == generator.device],
                    global_generator=generator is None)
                require(generator is None or metadata['generator_rows'], 'SAMPLING_FOREIGN_GENERATOR')
            elif schema == DIV:
                require(values['self'] is active['probs'] and active['snapshot'] is not None, 'SAMPLING_DIVISION_PROBS_JOIN')
                with _disable_current_modes():
                    expected = active['snapshot'].clone()
                    if o.handler == 'noise_bias':
                        expected[:, 1::2] *= 65536
                    actual = values['other'].detach().cpu()
                    require(digest(expected) == digest(actual), 'SAMPLING_DIVISION_NOISE_REFERENCE')
                metadata.update(reference_sha256=digest(expected), actual_sha256=digest(actual), handler=o.handler,
                    private_noise=values['other'].untyped_storage()._cdata != active['q'].untyped_storage()._cdata)
                require(metadata['private_noise'] == (o.handler is not None), 'SAMPLING_PRIVATE_NOISE_OWNERSHIP')
            else:
                metadata.update(dim=values['dim'], keepdim=values['keepdim'])
        except Exception as error:
            o.capture_error('SAMPLING_OPERATOR_OBSERVATION:' + str(error)); metadata['actual_options_complete'] = False
        stack = getattr(o.local, 'sampling_options', []); o.local.sampling_options = stack
        row = dict(schema=schema, metadata=metadata, observed=0); stack.append(row)
        try:
            return func(*args, **kwargs)
        finally:
            if stack.pop() is not row or row['observed'] != 1:
                o.capture_error('SAMPLING_OPERATOR_OPTIONS_JOIN')


class SamplingObserver(ReadonlyObserver):
    def configure(self, function, stream_type, stream_identity, current_stream, handler=None):
        require(handler in (None, 'noise_bias'), 'SAMPLING_HANDLER')
        self.handler = handler; self.stream_identity = stream_identity; self.current_stream = current_stream
        self.profile_calls = SamplingProfile(self, function, stream_type, stream_identity)
        self.installed = True

    def append(self, event):
        if event['kind'] == 'operator' and event['schema'] in (EXP, DIV, ARGMAX) and self.profile_calls.active is not None:
            stack = getattr(self.local, 'sampling_options', [])
            if not stack or stack[-1]['schema'] != event['schema']:
                self.capture_error('SAMPLING_OPTIONS_MISSING')
            else:
                event.update(stack[-1]['metadata']); stack[-1]['observed'] += 1
        super().append(event)

    @contextlib.contextmanager
    def scope(self, boundary, args, kwargs):
        with super().scope(boundary, args, kwargs):
            if boundary == 'sample_tokens':
                if sys.getprofile() is not None:
                    self.capture_error('SAMPLING_FOREIGN_PROFILER')
                    yield
                else:
                    with self.profile_calls.scope(), SamplingOptions(self):
                        yield
            else:
                yield
