"""Bounded readonly operator/module dataflow capture for dedicated surveys.

No numeric tensors are copied, hashed, modified or recomputed. The observation
contains complete operator schemas and per-frame storage joins, never reusable
addresses. A truncated/failed capture cannot support a passed contract.
"""
import contextlib
import functools
import hashlib
import inspect
import json
import threading
import uuid
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

from .capability_inventory import module_tree, plain, stored
from .environment import fingerprint
from .stack import binding_observation


def request_rows(runner):
    """Observe stored batch rows without executing req_ids/proxy properties.

0.26/0.30 InputBatch.req_ids is a property over _req_ids. Both the stored
sequence and inverse mapping must agree; neither a name nor a row count alone
establishes ownership. This fragment does not establish MoE/padding ownership.
"""
    from .runner_adapters import for_runner
    adapter = for_runner(runner)
    if adapter is not None and adapter.kind == 'prepared_batch':
        return adapter.rows()
    batch = stored(runner, 'input_batch')
    ids = stored(batch, '_req_ids')
    if ids is None:
        ids = stored(batch, 'req_ids')
    inverse = stored(batch, 'req_id_to_index')
    good = (type(ids) is list and all(type(x) is str and x for x in ids)
            and len(set(ids)) == len(ids) and type(inverse) is dict
            and all(type(k) is str and type(v) is int for k, v in inverse.items())
            and inverse == {rid: index for index, rid in enumerate(ids)})
    return dict(status='OBSERVED' if good else 'UNKNOWN', request_ids=plain(ids),
        request_to_row=plain(inverse), reason=None if good else 'BATCH_ROW_INVERSE_UNPROVEN',
        scope='stored InputBatch rows only; not prepared/padded operator rows')


def walk(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif type(value) in (list, tuple):
        for item in value:
            yield from walk(item)
    elif type(value) is dict:
        for item in value.values():
            yield from walk(item)


class ObserveMode(TorchDispatchMode):
    def __init__(self, observer):
        super().__init__()
        self.observer = observer

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        o = self.observer
        if o.truncated:
            return func(*args, **kwargs)
        try:
            with _disable_current_modes():
                schema = func._schema
                arguments = {field.name: value for field, value in zip(schema.arguments, args)}
                arguments.update(kwargs)
                before = {key: o.values(value) for key, value in arguments.items()}
                call_id = o.next_id()
        except Exception as error:
            o.capture_error('OPERATOR_METADATA_UNPROVEN:' + type(error).__name__)
            o.truncated = True
            return func(*args, **kwargs)
        try:
            result = func(*args, **kwargs)
        except BaseException as error:
            o.capture_error('OPERATOR_RAISED:' + type(error).__name__)
            raise
        try:
          with _disable_current_modes():
            o.append(dict(kind='operator', call_id=call_id, frame=o.local.frame,
                module_stack=list(getattr(o.local, 'modules', [])),
                schema=str(schema), namespace=schema.name.split('::')[0],
                name=schema.name, overload=schema.overload_name,
                arguments=[dict(name=a.name, type=str(a.type), kwarg_only=a.kwarg_only,
                    default=plain(a.default_value) if a.has_default_value() else None,
                    has_default=a.has_default_value(), write_alias=None if a.alias_info is None else a.alias_info.is_write)
                    for a in schema.arguments],
                returns=[dict(type=str(a.type), has_alias=a.alias_info is not None,
                              write_alias=None if a.alias_info is None else a.alias_info.is_write) for a in schema.returns],
                inputs=before, outputs=o.values(result)))
        except Exception as error:
            o.capture_error('OPERATOR_RESULT_METADATA_UNPROVEN:' + type(error).__name__)
            o.truncated = True
        return result


class ReadonlyObserver:
    def __init__(self, model, runner, *, rank, max_events=50000, max_bytes=64 * 1024 * 1024):
        if not 1 <= max_events <= 100000 or not 1024 <= max_bytes <= 256 * 1024 * 1024:
            raise ValueError('CONTRACT_CAPTURE_BUDGET_INVALID')
        self.model, self.runner, self.rank = model, runner, rank
        self.max_events, self.max_bytes = max_events, max_bytes
        self.events, self.pins, self.handles, self.errors = [], [], [], []
        self.local = threading.local()
        self.lock = threading.RLock()
        self.sequence = self.frame_sequence = self.bytes = 0
        self.truncated = False
        self.capture_id = uuid.uuid4().hex
        self.installed = False
        self.active_threads = 0
        self.storage_tokens = {}
        self.storage_epoch = 0
        self.last_execute_frame = None
        self.last_scheduled = None

    def rows(self):
        from .readonly_v2_rows import is_v2, unknown
        if is_v2(self.runner):
            return getattr(self.local, 'v2_rows', unknown())
        return request_rows(self.runner)

    def next_id(self):
        with self.lock:
            self.sequence += 1
            return self.sequence

    def capture_error(self, reason):
        with self.lock:
            if reason not in self.errors:
                self.errors.append(reason)

    def values(self, value):
        if self.truncated:
            return []
        result = []
        for t in walk(value):
            try:
                version = t._version
            except RuntimeError:
                version = None
            try:
                storage = t.untyped_storage()
                # Weak tensor witnesses distinguish allocation reuse without
                # retaining a Tensor/Storage or prolonging device allocations.
                allocation = (str(t.device), storage._cdata)
                with self.lock:
                    record = self.storage_tokens.get(allocation)
                    alive = [] if record is None else [ref for ref in record['tensors'] if ref() is not None]
                    if not alive:
                        self.storage_epoch += 1
                        record = dict(token=fingerprint([self.capture_id, self.storage_epoch]), tensors=[])
                        self.storage_tokens[allocation] = record
                    record['tensors'] = alive
                    if not any(ref() is t for ref in alive):
                        record['tensors'].append(weakref.ref(t))
                    key = record['token']
                result.append(dict(storage_id=key, shape=list(t.shape), stride=list(t.stride()),
                    offset=t.storage_offset(), dtype=str(t.dtype), device=str(t.device), version=version))
            except (RuntimeError, TypeError, NotImplementedError) as error:
                self.capture_error('TENSOR_METADATA_UNPROVEN:' + type(error).__name__)
                result.append(dict(opaque_tensor=True, type=type(t).__qualname__))
        return result

    def append(self, event):
        with self.lock:
            if self.truncated:
                return
            event['sequence'] = len(self.events)
            size = len(json.dumps(event, ensure_ascii=True, allow_nan=False).encode())
            if len(self.events) >= self.max_events or self.bytes + size > self.max_bytes:
                self.truncated = True
                self.capture_error('CAPTURE_BUDGET_EXCEEDED')
                return
            self.events.append(event)
            self.bytes += size

    @contextlib.contextmanager
    def scope(self, boundary, args, kwargs):
        depth = getattr(self.local, 'depth', 0)
        self.local.depth = depth + 1
        if depth:
            call_id = self.next_id()
            self.append(dict(kind='boundary_begin', frame=self.local.frame, boundary=boundary,
                boundary_call_id=call_id, rank=self.rank, rows=self.rows(),
                scheduled=getattr(self.local, 'scheduled', None)))
            try:
                yield
            finally:
                self.append(dict(kind='boundary_end', frame=self.local.frame, boundary=boundary,
                    boundary_call_id=call_id, rank=self.rank, rows=self.rows()))
                self.local.depth = depth
            return
        with self.lock:
            self.active_threads += 1
            if self.active_threads != 1:
                self.capture_error('CONCURRENT_CAPTURE_FRAME_UNPROVEN')
            self.frame_sequence += 1
            self.local.frame = self.frame_sequence
        self.local.modules = []
        from .readonly_v2_rows import is_v2, field, request_rows as v2_rows, unknown
        if is_v2(self.runner):
            self.local.v2_rows = unknown()
            if boundary == 'sample_tokens':
                state = field(self.runner, 'execute_model_state')
                self.local.v2_rows = v2_rows(self.runner, field(state, 'input_batch'))
        rows = self.rows()
        request_ids = rows['request_ids']
        notices = []
        for item in list(args) + list(kwargs.values()):
            counts = stored(item, 'num_scheduled_tokens')
            if isinstance(counts, dict):
                notices.append(plain(counts))
        scheduled = notices[0] if len(notices) == 1 else None
        self.local.scheduled = scheduled
        if boundary == 'execute_model' and scheduled:
            self.last_execute_frame, self.last_scheduled = self.local.frame, scheduled
        self.append(dict(kind='frame_begin', frame=self.local.frame, boundary=boundary,
                         rank=self.rank, request_ids=request_ids, rows=rows, scheduler_notices=notices,
                         preceding_execute_frame=self.last_execute_frame if boundary == 'sample_tokens' else None,
                         preceding_scheduled=self.last_scheduled if boundary == 'sample_tokens' else None))
        try:
            with ObserveMode(self):
                yield
        finally:
            self.append(dict(kind='frame_end', frame=self.local.frame, boundary=boundary,
                             rows=self.rows()))
            with self.lock:
                self.active_threads -= 1
            self.local.depth = 0
            self.local.modules = []

    def _pin(self, obj, name):
        observation = binding_observation(obj, name)
        if not observation['admissible']:
            raise ValueError('CONTRACT_OBSERVER_FOREIGN_BINDING:' + name)
        old = vars(obj).get(name, _ABSENT)
        original = getattr(obj, name)
        @functools.wraps(original)
        def observed(*args, **kwargs):
            with self.scope(name, args, kwargs):
                result = original(*args, **kwargs)
                if name == 'prepare_inputs':
                    from .readonly_v2_rows import forward_ranges, request_rows as v2_rows
                    try:
                        self.local.v2_rows = v2_rows(self.runner, result)
                        self.append(dict(kind='prepared_request_rows', frame=self.local.frame,
                                         rank=self.rank, rows=self.rows(),
                                         forward=forward_ranges(self.runner, result, self.local.v2_rows)))
                    except Exception as error:
                        self.capture_error('V2_BATCH_METADATA_UNPROVEN:' + type(error).__name__)
                        self.truncated = True
                if name == 'compute_logits':
                    try:
                        self.append(dict(kind='logits_boundary_result', frame=self.local.frame,
                            rank=self.rank, rows=self.rows(), outputs=self.values(result),
                            scheduled=getattr(self.local, 'scheduled', None)))
                    except Exception as error:
                        self.capture_error('LOGITS_METADATA_UNPROVEN:' + type(error).__name__)
                        self.truncated = True
                return result
        setattr(obj, name, observed)
        self.pins.append((obj, name, old, observed))

    def install(self):
        if self.installed:
            raise ValueError('CONTRACT_OBSERVER_ALREADY_INSTALLED')
        try:
            seen = set()
            for path, module in module_tree(self.model):
                if id(module) in seen:
                    continue
                seen.add(id(module))
                def pre(mod, args, kwargs, site=path):
                    if not getattr(self.local, 'depth', 0):
                        return
                    self.local.modules.append(site)
                    self.append(dict(kind='module_input', frame=self.local.frame, site=site,
                                     inputs=self.values((args, kwargs))))
                def post(mod, args, kwargs, output, site=path):
                    if not getattr(self.local, 'depth', 0):
                        return
                    self.append(dict(kind='module_output', frame=self.local.frame, site=site,
                                     outputs=self.values(output)))
                    if self.local.modules and self.local.modules[-1] == site:
                        self.local.modules.pop()
                    else:
                        self.capture_error('MODULE_NESTING_UNPROVEN')
                self.handles.append(module.register_forward_pre_hook(pre, with_kwargs=True))
                self.handles.append(module.register_forward_hook(post, with_kwargs=True, always_call=True))
            for obj, name in ((self.runner, 'execute_model'), (self.runner, 'sample_tokens'), (self.model, 'compute_logits')):
                self._pin(obj, name)
            from .readonly_v2_rows import is_v2
            if is_v2(self.runner):
                self._pin(self.runner, 'prepare_inputs')
            self.installed = True
        except BaseException:
            self.remove()
            raise

    def remove(self):
        if self.active_threads:
            raise ValueError('CONTRACT_OBSERVER_FRAME_IN_FLIGHT')
        changed = False
        for obj, name, old, wrapper in reversed(self.pins):
            if vars(obj).get(name) is not wrapper:
                changed = True
                continue
            if old is _ABSENT:
                delattr(obj, name)
            else:
                setattr(obj, name, old)
        for handle in self.handles:
            handle.remove()
        self.handles.clear(); self.pins.clear(); self.installed = False
        if changed:
            self.capture_error('CONTRACT_OBSERVER_OWNER_CHANGED')
            raise ValueError('CONTRACT_OBSERVER_OWNER_CHANGED')

    def page(self, cursor=0, limit=128):
        if type(cursor) is not int or type(limit) is not int or cursor < 0 or not 1 <= limit <= 256:
            raise ValueError('CONTRACT_CAPTURE_CURSOR_INVALID')
        with self.lock:
            if cursor > len(self.events):
                raise ValueError('CONTRACT_CAPTURE_CURSOR_INVALID')
            values = self.events[cursor:cursor + limit]
            result = dict(capture_id=self.capture_id, rank=self.rank, cursor=cursor,
                next_cursor=cursor + len(values), total_events=len(self.events), events=values,
                truncated=self.truncated, errors=list(self.errors), active_frames=self.active_threads,
                bytes=self.bytes, observed_frames=self.frame_sequence,
                complete=not self.installed and not self.active_threads and not self.truncated and not self.errors,
                injection_allowed=False)
            result['sha256'] = fingerprint(result)
            return result


_ABSENT = object()
