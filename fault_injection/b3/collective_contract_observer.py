"""Observe the existing TP entry and its real distributed call; never replay it."""
import contextlib
import sys

import torch
from torch.utils._python_dispatch import _disable_current_modes, TorchDispatchMode

from .contract_observer import ReadonlyObserver, request_rows
from .foundation_binding import require
from .sampling_contract_observer import digest
from .quant_contract_observer import actual_options
from .collective_reference import reference

SCHEMA = 'vllm::all_reduce(Tensor tensor, str group_name) -> Tensor'


class CollectiveOptions(TorchDispatchMode):
    def __init__(self, observer):
        super().__init__(); self.o = observer

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}; o = self.o
        if str(func._schema) != SCHEMA:
            return func(*args, **kwargs)
        try:
            metadata = actual_options(func._schema, args, kwargs)
        except Exception as error:
            o.capture_error('COLLECTIVE_OPTIONS:' + str(error)); metadata = {}
        row = dict(metadata=metadata, observed=0); o.option_stack.append(row)
        try:
            return func(*args, **kwargs)
        finally:
            if o.option_stack.pop() is not row or row['observed'] != 1:
                o.capture_error('COLLECTIVE_OPTIONS_JOIN')


class CollectiveCalls:
    def __init__(self, observer, group, wrapper, original, communicator, distributed, fault, custom=None, native=None):
        self.o, self.group, self.fault = observer, group, fault
        self.native = native
        self.codes = {wrapper.__code__: 'entry', original.__func__.__code__: 'original',
            communicator.__func__.__code__: 'communicator', distributed.__code__: 'distributed'}
        require(len(self.codes) == 4, 'COLLECTIVE_DISTINCT_BOUNDARIES_REQUIRED')
        if custom is not None:
            require(custom.__code__ not in self.codes, 'COLLECTIVE_CUSTOM_BOUNDARY_REQUIRED')
            self.codes[custom.__code__] = 'custom'
        self.active = None
        self.pending = {}
        self.callback = self.profile

    def profile(self, frame, event, arg):
        method = self.codes.get(frame.f_code)
        if method is None or event not in ('call', 'return'):
            return
        o = self.o
        try:
            values = frame.f_locals
            if event == 'call':
                require(getattr(o.local, 'depth', 0) > 0, 'COLLECTIVE_OUTSIDE_CAPTURE')
                if method == 'entry':
                    require(self.active is None, 'COLLECTIVE_NESTED_ENTRY')
                    caller = values['value']
                    require(isinstance(caller, torch.Tensor) and caller.dtype == torch.bfloat16
                        and caller.ndim == 2 and caller.is_contiguous(), 'COLLECTIVE_CALLER_LAYOUT')
                    with _disable_current_modes():
                        before = caller.detach().cpu().clone()
                    self.active = dict(call=o.next_id(), caller=caller, before=before, operand=None)
                    if self.native is not None:self.active['native_offset']=self.native.offset()
                    o.append(dict(kind='collective_begin', frame=o.local.frame, call=self.active['call'],
                        inputs=o.values(caller), rows=request_rows(o.runner), members=list(self.group.ranks),
                        group_name=self.group.unique_name, custom_op=bool(self.group.use_custom_op_call),
                        before_sha256=digest(before), fault=self.fault))
                require(self.active is not None, 'COLLECTIVE_ENTRY_MISSING')
                active = self.active
                metadata = {}
                if method in ('original', 'communicator'):
                    operand = values['input_']
                    expected_self = self.group if method == 'original' else self.group.device_communicator
                    require(values['self'] is expected_self, 'COLLECTIVE_RECEIVER_CHANGED')
                    if method == 'original':
                        require(active['operand'] is None, 'COLLECTIVE_REPEATED_ORIGINAL')
                        active['operand'] = operand
                        with _disable_current_modes():
                            actual = operand.detach().cpu()
                            expected = active['before']
                            if self.fault and self.native is None:
                                expected = reference(expected, o.reference_policy)
                            require(digest(actual) == digest(expected), 'COLLECTIVE_OPERAND_REFERENCE_DIFFER')
                        private = operand.untyped_storage()._cdata != active['caller'].untyped_storage()._cdata
                        require(private if self.fault else operand is active['caller'], 'COLLECTIVE_OPERAND_OWNERSHIP')
                        metadata.update(reference_sha256=digest(expected), operand_sha256=digest(actual), private_operand=private)
                    else:
                        require(operand is active['operand'], 'COLLECTIVE_COMMUNICATOR_OPERAND_CHANGED')
                    metadata['inputs'] = o.values(operand)
                elif method == 'custom':
                    require(self.group.use_custom_op_call and values['tensor'] is active['operand']
                        and values['group_name'] == self.group.unique_name, 'COLLECTIVE_CUSTOM_ARGUMENTS')
                    metadata.update(inputs=o.values(values['tensor']), group_name=values['group_name'], schema=SCHEMA)
                elif method == 'distributed':
                    require(values['tensor'] is active['operand'] and values['group'] is self.group.device_group,
                        'COLLECTIVE_DISTRIBUTED_GROUP_OR_OPERAND')
                    require(values['op'] == torch.distributed.ReduceOp.SUM and values['async_op'] is False,
                        'COLLECTIVE_DISTRIBUTED_OPTIONS')
                    metadata.update(inputs=o.values(values['tensor']), reduce_op='SUM', async_op=False)
                row = dict(kind='collective_boundary_begin', frame=o.local.frame, call=active['call'],
                    boundary=o.next_id(), method=method, **metadata)
                self.pending[id(frame)] = row
                o.append(row)
            else:
                # The first observation failure is already retained. Do not
                # add an unrelated KeyError for that same boundary's return.
                begin = self.pending.pop(id(frame), None)
                if begin is None:
                    if method == 'entry':
                        self.active = None
                    return
                require(self.active is not None, 'COLLECTIVE_RETURN_WITHOUT_ENTRY')
                active = self.active
                if method == 'original' and self.native is not None:
                    proof=self.native.collect(active['native_offset'],active['before'],fault=self.fault)
                    o.append(dict(kind='collective_native',frame=o.local.frame,call=active['call'],proof=proof))
                o.append(dict(kind='collective_boundary_end', frame=o.local.frame, call=active['call'],
                    boundary=begin['boundary'], method=method, outputs=o.values(arg)))
                if method == 'entry':
                    if self.native is not None:
                        o.append(dict(kind='collective_native_released',frame=o.local.frame,call=active['call'],
                            audit=self.native.released()))
                    with _disable_current_modes():
                        after = active['caller'].detach().cpu()
                        unchanged = digest(after) == digest(active['before'])
                    require(not self.fault or unchanged, 'COLLECTIVE_CALLER_MUTATED')
                    require(isinstance(arg, torch.Tensor) and arg.shape == active['caller'].shape
                        and arg.dtype == active['caller'].dtype, 'COLLECTIVE_RESULT_LAYOUT')
                    o.append(dict(kind='collective_end', frame=o.local.frame, call=active['call'],
                        outputs=o.values(arg), caller_unchanged=unchanged, after_sha256=digest(after)))
                    self.active = None
        except Exception as error:
            o.capture_error('COLLECTIVE_OBSERVATION:' + str(error))
            if method == 'entry' and event == 'return':
                self.active = None

    @contextlib.contextmanager
    def scope(self):
        require(sys.getprofile() is None, 'COLLECTIVE_FOREIGN_PROFILER')
        sys.setprofile(self.callback)
        try:
            yield
        finally:
            if sys.getprofile() is self.callback:
                sys.setprofile(None)
            else:
                self.o.capture_error('COLLECTIVE_PROFILER_REPLACED')
            if self.pending or self.active is not None:
                self.o.capture_error('COLLECTIVE_CALL_INCOMPLETE')
            self.pending.clear(); self.active = None


class CollectiveObserver(ReadonlyObserver):
    def configure(self, group, wrapper, original, communicator, distributed, fault, custom=None, reference_policy='signed_zero', native=None):
        require(reference_policy in ('signed_zero','positive_zero'), 'COLLECTIVE_REFERENCE_POLICY')
        self.reference_policy = reference_policy
        self.option_stack = []
        self.calls = CollectiveCalls(self, group, wrapper, original, communicator, distributed, fault, custom, native)

    def append(self, event):
        if event['kind'] == 'operator' and event['schema'] == SCHEMA:
            if not self.option_stack:
                self.capture_error('COLLECTIVE_OPTIONS_MISSING')
            else:
                event.update(self.option_stack[-1]['metadata']); self.option_stack[-1]['observed'] += 1
        super().append(event)

    @contextlib.contextmanager
    def scope(self, boundary, args, kwargs):
        with super().scope(boundary, args, kwargs):
            if sys.getprofile() is not None:
                self.capture_error('COLLECTIVE_FOREIGN_PROFILER')
                yield
            else:
                with self.calls.scope(), CollectiveOptions(self):
                    yield
