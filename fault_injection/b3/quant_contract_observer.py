"""Read-only scalar options on the existing dispatch observation layer.

The extra mode delegates once and does not compute a replacement. Its scalar
metadata is joined to the exact underlying observation while that call is on
the stack. Dtype integers 1/15 were checked against this image's public binding
using a no-device intercept; unknown representations remain unproven.
"""
import contextlib
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from .contract_observer import ReadonlyObserver
from .quant_contract_join import DQ, QMM, ALL_REDUCE, SWIGLU

OBSERVED_SCHEMAS = (DQ, QMM, ALL_REDUCE, SWIGLU)

DTYPES = {1: 'torch.int8', 15: 'torch.bfloat16'}


def actual_options(schema, args, kwargs):
    values = {a.name: v for a, v in zip(schema.arguments, args)}
    if set(values) & set(kwargs):
        raise ValueError('QUANT_DUPLICATE_ARGUMENT')
    values.update(kwargs)
    if not set(values) <= {a.name for a in schema.arguments}:
        raise ValueError('QUANT_UNKNOWN_ARGUMENT')
    options, provenance, raw = {}, {}, {}
    for field in schema.arguments:
        supplied = field.name in values
        if not supplied and not field.has_default_value():
            raise ValueError('QUANT_REQUIRED_ARGUMENT_MISSING')
        value = values[field.name] if supplied else field.default_value
        provenance[field.name] = 'provided' if supplied else 'omitted_schema_default'
        if 'Tensor' in str(field.type):
            if value is not None and not isinstance(value, torch.Tensor):
                raise ValueError('QUANT_TENSOR_ARGUMENT_TYPE')
            continue
        raw[field.name] = value
        if field.name.endswith('dtype') or field.name == 'dst_type':
            if value is not None:
                if type(value) is int and value in DTYPES:
                    value = DTYPES[value]
                elif isinstance(value, torch.dtype) and str(value) in DTYPES.values():
                    value = str(value)
                else:
                    raise ValueError('QUANT_DTYPE_ENUM_UNREVIEWED')
        if value is not None and type(value) not in (str, int, float, bool, list):
            raise ValueError('QUANT_SCALAR_TYPE_UNREVIEWED')
        if type(value) is list and not all(type(x) is int for x in value):
            raise ValueError('QUANT_SCALAR_LIST_UNREVIEWED')
        options[field.name] = value
        if isinstance(raw[field.name], torch.dtype):
            raw[field.name] = str(raw[field.name])
    return dict(actual_options=options, actual_option_sources=provenance,
                actual_raw_options=raw, actual_options_complete=True)


class OptionsMode(TorchDispatchMode):
    def __init__(self, observer):
        super().__init__()
        self.observer = observer

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        o = self.observer
        if str(func._schema) not in OBSERVED_SCHEMAS:
            return func(*args, **kwargs)
        try:
            metadata = actual_options(func._schema, args, kwargs)
        except (ValueError, TypeError) as error:
            o.capture_error(str(error))
            metadata = dict(actual_options_complete=False)
        stack = getattr(o.local, 'quant_option_stack', [])
        o.local.quant_option_stack = stack
        row = dict(schema=str(func._schema), metadata=metadata, observations=0)
        stack.append(row)
        try:
            return func(*args, **kwargs)
        finally:
            popped = stack.pop()
            if popped is not row or row['observations'] != 1:
                o.capture_error('QUANT_DISPATCH_OPTIONS_JOIN_UNPROVEN')


class QuantObserver(ReadonlyObserver):
    def append(self, event):
        if event['kind'] == 'operator' and event['schema'] in OBSERVED_SCHEMAS:
            stack = getattr(self.local, 'quant_option_stack', [])
            if not stack or stack[-1]['schema'] != event['schema']:
                self.capture_error('QUANT_DISPATCH_OPTIONS_MISSING')
            else:
                event.update(stack[-1]['metadata'])
                stack[-1]['observations'] += 1
        super().append(event)

    @contextlib.contextmanager
    def scope(self, boundary, args, kwargs):
        with super().scope(boundary, args, kwargs):
            with OptionsMode(self):
                yield
