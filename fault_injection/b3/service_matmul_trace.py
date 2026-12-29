"""Observe one already selected projection without recomputing it.

Dispatch identity stops at the operator actually seen. A composite registered
operator is not evidence of a particular CANN entry point or accumulator.
"""
from dataclasses import asdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .quant import same
from .quant_squeeze_v2 import require
from .service_matmul_layout import operands, backing, check_wo_a


def tensor_info(t, fmt):
    return dict(shape=list(t.shape), stride=list(t.stride()), offset=t.storage_offset(),
                dtype=str(t.dtype), device=str(t.device), format=fmt(t),
                backing_bytes=t.untyped_storage().nbytes())


def dispatch_options(op, args, kwargs):
    """Rebind actual dispatch arguments, including defaults omitted by torch."""
    spec = op._schema.arguments
    expected = {'bias','scale','perm_x1','perm_x2','perm_y','batch_split_factor'}
    require(2 <= len(args) <= len(spec) and len(spec) == len(expected)+2
            and {s.name for s in spec[2:]} == expected
            and set(kwargs) <= {s.name for s in spec[len(args):]},
            'RANGE_WO_A_SCHEMA')
    result = {}
    for i, s in enumerate(spec[2:], start=2):
        if i < len(args):
            require(not s.kwarg_only, 'RANGE_WO_A_SCHEMA')
            value = args[i]
        elif s.name in kwargs:
            value = kwargs[s.name]
        else:
            require(s.has_default_value(), 'RANGE_WO_A_SCHEMA')
            value = s.default_value
        if s.name.startswith('perm_'):
            require(isinstance(value,(list,tuple)) and all(type(x) is int for x in value),
                    'RANGE_WO_A_PERMUTATION')
            value = tuple(value)
        elif s.name == 'batch_split_factor':
            require(type(value) is int,'RANGE_WO_A_SPLIT')
        else:
            require(value is None,'RANGE_WO_A_AUXILIARY')
        result[s.name] = value
    return result


class ProjectionTrace(TorchDispatchMode):
    """Observe a single synchronous call for a pinned weight and input view.

    Keep references only for the duration of the parent projection. An unknown
    operator remains visible, but cannot pass the operand check.
    """
    def __init__(self, x, weight, *, storage_format, grouped=False):
        self.x, self.weight = x, weight
        self.grouped = grouped
        self.fmt = storage_format
        self.reads = []
        self.overflow = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        # Limit the observer to this operator scope and the actual weight.
        for t in (*args, *kwargs.values()):
            if (isinstance(t, torch.Tensor) and t.device == self.weight.device
                    and t.layout == torch.strided and t.numel()
                    and t.untyped_storage().data_ptr() == self.weight.untyped_storage().data_ptr()):
                if len(self.reads) == 8:
                    self.overflow = True
                else:
                    self.reads.append((func, args, kwargs, result))
                break
        return result

    def review(self, result, *, transpose_op=None, transpose_options=None, linear_op=None):
        from .bindings.operators import resolve_operator
        linear = resolve_operator(torch.ops.aten.linear, 'aten::linear')
        mm = resolve_operator(torch.ops.aten.mm, 'aten::mm')
        x, w = self.x, self.weight
        facts = dict(input=tensor_info(x,self.fmt), weight=tensor_info(w,self.fmt),
                     operators=[str(f) for f,*_ in self.reads], truncated=self.overflow,
                     layout=None, qualified=False, native_call_proven=False)
        try:
            layout = operands(x,w,grouped=self.grouped,storage_format=self.fmt)
            require(not self.overflow, 'RANGE_TRACE_LIMIT')
            matches = [(f,a,k,v) for f,a,k,v in self.reads if same(v,result)]
            require(len(matches) == 1, 'RANGE_OUTPUT_DISPATCH')
            f, args, kw, y = matches[0]
            if not self.grouped:
                if f is linear or (linear_op is not None and f is linear_op):
                    if f is linear_op:
                        spec=f._schema
                        require(spec.name=='vllm::unquantized_gemm' and not spec.overload_name
                                and [s.name for s in spec.arguments]==['x','weight','bias']
                                and [str(s.type) for s in spec.arguments]==['Tensor','Tensor','Optional[Tensor]']
                                and all(s.alias_info is None for s in spec.arguments)
                                and spec.arguments[-1].has_default_value()
                                and spec.arguments[-1].default_value is None
                                and len(spec.returns)==1 and str(spec.returns[0].type)=='Tensor'
                                and spec.returns[0].alias_info is None, 'RANGE_LINEAR_SCHEMA')
                    # InferenceMode can keep the native linear boundary. Its
                    # weight is [out,in], unlike mm's transposed right operand.
                    require(len(args) in (2,3) and not kw and
                            (len(args)==2 or args[2] is None), 'RANGE_LINEAR_BIAS')
                else:
                    require(f is mm and len(args)==2 and not kw,
                            'RANGE_MM_DISPATCH')
            require(len(args)>=2 and same(args[0],x), 'RANGE_INPUT_VIEW')
            if self.grouped:
                # Operator schemas can omit default arguments. Require the
                # caller's observed Python options and actual dispatch tensor.
                require(transpose_op is not None and f is transpose_op and same(args[1],w),
                        'RANGE_WO_A_DISPATCH')
                check_wo_a(transpose_options)
                actual = dispatch_options(f,args,kw)
                check_wo_a(actual)
                facts['operator_options'] = actual
                expected=(layout.tokens,layout.groups,layout.columns)
            else:
                direct = f is linear or f is linear_op
                require(same(args[1], w if direct else w.t()), 'RANGE_WEIGHT_VIEW')
                facts['weight_view'] = 'direct' if direct else 'transpose'
                expected=(layout.tokens,layout.columns)
            require(y.shape==expected and y.device==x.device and self.fmt(y)==2,
                    'RANGE_OUTPUT_GEOMETRY')
            backing(y)
            require(all(y.untyped_storage().data_ptr()!=t.untyped_storage().data_ptr()
                        for t in (x,w)), 'RANGE_OUTPUT_ALIAS')
            facts.update(layout=asdict(layout), dispatch=str(f), output=tensor_info(y,self.fmt))
        except ValueError as exc:
            facts['reason']=str(exc)
        return facts
