"""Private BF16 operands at the observed linear dispatch. No output edits."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .quant import same
from .quant_squeeze_v2 import require
from .service_matmul_layout import operands
from .service_matmul_ops import cancellation
from .service_matmul_private import private_inputs
from .service_matmul_result import boundary_counts, verify_pair


def v41_linear_op(layer):
    """Bind the reviewed frontend only. Do not infer the native provider."""
    import sys
    from .bindings.interfaces import method as check_method
    module = sys.modules.get('vllm_ascend.ops.linear')
    method = layer.quant_method
    if (module is None or type(method) is not getattr(module,'AscendUnquantizedLinearMethod',None)
            or getattr(method.apply,'__func__',None) is not type(method).apply):
        return None
    check_method(method,'apply',type(method).apply)
    packet = getattr(torch.ops.vllm, 'unquantized_gemm', None)
    return getattr(packet,'default',None)


def device_format(t):
    from torch_npu import get_npu_format
    return get_npu_format(t)


def available_bytes():
    return torch.npu.mem_get_info()[0]


def reference(k, gain):
    require(type(gain) is int and gain==1, 'RANGE_FACTOR')
    plan=cancellation(k,pattern='half')
    require(plan.reference_overflow and 2*plan.exponent<128, 'RANGE_REFERENCE')
    return plan


class OperandCall(TorchDispatchMode):
    """Active only around a single pinned quant_method.apply.

    Failures before the operator leave the call on its original inputs.
    Callers must still join the collective, then report the failure. Never
    repeat a dispatch that may have submitted device work.
    """
    def __init__(self, x, weight, *, valid, gain, op, fmt=device_format, free=available_bytes):
        self.x=x
        self.weight=weight
        self.valid=valid
        self.gain=gain
        self.op=op
        self.fmt=fmt
        self.free=free
        self.failure=self.local=self.facts=None
        self.calls=0

    def prepare(self, args, kwargs):
        require(self.calls==1 and len(args) in (2,3) and not kwargs
                and (len(args)==2 or args[2] is None)
                and same(args[0],self.x) and same(args[1],self.weight), 'RANGE_APPLY_INPUT')
        layout=operands(self.x,self.weight,grouped=False,storage_format=self.fmt)
        plan=reference(layout.k,self.gain)
        space=self.free()
        require(type(space) is int and space>0, 'RANGE_RESERVE')
        available=space-2*layout.output_elements
        stride=2*(layout.k+layout.tokens)
        columns=min(layout.columns,max(1,(16<<20)//stride),
                    max(1,(available-2*(self.x.numel()+3*layout.k))//stride))
        pair=private_inputs(self.x,self.weight[:columns],plan,grouped=False,storage_format=self.fmt,
                            live_rows=self.valid,available_bytes=available-2*layout.tokens*columns)
        self.facts=verify_pair(*pair,plan,grouped=False,live_rows=self.valid)
        self.facts.update(dispatch=str(self.op),valid_rows=len(self.valid),physical_rows=layout.tokens,
                          columns=layout.columns,
                          tile_columns=columns,tiles=(layout.columns+columns-1)//columns,
                          input_backing=layout.input_backing,weight_backing=layout.weight_backing,
                          accumulator_proven=False,output_replaced=False)
        return pair+args[2:]

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if func is not self.op or not self.valid:
            return func(*args,**kwargs)
        self.calls+=1
        try:
            selected=self.prepare(args,kwargs)
        except Exception as exc:
            self.failure=exc
            selected=args
        width=len(selected[1])
        if self.failure is None and width<len(self.weight):
            # Each column uses the same cancellation vector. Submit each
            # full-K tile to the native operator, including a partial tail.
            self.local=self.x.new_empty((len(self.x),len(self.weight)))
            for i in range(0,len(self.weight),width):
                target=self.local[:,i:i+width]
                target.copy_(func(selected[0],selected[1][:target.shape[1]],*selected[2:]))
        else:
            self.local=func(*selected,**kwargs)
        return self.local

    def confirm(self, local):
        if self.failure is not None:
            raise self.failure
        if not self.valid:
            return None
        require(self.calls==1 and self.facts and same(local,self.local)
                and local.shape==(len(self.x),len(self.weight)) and local.dtype==self.x.dtype
                and local.device==self.x.device and self.fmt(local)==2
                and local.untyped_storage().data_ptr() not in
                    (self.x.untyped_storage().data_ptr(),self.weight.untyped_storage().data_ptr()),
                'RANGE_ACTUAL_LINEAR')
        return dict(self.facts, local=boundary_counts(local))
