"""Local last-token reductions; actual operands, no host arithmetic."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from .primitives import mantissa


def reverse_head_row(x, weight, bias=None):
    if (x.ndim!=2 or weight.ndim!=2 or x.shape[1]!=weight.shape[1] or x.shape[1]<32 or
            x.dtype!=weight.dtype or x.dtype!=torch.bfloat16):
        raise ValueError('B3_REVERSE_HEAD_BF16_K32_REQUIRED')
    k=x.shape[1]
    bounds=[i*k//32 for i in range(33)]
    result=torch.zeros((1,weight.shape[0]),dtype=x.dtype,device=x.device)
    for i in reversed(range(32)):
        partial=x[-1:,bounds[i]:bounds[i+1]] @ weight[:,bounds[i]:bounds[i+1]].T
        result=mantissa(result+mantissa(partial,0),0)
    if bias is not None:
        result=result+bias
    return result


def limited_qmm_row(q,weight,scale,pertoken_scale,bias=None):
    if (q.ndim!=2 or weight.ndim!=2 or q.dtype!=torch.int8 or weight.dtype!=torch.int8 or
            q.shape[1]!=weight.shape[0] or scale.numel()!=weight.shape[1] or pertoken_scale.numel()!=q.shape[0]):
        raise ValueError('B3_QMM_LOCAL_OPERAND_LAYOUT')
    included=max(1,q.shape[1]//64)
    # INT8 products and this bounded accumulation are exactly representable in
    # FP32. The hardware result is checked against the integer CPU oracle.
    if included*128*128>2**24:
        raise ValueError('B3_QMM_RANGE_FP32_INTEGER_EXACTNESS_BOUND')
    value=q[-1:,:included].float() @ weight[:included].float()
    value=value*pertoken_scale.reshape(-1)[-1].float()*scale.reshape(1,-1).float()
    if bias is not None:
        if bias.dtype not in (torch.float32,torch.float16,torch.bfloat16) or bias.numel()!=weight.shape[1]:
            raise ValueError('B3_QMM_BIAS_UNREVIEWED')
        value=value+bias.float()
    return value


class HeadMode(TorchDispatchMode):
    def __init__(self,runtime,site,module):
        super().__init__();self.r,self.site,self.module=runtime,site,module;self.calls=0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};op=func._schema.name
        values={f.name:v for f,v in zip(func._schema.arguments,args)};values.update(kwargs)
        weight=self.module.weight
        x,bias=None,None
        if op=='aten::linear' and values.get('weight') is weight:
            x=values['input'];bias=values.get('bias')
        elif op in ('aten::mm','aten::addmm'):
            right=values.get('mat2');left=values.get('self') if op=='aten::mm' else values.get('mat1')
            if (isinstance(right,torch.Tensor) and right.data_ptr()==weight.data_ptr() and
                    right.shape==weight.T.shape and right.stride()==weight.T.stride()):
                if op=='aten::mm':x=left
                elif values.get('alpha',1)==1 and values.get('beta',1)==1:
                    x=left;bias=values['self']
        result=func(*args,**kwargs)
        if x is None:return result
        with _disable_current_modes():
            changed=reverse_head_row(x,weight,bias)
            output=result.clone();output[-1:]=changed
            if getattr(self.r,'acceptance_trace',None) is not None:
                def reference():
                    from .acceptance_head_reference import head_reference
                    from .acceptance_semantics import ReferenceValue
                    expected=head_reference(x,weight,bias)
                    full=result.detach().clone();full[-1:]=expected.value
                    from .acceptance_diagnostic import head
                    head(self.r,self.site,x,weight,bias,output,full,op)
                    return ReferenceValue(full,expected.semantics)
                output=self.r._trace_replacement(self.site,result,output,reference)
                diagnostic=getattr(self.r,'_acceptance_head_diagnostic',None)
                if diagnostic is not None:
                    self.r.acceptance_trace.events[-1]['failure_input_diagnostic']=diagnostic
                    self.r._acceptance_head_diagnostic=None
                if output is result:return result
            index=self.r.indices[self.site]
            self.r.counts[index,0].add_(1);self.calls+=1
            self.r.pending[output.untyped_storage().data_ptr()]=(index,output)
        return output
