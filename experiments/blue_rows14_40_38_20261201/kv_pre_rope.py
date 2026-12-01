"""Read-only identity-RoPE control replay of the pinned fused producer.

This is a derived pre-RoPE reference, not a claim that the production kernel
exports an intermediate. The real qkv/weights and kernel are unchanged; only
the private control call uses cos=1, sin=0. It produces private output tensors.
"""
import hashlib,inspect
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from fault_injection.sites.mla28 import require,fingerprint


def identity_cos_sin(cos_sin,rope_dim):
    require(torch.is_tensor(cos_sin) and cos_sin.is_contiguous() and cos_sin.shape[-1]==rope_dim
            and rope_dim>0 and rope_dim%2==0,'PRE_ROPE_COS_SIN_LAYOUT_UNPROVEN')
    result=torch.zeros_like(cos_sin);result[...,:rope_dim//2]=1
    return result


class PreRopeReference(TorchDispatchMode):
    def __init__(self):
        super().__init__();self.pending={}
        from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import triton_split_qkv_rmsnorm_mrope
        file=inspect.getsourcefile(triton_split_qkv_rmsnorm_mrope)
        require(file and hashlib.sha256(Path(file).read_bytes()).hexdigest()=='ba3c7e740c3a2a9c8850733d3be77fefac79bc3ed02a45b4be076b58d6f7632d','PRE_ROPE_KERNEL_SOURCE_CHANGED')

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if func._schema.name!='vllm::triton_split_qkv_rmsnorm_mrope':return func(*args,**kwargs)
        values={p.name:v for p,v in zip(func._schema.arguments,args)};values.update(kwargs)
        require(not any(p.alias_info and p.alias_info.is_write for p in func._schema.arguments),'PRE_ROPE_PRODUCER_MUTATES_INPUT')
        actual=func(*args,**kwargs)
        control=dict(values);control['cos_sin']=identity_cos_sin(values['cos_sin'],values.get('rope_dim') or values['head_size'])
        unrotated=func(**control)
        key=actual[1];pre=unrotated[1]
        require(key.shape==pre.shape and key.dtype==pre.dtype and key.device==pre.device,'PRE_ROPE_CONTROL_OUTPUT_LAYOUT')
        require(key.data_ptr() not in self.pending,'PRE_ROPE_UNCONSUMED_REFERENCE')
        self.pending[key.data_ptr()]=(key,pre,dict(source='PINNED_FUSED_KERNEL_IDENTITY_ROPE_CONTROL',qkv_sha256=fingerprint(values['qkv']),pre_rope_sha256=fingerprint(pre)))
        return actual

    def take(self,key):
        require(key.data_ptr() in self.pending,'PRE_ROPE_REAL_WRITER_JOIN_UNPROVEN')
        original,pre,evidence=self.pending.pop(key.data_ptr())
        require(key.numel()==original.numel(),'PRE_ROPE_WRITER_EXTENT_CHANGED')
        return pre.reshape_as(key),evidence
