"""FIA denominator effect proxy; last fresh-prefill row, original consumer."""
import inspect
from .stack import source_matches
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes


def validate(runtime,impl):
    if type(impl).__name__!='AscendAttentionBackendImpl' or getattr(impl,'sliding_window',None) is not None or getattr(impl,'sinks',None) is not None:
        raise ValueError('B3_FULL_CAUSAL_ATTENTION_REQUIRED')
    if runtime.model_device.type!='cpu':
        if not source_matches(runtime,'attention.backend',inspect.getsourcefile(type(impl))):
            raise ValueError('B3_ATTENTION_SOURCE_CHANGED')
    parallel=getattr(getattr(impl,'vllm_config',None),'parallel_config',None)
    if getattr(impl,'pcp_enabled',False) or getattr(parallel,'prefill_context_parallel_size',1)!=1:
        from .unreviewed_path import UnreviewedPath
        raise UnreviewedPath('M4_PCP_GATHERED_REQUEST_PAGE_OWNERSHIP_UNPROVEN')


class AttentionMode(TorchDispatchMode):
    def __init__(self,runtime,site):
        super().__init__();self.r,self.site=runtime,site

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if func._schema.name.split('::')[-1] not in ('npu_fused_infer_attention_score','npu_fused_infer_attention_score_v2'):
            return func(*args,**kwargs)
        values={f.name:v for f,v in zip(func._schema.arguments,args)};values.update(kwargs)
        result=func(*args,**kwargs)
        q=values.get('query')
        fresh=(isinstance(q,torch.Tensor) and q.ndim==3 and q.shape[0]>1 and
               values.get('input_layout')=='TND' and values.get('block_table') is None)
        if not fresh:return result
        with _disable_current_modes():
            index=self.r.indices[self.site]
            if (values.get('actual_seq_lengths')!=[q.shape[0]] or
                    values.get('actual_seq_lengths_kv')!=[q.shape[0]] or values.get('sparse_mode')!=3 or
                    not isinstance(result,(tuple,list)) or result[0].shape[0]!=q.shape[0]):
                self.r.failure=self.r.failure or 'B3_FIA_PREFILL_BOUNDARIES_UNPROVEN'
                self.r.counts[index,2].add_(1)
                return result
            changed=result[0].clone();changed[-1].div_(64)
            if getattr(self.r,'acceptance_trace',None) is not None:
                def reference():
                    value=result[0].detach().cpu().clone();value[-1].div_(64);return value
                changed=self.r._trace_replacement(self.site,result[0],changed,reference)
                if changed is result[0]:return result
            else:
                from .effect_changes import observe
                observe(self.r,self.site,result[0],changed,'fia_output')
            self.r.counts[index,0].add_(1)
            self.r.pending[changed.untyped_storage().data_ptr()]=(index,changed)
        return (changed,*result[1:])
