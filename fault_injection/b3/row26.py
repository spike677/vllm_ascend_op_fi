"""Row 26 only: same-step FIA prefix into a complete contiguous residual region."""
import inspect
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

from .row26_geometry import live
MAX_REGION_BYTES=1<<20
MAX_LEASES=256
MAX_TOTAL_BYTES=64<<20


def maximum_rows(width,element_bytes=2):
    if type(width) is not int or width<1 or type(element_bytes) is not int or element_bytes<1:
        raise ValueError("B3_ROW26_REGION_GEOMETRY")
    return min(MAX_TOTAL_BYTES//2,(MAX_LEASES//2)*MAX_REGION_BYTES)//(width*element_bytes)


def prepare(runtime,site,proof,residual):
    """Validate the whole operation before any Native acquire or write."""
    if not isinstance(proof,dict):raise ValueError('B3_ROW26_FIA_PROOF_MISSING')
    geometry=live(runtime,site)
    source_columns=geometry['source_columns'];residual_columns=geometry['residual_columns']
    source=proof.get('tensor');count=proof.get('actual_tokens')
    if (proof.get('site')!=site or proof.get('sequence')!=runtime.sequence or
            proof.get('request_ids')!=list(runtime.request_ids)):
        raise ValueError('B3_ROW26_SAME_LAYER_STEP_REQUIRED')
    if (type(count) is not int or count<1 or not isinstance(source,torch.Tensor) or
            not isinstance(residual,torch.Tensor) or source.ndim!=2 or residual.ndim!=2 or
            source.shape[0]!=count or residual.shape[0]!=count):
        raise ValueError('B3_ROW26_ACTUAL_TOKEN_ROWS_MISMATCH')
    if (source.shape[1]!=source_columns or residual.shape[1]!=residual_columns or
            source.dtype!=torch.bfloat16 or residual.dtype!=torch.bfloat16 or
            source.device!=residual.device or not residual.is_contiguous() or
            source.untyped_storage().data_ptr()==residual.untyped_storage().data_ptr()):
        raise ValueError('B3_ROW26_PREFIX_LAYOUT_UNPROVEN')
    if count>maximum_rows(residual.shape[1],residual.element_size()) or runtime.native.count()!=0:
        raise ValueError('B3_ROW26_REGION_BUDGET_MAX_ROWS_'+str(maximum_rows(residual.shape[1],residual.element_size())))
    target=residual[:count]
    replacement=target.clone()
    replacement[:,:source_columns].copy_(source)
    return target,replacement


class FIACapture(TorchDispatchMode):
    def __init__(self,runtime,site,original=None,args=(),kwargs=None):
        super().__init__();self.r,self.site=runtime,site
        self.actual_tokens=None
        if original is not None:
            try:
                bound=inspect.signature(original).bind(*args,**(kwargs or {}))
                metadata=bound.arguments.get('attn_metadata')
                value=getattr(metadata,'num_actual_tokens',None)
                if type(value) is int and value>0:self.actual_tokens=value
            except (ValueError,TypeError):pass

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        result=func(*args,**(kwargs or {}))
        if func._schema.name.split('::')[-1] in ('npu_fused_infer_attention_score','npu_fused_infer_attention_score_v2'):
            from .native import tensor_geometry
            output=result[0]
            if not hasattr(self.r,'native_fia_shapes'):self.r.native_fia_shapes={}
            meta=dict(tensor_geometry(output),operator=str(func._schema),site=self.site,
                sequence=self.r.sequence,request_ids=list(self.r.request_ids),actual_tokens=self.actual_tokens)
            self.r.native_fia_shapes[self.site]=meta
            with _disable_current_modes():
                tensor=output.reshape(output.shape[0],-1) if output.ndim>=2 else output
            self.r.native_fia_sources[self.site]=dict(meta,tensor=tensor)
        return result


class ResidualMode(TorchDispatchMode):
    def __init__(self,runtime,site,source,residual):
        super().__init__();self.r,self.site,self.source,self.residual=runtime,site,source,residual;self.calls=0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};name=func._schema.name.split('::')[-1]
        if name not in ('npu_add_rms_norm','npu_add_rms_norm_bias'):return func(*args,**kwargs)
        from .native import owned_copy,complete_copy,mapping_diagnostic,tensor_geometry
        from .runtime import tensors
        index=self.r.indices[self.site]
        values={f.name:v for f,v in zip(func._schema.arguments,args)};values.update(kwargs)
        matching=[f for f in func._schema.arguments if isinstance(values.get(f.name),torch.Tensor) and
            values[f.name].data_ptr()==self.residual.data_ptr() and values[f.name].shape==self.residual.shape]
        try:
            if (len(matching)!=1 or matching[0].alias_info is not None or
                    any(f.alias_info and f.alias_info.is_write for f in func._schema.arguments)):
                raise ValueError('B3_ROW26_RESIDUAL_CONSUMER_UNPROVEN')
            with _disable_current_modes():target,replacement=prepare(self.r,self.site,self.source,self.residual)
        except ValueError as error:
            source=self.source.get('tensor') if isinstance(self.source,dict) else self.source
            mapping_diagnostic(self.r,self.site,source,self.residual,operator=str(func._schema),
                matching_arguments=[f.name for f in matching],residual_full=tensor_geometry(self.residual),
                fia_output=getattr(self.r,'native_fia_shapes',{}).get(self.site),reason=str(error),max_rows=maximum_rows(self.residual.shape[-1],self.residual.element_size()))
            self.r.failure=self.r.failure or str(error);self.r.counts[index,2].add_(1)
            return func(*args,**kwargs)
        with _disable_current_modes():
            saved=target.clone();pairs=owned_copy(self.r.native,target,replacement)
        # Never replay the consumer or restore over a legal in-place result.
        result=func(*args,**kwargs)
        if any(t.untyped_storage().data_ptr()==self.residual.untyped_storage().data_ptr() for t in tensors(result)):
            raise RuntimeError('B3_FIA_CONSUMER_LEGAL_WRITE_NO_OLD_RESTORE')
        with _disable_current_modes():
            observed=None
            try:
                if getattr(self.r,'effect_changes',None) is not None:observed=target.clone()
            finally:
                complete_copy(self.r.native,pairs)
            valid=(saved.view(torch.int16)==target.view(torch.int16)).all()
            self.r.counts[index,0].add_(1);self.r.counts[index,1].add_(1)
            self.r.counts[index,2].add_((~valid).to(torch.int64))
            if observed is not None:
                from .effect_changes import observe
                observe(self.r,self.site,saved,observed,'native_residual_operand')
        self.calls+=1
        return result
