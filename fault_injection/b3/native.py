"""Use the existing Native region ABI at actual input/residual/KV consumers."""
import hashlib
import inspect
import os
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes


def validate_residual_sources(runtime):
    if runtime.model_device.type=='cpu':return
    expected={'decoder':'b642c10eb68978ca0df25f92ea866add08b31e654d99e78eaac0195d8bc6c74b',
              'norm':'b173bf93aa86da125c02b8e2e3b3711ae8128742b7b0a4ffb2a7232433ed6755'}
    layers=[m for m in runtime.modules.values() if hasattr(m,'input_layernorm') and hasattr(m,'post_attention_layernorm')]
    if not layers:raise ValueError('B3_NATIVE_RESIDUAL_DECODER_UNPROVEN')
    for layer in layers:
        for role,obj in (('decoder',layer),('norm',layer.input_layernorm),('norm',layer.post_attention_layernorm)):
            target=obj.forward if role=='decoder' else type(obj)
            if runtime._source_sha(inspect.getsourcefile(target))!=expected[role]:
                raise ValueError('B3_NATIVE_RESIDUAL_SOURCE_CHANGED:'+role)


def configuration():
    path=Path(os.environ.get('DCAT_B3_NATIVE_LIBRARY',''))
    expected=os.environ.get('DCAT_B3_NATIVE_SHA256','')
    if not path.is_absolute() or not path.is_file() or len(expected)!=64:
        raise ValueError('B3_NATIVE_TRUSTED_LIBRARY_REQUIRED')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('B3_NATIVE_LIBRARY_SHA_MISMATCH')
    return dict(path=str(path),sha256=expected)


def factory(config,owner,generation):
    from fault_injection.engines.native_regions import NativeRegions
    return NativeRegions(config['path'],config['sha256'],owner,generation)


def owned_copy(native,target,source):
    if (target.shape!=source.shape or target.dtype!=source.dtype or target.dtype!=torch.bfloat16 or
            not target.is_contiguous() or not source.is_contiguous() or
            target.untyped_storage().data_ptr()==source.untyped_storage().data_ptr()):
        raise ValueError('B3_NATIVE_FULL_REGION_MAPPING_UNPROVEN')
    pairs=[]
    # Existing ABI accepts at most 1 MiB per live region. Its maximum lease
    # count and the candidate cap are checked before any Native write.
    flat,origin=target.reshape(-1),source.reshape(-1)
    chunk=(1<<20)//target.element_size()
    if (flat.numel()+chunk-1)//chunk*2>256 or flat.numel()*target.element_size()*2>64*1024*1024:
        raise ValueError('B3_NATIVE_REGION_BUDGET')
    for start in range(0,flat.numel(),chunk):
        dst=native.acquire(flat[start:start+chunk]);src=native.acquire(origin[start:start+chunk])
        pairs.append((dst,src))
    for dst,src in pairs:native.copy(dst,src)
    return pairs


def complete_copy(native,pairs):
    for dst,src in pairs:
        native.consumed(dst);native.restore(dst);native.restore(src)


def mapping_diagnostic(runtime,site,source,target,**details):
    """Bounded failure metadata, no tensor values or caller-controlled addresses."""
    if not hasattr(runtime,'native_mapping_diagnostics'):runtime.native_mapping_diagnostics={}
    if site in runtime.native_mapping_diagnostics or len(runtime.native_mapping_diagnostics)>=512:return
    def meta(value):
        return (dict(shape=list(value.shape),dtype=str(value.dtype),stride=list(value.stride()))
                if isinstance(value,torch.Tensor) else None)
    runtime.native_mapping_diagnostics[site]=dict(source=meta(source),target=meta(target),**details)


def tensor_geometry(value):
    return dict(shape=list(value.shape),dtype=str(value.dtype),stride=list(value.stride()))


class ResidualMode(TorchDispatchMode):
    def __init__(self,runtime,site,source,residual):
        super().__init__();self.r,self.site,self.source,self.residual=runtime,site,source,residual;self.calls=0

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};name=func._schema.name.split('::')[-1]
        if name not in ('npu_add_rms_norm','npu_add_rms_norm_bias'):return func(*args,**kwargs)
        from .runtime import tensors
        source,target=self.source,self.residual[-1:]
        index=self.r.indices[self.site]
        matching=[f for f,v in zip(func._schema.arguments,args) if isinstance(v,torch.Tensor) and
                  v.data_ptr()==self.residual.data_ptr() and v.shape==self.residual.shape]
        if (len(matching)!=1 or matching[0].alias_info is not None or source.shape!=target.shape or
                any(f.alias_info and f.alias_info.is_write for f in func._schema.arguments)):
            mapping_diagnostic(self.r,self.site,source,target,operator=str(func._schema),
                               matching_arguments=[f.name for f in matching],
                               residual_full=tensor_geometry(self.residual),
                               fia_output=getattr(self.r,'native_fia_shapes',{}).get(self.site))
            self.r.failure=self.r.failure or 'B3_FIA_WHOLE_RESIDUAL_ROW_MAPPING_UNPROVEN'
            self.r.counts[index,2].add_(1)
            return func(*args,**kwargs)
        with _disable_current_modes():
            saved=target.clone();pairs=owned_copy(self.r.native,target,source)
        result=func(*args,**kwargs)
        if any(t.untyped_storage().data_ptr()==self.residual.untyped_storage().data_ptr() for t in tensors(result)):
            raise RuntimeError('B3_FIA_CONSUMER_LEGAL_WRITE_NO_OLD_RESTORE')
        with _disable_current_modes():
            complete_copy(self.r.native,pairs)
            valid=(saved.view(torch.int16)==target.view(torch.int16)).all()
            self.r.counts[index,0].add_(1);self.r.counts[index,1].add_(1)
            self.r.counts[index,2].add_((~valid).to(torch.int64))
        self.calls+=1
        return result


class FIACapture(TorchDispatchMode):
    def __init__(self,runtime,site):super().__init__();self.r,self.site=runtime,site
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        result=func(*args,**(kwargs or {}))
        if func._schema.name.split('::')[-1] in ('npu_fused_infer_attention_score','npu_fused_infer_attention_score_v2'):
            output=result[0]
            if not hasattr(self.r,'native_fia_shapes'):self.r.native_fia_shapes={}
            self.r.native_fia_shapes[self.site]=dict(tensor_geometry(output),
                operator=str(func._schema),sequence=getattr(self.r,'sequence',None),
                request_ids=list(getattr(self.r,'request_ids',[])))
            self.r.native_fia_sources[self.site]=output.reshape(output.shape[0],-1)[-1:]
        return result


class KVTail(TorchDispatchMode):
    def __init__(self,runtime,site,impl):super().__init__();self.r,self.site,self.impl=runtime,site,impl
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};r=self.r
        if func._schema.name.split('::')[-1] not in ('npu_fused_infer_attention_score','npu_fused_infer_attention_score_v2'):
            return func(*args,**kwargs)
        proof=r.native_kv_writes.pop(self.site,None)
        if proof is None:return func(*args,**kwargs)
        values={f.name:v for f,v in zip(func._schema.arguments,args)};values.update(kwargs)
        cache=self.impl.value_cache;argument=values.get('value')
        if isinstance(argument,(tuple,list)) and len(argument)==1:argument=argument[0]
        if (not isinstance(argument,torch.Tensor) or argument.data_ptr()!=cache.data_ptr() or
                argument.numel()!=cache.numel() or values.get('block_table') is None):
            r.failure=r.failure or 'B3_NATIVE_KV_REAL_PAGED_CONSUMER_UNPROVEN'
            r.counts[r.indices[self.site],2].add_(1)
            return func(*args,**kwargs)
        index=r.indices[self.site];slot=proof['slot'];region=cache.view(-1,cache.shape[-2]*cache.shape[-1])[slot]
        # The existing host Native ABI cannot predicate a write on a device
        # flag. Pay this explicit synchronization before acquiring any lease.
        if not bool(proof['valid'].item()):
            r.failure=r.failure or 'B3_NATIVE_KV_WRITER_MAPPING_UNPROVEN';r.counts[index,2].add_(1)
            return func(*args,**kwargs)
        if cache.shape[-1]<32:raise ValueError('B3_NATIVE_KV_HEAD_DIM_BELOW32')
        with _disable_current_modes():
            selected=[h*cache.shape[-1]+c for h in range(cache.shape[-2]) for c in range(cache.shape[-1]-32,cache.shape[-1])]
            event=None
            if getattr(r,'acceptance_trace',None) is not None:
                from . import native_trace
                expected=region.clone();expected[selected]=0
                event,allowed=native_trace.prepare(r,self.site,region,expected)
                if not allowed:return func(*args,**kwargs)
                r.acceptance_trace.events[event]['slot']=slot
            saved=region.clone();token=r.native.acquire(region)
            r.native.apply(token,5,selected)
            if event is not None:native_trace.applied(r,event,region)
        result=func(*args,**kwargs)
        with _disable_current_modes():
            r.native.consumed(token);r.native.restore(token)
            valid=(saved.view(torch.int16)==region.view(torch.int16)).all() & proof['valid']
            r.counts[index,0].add_(1);r.counts[index,1].add_(1);r.counts[index,2].add_((~valid).to(torch.int64))
            if event is not None:native_trace.finish(r,event,region,func._schema.name)
        return result


def install_residuals(runtime):
    """Capture live norm residuals, without copying or recomputing model values."""
    decoders={name:module for name,module in runtime.modules.items()
              if hasattr(module,'input_layernorm') and hasattr(module,'post_attention_layernorm')}
    for name,decoder in decoders.items():
        def observed(module,args,result,_name=name):
            r=runtime
            if r.owner is not None and r.recipe['kind'] in ('native_input','native_attention'):
                r.native_residuals[_name]=result[1] if isinstance(result,tuple) else args[0]
        for norm in (decoder.input_layernorm,decoder.post_attention_layernorm):
            runtime.dispatch_hooks.append(norm.register_forward_hook(observed))
        norm=decoder.post_attention_layernorm;original=norm.forward;site=name+'.self_attn.attn'
        def consume(*args,_name=name,_site=site,_original=original,**kwargs):
            r=runtime
            if r.owner is None or r.recipe['kind']!='native_attention' or _site not in r.indices:
                return _original(*args,**kwargs)
            source=r.native_fia_sources.pop(_site,None);residual=r.native_residuals.get(_name)
            if len(r.request_ids)!=1:
                r.skipped_multi_request_frames+=1;return _original(*args,**kwargs)
            if source is None or len(args)!=2 or args[1] is not residual:
                r.failure=r.failure or 'B3_NATIVE_FIA_RESIDUAL_JOIN_UNPROVEN'
                r.counts[r.indices[_site],2].add_(1);return _original(*args,**kwargs)
            mode=ResidualMode(r,_site,source,residual)
            with mode:result=_original(*args,**kwargs)
            if mode.calls!=1:
                r.failure=r.failure or 'B3_NATIVE_FIA_REAL_RESIDUAL_CONSUMER_MISSING'
            return result
        if site in dict(runtime.target_cache.get('b3.row26.attention_destination',[])):
            runtime._pin(norm,'forward',consume,permanent=True)
