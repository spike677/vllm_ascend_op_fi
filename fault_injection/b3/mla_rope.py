"""MLA private rotary operands at the real Q and fused KV consumers.

The reviewed B3 row-swap stays position+4095, unlike the old V2 +1 probe.
No metadata/table/position tensor is changed, and no operator is replayed.
"""
import inspect
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from .quant import substitute
from .stack import source_matches


def backend(parent):
    impl=getattr(getattr(parent,'attn',None),'impl',None)
    return impl if callable(getattr(impl,'mla_preprocess_prefill',None)) and callable(getattr(impl,'mla_preprocess_decode',None)) else None


def validate(runtime,parent):
    impl=backend(parent)
    if impl is None:raise ValueError('V11_MLA_PREPROCESS_REQUIRED')
    if not getattr(impl,'use_mla_rope',False) or getattr(impl,'fa_quant_layer',True) or getattr(impl,'speculative_config',None) is not None:
        raise ValueError('V11_MLA_ROTARY_VARIANT_UNREVIEWED')
    if runtime.model_device.type!='cpu':
        from vllm_ascend.ops import rotary_embedding
        if not source_matches(runtime,'mla.backend',inspect.getsourcefile(type(impl))):raise ValueError('V11_MLA_SOURCE_CHANGED')
        if not source_matches(runtime,'mla.rotary',rotary_embedding.__file__):raise ValueError('V11_MLA_ROTARY_SOURCE_CHANGED')
    for name in ('mla_preprocess_prefill','mla_preprocess_decode'):
        actual=getattr(impl,name);declared=getattr(type(impl),name)
        if getattr(actual,'__self__',None) is not impl or getattr(actual,'__func__',None) is not declared:
            raise ValueError('V11_MLA_FOREIGN_PREPROCESS_BINDING')
        if list(inspect.signature(actual).parameters)!=['q_c','kv_no_split','kv_cache','attn_metadata']:
            raise ValueError('V11_MLA_PREPROCESS_SIGNATURE')
    return impl


def operands(meta,prefill,tables,request_ids):
    if len(request_ids)!=1:raise ValueError('V11_MLA_SINGLE_REQUEST_REQUIRED')
    if ((meta.num_prefills,meta.num_decodes)!=(1,0) if prefill else
            (meta.num_prefills,meta.num_decodes)!=(0,1)):
        raise ValueError('V11_MLA_MIXED_FRAME_UNREVIEWED')
    part=meta.prefill if prefill else meta.decode
    positions=part.input_positions;original=(part.cos,part.sin)
    if (not isinstance(positions,torch.Tensor) or positions.ndim!=1 or
            positions.dtype not in (torch.int32,torch.int64) or positions.numel()!=meta.num_actual_tokens or
            positions.numel()<1):raise ValueError('V11_MLA_TOKEN_ROW_MAPPING')
    if (len(tables)!=2 or any(not isinstance(t,torch.Tensor) or t.ndim!=2 or t.shape[0]<2 for t in tables)
            or tables[0].shape!=tables[1].shape):raise ValueError('V11_MLA_ROTARY_TABLES')
    if any(not isinstance(t,torch.Tensor) or not t.is_contiguous() for t in original):raise ValueError('V11_MLA_METADATA_LAYOUT')
    if not bool(((positions>=0)&(positions<tables[0].shape[0])).all().item()):raise ValueError('V11_MLA_POSITION_RANGE')
    expected=tuple(t[positions].unsqueeze(1).unsqueeze(2) for t in tables)
    if any(x.dtype!=y.dtype or x.device!=y.device or x.shape!=y.shape or not torch.equal(x,y) for x,y in zip(original,expected)):
        raise ValueError('V11_MLA_ROTARY_LOOKUP_UNPROVEN')
    donor=(positions+4095).remainder(tables[0].shape[0])
    replacement=tuple(t[donor].unsqueeze(1).unsqueeze(2).contiguous() for t in tables)
    return original,replacement,positions,donor


class MLARopeMode(TorchDispatchMode):
    def __init__(self,runtime,site,original,replacement,positions,donor,tables):
        super().__init__();self.r=runtime;self.site=site;self.original=original;self.replacement=replacement
        self.positions,self.donor,self.tables=positions,donor,tables;self.calls=[];self.failed=False

    def fail(self,code):
        self.failed=True;self.r.failure=self.r.failure or code
        self.r.counts[self.r.indices[self.site],2].add_(1)

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};name=func._schema.name
        if name not in ('npu::npu_interleave_rope','npu::npu_kv_rmsnorm_rope_cache'):return func(*args,**kwargs)
        q=name=='npu::npu_interleave_rope';offset=1 if q else 2;label='q' if q else 'kv';events=[]
        fields=list(func._schema.arguments)
        values=[args[i] if i<len(args) else kwargs.get(f.name,f.default_value) for i,f in enumerate(fields)]
        with _disable_current_modes():
            if (self.failed or len(values)<=offset+1 or [f.name for f in fields[offset:offset+2]]!=['cos','sin'] or
                    any(values[offset+i] is not self.original[i] for i in (0,1)) or
                    self.calls!=([] if q else ['q'])):
                self.fail('V11_MLA_ACTUAL_CONSUMER_JOIN');return func(*args,**kwargs)
            if self.r.acceptance_trace is not None:
                from .quant_trace import prepare
                cpu_positions=self.positions.detach().cpu()
                cpu_donor=(cpu_positions+4095).remainder(self.tables[0].shape[0])
                oracle=[t.detach().cpu()[cpu_donor].unsqueeze(1).unsqueeze(2) for t in self.tables]
                try:events=prepare(self.r,self.site,[(label+'_'+part,a,b,c) for part,a,b,c in zip(('cos','sin'),self.original,self.replacement,oracle)])
                except ValueError as error:
                    self.fail(str(error));return func(*args,**kwargs)
            actual_args,actual_kwargs=substitute(func,args,kwargs,dict(cos=self.replacement[0],sin=self.replacement[1]))
        result=func(*actual_args,**actual_kwargs) # Exactly once; original metadata is never written.
        with _disable_current_modes():
            if events:
                from .quant_trace import consumed
                consumed(self.r,events,name)
            i=self.r.indices[self.site];self.r.counts[i,0].add_(1);self.r.counts[i,1].add_(1)
            self.calls.append(label)
        return result


def install_parent(runtime,parent,module):
    impl=backend(module)
    for method in ('mla_preprocess_prefill','mla_preprocess_decode'):
        original=getattr(impl,method);signature=inspect.signature(original)
        def wrapped(*args,_original=original,_signature=signature,_prefill=method.endswith('prefill'),**kwargs):
            site=parent+'.rotary_emb';r=runtime
            if r.owner is None or r.recipe['kind']!='rope' or site not in r.indices:return _original(*args,**kwargs)
            try:
                if r.recipe['handler']!='position_row_swap':raise ValueError('V11_MLA_RECIPE_UNREVIEWED')
                bound=_signature.bind(*args,**kwargs).arguments
                from vllm_ascend.ops import rotary_embedding
                tables=(rotary_embedding._cos_cache,rotary_embedding._sin_cache)
                with _disable_current_modes():a,b,pos,donor=operands(bound['attn_metadata'],_prefill,tables,r.request_ids)
            except (ValueError,TypeError,KeyError) as error:
                r.failure=r.failure or str(error);r.counts[r.indices[site],2].add_(1)
                return _original(*args,**kwargs)
            mode=MLARopeMode(r,site,a,b,pos,donor,tables)
            with mode:result=_original(*args,**kwargs)
            if mode.calls!=['q','kv'] and not mode.failed:mode.fail('V11_MLA_REAL_CONSUMER_MISSING')
            return result
        runtime._pin(impl,method,wrapped,permanent=True)
