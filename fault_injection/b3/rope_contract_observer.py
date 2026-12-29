"""Readonly fused-RoPE scalar options; never replays the fused operator."""
import contextlib
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .foundation_binding import require
from torch.utils._python_dispatch import TorchDispatchMode
from .contract_observer import ReadonlyObserver, request_rows
from .quant_contract_observer import actual_options

FUSED='vllm::triton_split_qkv_rmsnorm_mrope(Tensor qkv, Tensor q_weight, Tensor k_weight, Tensor cos_sin, SymInt num_q_heads, SymInt num_kv_heads, SymInt head_size, float eps, SymInt[] mrope_section, bool is_interleaved, SymInt? rope_dim=None, Tensor? q_bias=None, Tensor? k_bias=None, bool has_gate=False) -> (Tensor, Tensor, Tensor, Tensor)'
SCHEMAS=(FUSED,)

class RopeOptions(TorchDispatchMode):
    def __init__(self,o):super().__init__();self.o=o
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};o=self.o
        if str(func._schema) not in SCHEMAS:return func(*args,**kwargs)
        try:
            metadata=actual_options(func._schema,args,kwargs)
            parents=getattr(o.local,'rope_parents',[])
            if parents:
                values={field.name:value for field,value in zip(func._schema.arguments,args)};values.update(kwargs)
                site,module,positions=parents[-1]
                with _disable_current_modes():
                    metadata['lookup']=lookup_proof(module,positions,values['cos_sin'],getattr(o,'handler',None))
                metadata['rope_site']=site
        except (ValueError,TypeError) as error:o.capture_error(str(error));metadata={'actual_options_complete':False}
        stack=getattr(o.local,'rope_options',[]);o.local.rope_options=stack
        row=dict(schema=str(func._schema),metadata=metadata,observations=0);stack.append(row)
        try:return func(*args,**kwargs)
        finally:
            if stack.pop() is not row or row['observations']!=1:o.capture_error('ROPE_OPTIONS_JOIN')

class RopeObserver(ReadonlyObserver):
    def append(self,event):
        if event['kind']=='operator' and event['schema'] in SCHEMAS:
            stack=getattr(self.local,'rope_options',[])
            if not stack or stack[-1]['schema']!=event['schema']:self.capture_error('ROPE_OPTIONS_MISSING')
            else:event.update(stack[-1]['metadata']);stack[-1]['observations']+=1
        super().append(event)

    @contextlib.contextmanager
    def scope(self,boundary,args,kwargs):
        nested=bool(getattr(self.local,'depth',0))
        with super().scope(boundary,args,kwargs):
            with (contextlib.nullcontext() if nested else RopeOptions(self)):yield



def lookup_proof(module,positions,cos,handler):
    """Check the real cache lookup without invoking the fused rotary again."""
    require(handler in (None,'position_clip','position_row_swap'),'ROPE_HANDLER_UNREVIEWED')
    cache=module.rotary_emb.cos_sin_cache
    require(isinstance(positions,torch.Tensor) and positions.ndim in (1,2) and positions.dtype in (torch.int32,torch.int64),'ROPE_ACTUAL_POSITIONS')
    require(cache.ndim==2 and cache.shape[0]>0 and cache.shape[1]>0,'ROPE_ACTUAL_CACHE')
    pos=positions.unsqueeze(0).expand(3,-1) if positions.ndim==1 else positions
    require(pos.shape[0]==3 and pos.numel()>0,'ROPE_MROPE_POSITION_ROWS')
    require(bool(((pos>=0)&(pos<cache.shape[0])).all().item()),'ROPE_POSITION_BOUNDS')
    version=cache._version
    donor=pos if handler is None else pos.clamp_max(4095) if handler=='position_clip' else (pos+4095).remainder(cache.shape[0])
    expected=cache[donor].to(cos)
    require(expected.shape==cos.shape and torch.equal(expected,cos),'ROPE_REAL_CACHE_LOOKUP_DIFFER')
    require(cache._version==version,'ROPE_CACHE_MUTATED_DURING_OBSERVATION')
    return dict(verified=True,position_shape=list(positions.shape),expanded_shape=list(pos.shape),
        position_min=int(pos.min().item()),position_max=int(pos.max().item()),cache_shape=list(cache.shape),
        cache_version=version,handler=handler,changed_positions=int((donor!=pos).sum().item()),
        expected_options=dict(num_q_heads=module.num_heads,num_kv_heads=module.num_kv_heads,
            head_size=module.head_dim,eps=module.config.rms_norm_eps,
            mrope_section=list(module.rotary_emb.mrope_section),is_interleaved=module.rotary_emb.mrope_interleaved,
            rope_dim=module.rotary_emb.rotary_dim,has_gate=module.attn_output_gate))


def install_parents(observer,modules,handler=None):
    observer.handler=handler
    for site,module in modules.items():
        def before(mod,args,kwargs,site=site):
            o=observer
            if not getattr(o.local,'depth',0):return
            positions=args[0] if args else kwargs.get('positions')
            stack=getattr(o.local,'rope_parents',[]);o.local.rope_parents=stack
            stack.append((site,mod,positions));o.local.modules.append(site)
            try:o.append(dict(kind='rope_begin',frame=o.local.frame,site=site,call=o.next_id(),
                inputs=dict(positions=o.values(positions),cache=o.values(mod.rotary_emb.cos_sin_cache)),rows=request_rows(o.runner)))
            except Exception as error:o.capture_error('ROPE_PARENT_INPUT:'+str(error))
        def after(mod,args,result,site=site):
            o=observer
            if not getattr(o.local,'depth',0):return
            try:o.append(dict(kind='rope_end',frame=o.local.frame,site=site,outputs=o.values(result),rows=request_rows(o.runner)))
            finally:
                if not o.local.rope_parents or o.local.rope_parents.pop()[0]!=site:o.capture_error('ROPE_PARENT_STACK')
                if not o.local.modules or o.local.modules.pop()!=site:o.capture_error('ROPE_MODULE_STACK')
        observer.handles.append(module.register_forward_pre_hook(before,with_kwargs=True))
        observer.handles.append(module.register_forward_hook(after,always_call=True))
    observer.installed=True
