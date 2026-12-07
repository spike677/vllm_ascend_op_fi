"""Readonly fused-RoPE scalar options; never replays the fused operator."""
import contextlib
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
        try:metadata=actual_options(func._schema,args,kwargs)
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

