"""Fused RoPE input routing and derived pre-RoPE references at real parents."""
import inspect
from .stack import SOURCES, source_matches
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from .quant import substitute

ATTENTION_SHA = SOURCES['rope.attention']
KERNEL_SHA = SOURCES['rope.kernel']

def multimodal_branch(module):
    model_type=getattr(getattr(module,'config',None),'model_type',None)
    return isinstance(model_type,str) and 'qwen3_5' in model_type and hasattr(module.rotary_emb,'mrope_section')

def fused_positions(module,positions):
    if isinstance(positions,torch.Tensor) and positions.ndim==1 and multimodal_branch(module):
        return positions.unsqueeze(0).expand(3,-1)
    return positions


def validate(runtime, module, pre=False):
    from . import mla_rope
    if mla_rope.backend(module) is not None:
        if pre:raise ValueError('V11_MLA_PRE_ROPE_KV_UNREVIEWED')
        return mla_rope.validate(runtime,module)
    if not hasattr(getattr(module, 'rotary_emb', None), 'cos_sin_cache'):
        raise ValueError('B3_FUSED_ROPE_PARENT_REQUIRED')
    if runtime.model_device.type != 'cpu':
        if not source_matches(runtime,'rope.attention',inspect.getsourcefile(module.forward)):
            raise ValueError('B3_FUSED_ROPE_SOURCE_CHANGED')
        if type(module).__name__=='AscendQwen3NextAttention' and not multimodal_branch(module):
            from .unreviewed_path import UnreviewedPath
            raise UnreviewedPath('M4_NON_MULTIMODAL_ROPE_PATH_UNREVIEWED')
        if pre:
            from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import triton_split_qkv_rmsnorm_mrope
            if not source_matches(runtime,'rope.kernel',inspect.getsourcefile(triton_split_qkv_rmsnorm_mrope)):
                raise ValueError('B3_PRE_ROPE_KERNEL_CHANGED')
    cache = module.rotary_emb.cos_sin_cache
    if cache.ndim != 2 or cache.shape[0] < 2 or cache.shape[-1] % 2:
        raise ValueError('B3_ROPE_CACHE_LAYOUT')


class RopeMode(TorchDispatchMode):
    def __init__(self, runtime, site, module, positions, pre=False):
        super().__init__()
        self.r, self.site, self.module, self.positions, self.pre = runtime, site, module, positions, pre
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func._schema.name.split('::')[-1] != 'triton_split_qkv_rmsnorm_mrope':
            return func(*args, **kwargs)
        values = {f.name: value for f, value in zip(func._schema.arguments, args)}
        values.update(kwargs)
        cos = values['cos_sin']
        index = self.r.indices[self.site]
        self.calls += 1
        if self.pre:
            if any(f.alias_info and f.alias_info.is_write for f in func._schema.arguments):
                self.r.failure = self.r.failure or 'B3_PRE_ROPE_MUTATING_PRODUCER'
                self.r.counts[index,2].add_(1)
                return func(*args, **kwargs)
            actual = func(*args, **kwargs)
            with _disable_current_modes():
                identity = torch.zeros_like(cos)
                identity[...,:cos.shape[-1]//2] = 1
                control_args, control_kwargs = substitute(func,args,kwargs,{'cos_sin':identity})
                reference = func(*control_args, **control_kwargs)
                key, pre = actual[1], reference[1]
                if key.shape != pre.shape or key.dtype != pre.dtype or key.device != pre.device:
                    self.r.failure = self.r.failure or 'B3_PRE_ROPE_REFERENCE_LAYOUT'
                    self.r.counts[index,2].add_(1)
                else:
                    self.r.pre_rope[self.site] = (key, pre)
            return actual
        with _disable_current_modes():
            positions = fused_positions(self.module,self.positions)
            cache = self.module.rotary_emb.cos_sin_cache
            if (not isinstance(positions,torch.Tensor) or positions.ndim != 2 or positions.shape[0] != 3 or
                    positions.dtype not in (torch.int32,torch.int64) or not cos.is_contiguous()):
                self.r.failure = self.r.failure or 'B3_ROPE_POSITIONS_LAYOUT'
                self.r.counts[index,2].add_(1)
                return func(*args,**kwargs)
            bounds = ((positions >= 0) & (positions < cache.shape[0])).all()
            safe = positions.clamp(0,cache.shape[0]-1)
            expected = cache[safe].to(cos)
            if expected.shape != cos.shape:
                self.r.failure = self.r.failure or 'B3_ROPE_LOOKUP_SHAPE'
                self.r.counts[index,2].add_(1)
                return func(*args,**kwargs)
            valid = bounds & (expected == cos).all()
            if self.r.recipe['handler'] == 'position_clip':
                changed = (positions >= 4096).any()
                donor = safe.clamp_max(4095)
            else:
                changed = torch.ones((),dtype=torch.bool,device=cos.device)
                donor = (safe+4095).remainder(cache.shape[0])
            wrong = cache[donor].to(cos)
            replacement = torch.where(valid,wrong,cos)
            events=[]
            if getattr(self.r,'acceptance_trace',None) is not None:
                from .quant_trace import prepare
                try:
                    if not bool(valid.item()):raise ValueError('B3_ROPE_ACCEPTANCE_INVALID_LOOKUP')
                    if not bool(changed.item()):
                        self.r.acceptance_trace.begin(site=self.site,frame=self.r.sequence,request_ids=self.r.request_ids,
                            eligible=False,reason='POSITIONS_BELOW_4096')
                        return func(*args,**kwargs)
                    cpu_pos=positions.detach().cpu()
                    donor_cpu=cpu_pos.clamp_max(4095) if self.r.recipe['handler']=='position_clip' else (cpu_pos+4095).remainder(cache.shape[0])
                    oracle=cache.detach().cpu()[donor_cpu].to(dtype=cos.dtype)
                    events=prepare(self.r,self.site,[('cos_sin',cos,replacement,oracle)])
                except ValueError as error:
                    self.r.failure=self.r.failure or str(error);self.r.counts[index,2].add_(1)
                    return func(*args,**kwargs)
            from .effect_changes import observe
            observe(self.r,self.site,cos,replacement,'cos_sin_operand')
            actual_args,actual_kwargs = substitute(func,args,kwargs,{'cos_sin':replacement})
        result = func(*actual_args,**actual_kwargs)
        with _disable_current_modes():
            if events:
                from .quant_trace import consumed
                consumed(self.r,events,func._schema.name)
            hit = (valid & changed).to(torch.int64)
            self.r.counts[index,0].add_(hit)
            self.r.counts[index,1].add_(hit)
            self.r.counts[index,2].add_((~valid).to(torch.int64))
        return result


def install(runtime):
    parents = {}
    for name,pairs in runtime.target_cache.items():
        definition = runtime.catalogue[name]['recipe']
        if definition['kind'] == 'rope' or (definition['kind'] == 'kv' and definition.get('scale_source') == 'pre'):
            for site,_ in pairs:
                parent = site.rsplit('.',1)[0]
                parents[parent] = runtime.modules[parent]
    for parent,module in parents.items():
        from . import mla_rope
        if mla_rope.backend(module) is not None:
            mla_rope.install_parent(runtime,parent,module)
            continue
        original = module.forward
        def forward(*args,_parent=parent,_module=module,_original=original,**kwargs):
            r=runtime
            pre = r.owner is not None and r.recipe['kind']=='kv' and r.recipe.get('scale_source')=='pre'
            if pre and len(r.request_ids)!=1:
                return _original(*args,**kwargs)
            active = pre or (r.owner is not None and r.recipe['kind']=='rope')
            site = _parent + ('.attn' if pre else '.rotary_emb')
            if not active or site not in r.indices:
                return _original(*args,**kwargs)
            positions=args[0] if args else kwargs.get('positions')
            mode=RopeMode(r,site,_module,positions,pre)
            with mode:
                result=_original(*args,**kwargs)
            if mode.calls!=1 or site in r.pre_rope:
                r.pre_rope.pop(site,None)
                r.failure=r.failure or 'B3_FUSED_ROPE_CALL_OR_WRITER_JOIN_UNPROVEN'
                r.counts[r.indices[site],2].add_(1)
            return result
        runtime._pin(module,'forward',forward,permanent=True)
