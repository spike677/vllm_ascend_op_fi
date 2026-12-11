"""Select actual dense Qwen full-attention parents, excluding GDN explicitly."""
from types import SimpleNamespace
import torch
from .qwen_dense_protocol import check as dense, bound
from .unreviewed_path import UnreviewedPath


def require(ok, code):
    if not ok:raise UnreviewedPath('M2_QWEN_ATTENTION_'+code)


def check(registry,decoder,runner):
    dense(registry,decoder,runner)
    kinds=getattr(decoder.config,'layer_types',None)
    require(isinstance(kinds,(tuple,list)) and list(kinds)==[l.layer_type for l in decoder.layers],'LAYER_SELECTION_CHANGED')
    parents=[]
    for layer in decoder.layers:
        if layer.layer_type=='linear_attention':continue
        parent=getattr(layer,'self_attn',None)
        require(parent is not None,'PARENT_REQUIRED')
        bound(registry,parent,'forward','vllm_ascend.patch.worker.patch_qwen3_5','AscendQwen3NextAttention.forward')
        require(getattr(getattr(parent,'config',None),'model_type',None)=='qwen3_5_text','MROPE_BRANCH_REQUIRED')
        rotary=getattr(parent,'rotary_emb',None);cache=getattr(rotary,'cos_sin_cache',None)
        require(hasattr(rotary,'mrope_section') and isinstance(cache,torch.Tensor) and cache.ndim==2 and cache.shape[0]>1 and cache.shape[-1]%2==0,'MROPE_CACHE_REQUIRED')
        require(type(getattr(parent,'attn_output_gate',None)) is bool,'GATE_BRANCH_UNKNOWN')
        registry.source(type(rotary));parents.append(parent)
    require(bool(parents) and len({id(p) for p in parents})==len(parents),'PARENT_SET_CHANGED')
    return parents


def targets(registry,definition,pairs):
    language=getattr(registry.model,'language_model',registry.model);decoder=getattr(language,'model',language)
    parents=(check_output(registry,decoder,registry.runner)
        if definition.get('scope')=='attention.full_attention_backend' else check(registry,decoder,registry.runner))
    modules=dict(registry.model.named_modules())
    actual=[modules.get(path.rsplit('.',1)[0]) for path,_ in pairs]
    require(len(actual)==len(parents) and {id(p) for p in actual}=={id(p) for p in parents},'TARGET_SET_CHANGED')
    attr='rotary_emb' if definition.get('scope','attention.rope')=='attention.rope' else 'attn'
    require(all(getattr(p,attr,None) is obj for p,(_,obj) in zip(actual,pairs)),'COMPONENT_TARGET_CHANGED')


def check_kv(registry,decoder,runner,*,native=False,allow_output_exclusions=False):
    parents=check(registry,decoder,runner)
    from .paged_kv_protocol import check as paged
    implementations=[];allowed=[];excluded={}
    for parent in parents:
        impl=parent.attn.impl
        require(type(impl).__module__=='vllm_ascend.attention.attention_v1' and type(impl).__name__=='AscendAttentionBackendImpl','PAGED_BACKEND_CHANGED')
        for method in ('forward','reshape_and_cache','do_kv_cache_update'):
            bound(registry,impl,method,'vllm_ascend.attention.attention_v1','AscendAttentionBackendImpl.'+method)
        implementations.append(impl)
        # Only output boundaries can skip reviewed per-layer window/sink
        # branches. KV allocation/free still requires the complete cohort.
        reason=('M2_ATTENTION_LAYER_WINDOW_UNREVIEWED' if getattr(impl,'sliding_window',None) is not None else
                'M2_ATTENTION_LAYER_SINK_UNREVIEWED' if getattr(impl,'sinks',None) is not None else None)
        require(getattr(impl,'kv_sharing_target_layer_name',None) is None,'SHARED_CACHE_UNREVIEWED')
        if allow_output_exclusions and reason:excluded[id(parent.attn)]=reason
        else:allowed.append(parent)
    require(len({id(i) for i in implementations})==len(implementations),'BACKEND_SHARED')
    selected=SimpleNamespace(layers=[l for l in decoder.layers if getattr(l,'self_attn',None) in allowed])
    require(bool(allowed),'NO_REVIEWED_LAYER')
    paged(registry,selected)
    if allow_output_exclusions:registry.attention_output_exclusions=excluded
    if native:
        from .native_kv_protocol import check as vtail
        vtail(registry,selected)
    return allowed


def check_output(registry,decoder,runner,*,native=False):
    parents=check_kv(registry,decoder,runner,allow_output_exclusions=True)
    if native:
        from .row26_geometry import bound as geometry
        from .native import configuration
        for layer in decoder.layers:
            if getattr(layer,'self_attn',None) not in parents:continue
            parent=layer.self_attn;norm=getattr(layer,'post_attention_layernorm',None)
            weight=getattr(norm,'weight',None)
            heads=getattr(parent,'num_heads',None);head=getattr(parent,'head_dim',None)
            actual=geometry(parent.attn,norm)
            require(type(heads) is int and type(head) is int and heads*head==actual['source_columns'],'ACTUAL_PARENT_GEOMETRY')
            registry.source(type(norm))
        configuration()
    return parents


def output_selection(registry):
    language=getattr(registry.model,'language_model',registry.model)
    decoder=getattr(language,'model',language)
    parents=check_output(registry,decoder,registry.runner)
    excluded=dict(getattr(registry,'attention_output_exclusions',{}))
    return dict(allowed={id(p.attn) for p in parents},excluded=set(excluded),
                reason='M2_ATTENTION_LAYER_UNREVIEWED',reason_by_id=excluded)
