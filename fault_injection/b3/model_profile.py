"""Feature profiles from actual modules, not model-name allowlists."""
import inspect
from .stack import binding_observation, class_name

UNKNOWN = object()


def stored(obj, name, default=None):
    """Read stored values, including torch module registries; do not run getters."""
    if type(obj) is dict:
        return obj.get(name, default)
    try:
        values = object.__getattribute__(obj, '__dict__')
    except (AttributeError, TypeError):
        values = {}
    if name in values:
        return values[name]
    for registry in ('_modules', '_parameters', '_buffers'):
        if name in values.get(registry, {}):
            return values[registry][name]
    value=inspect.getattr_static(obj,name,UNKNOWN)
    if isinstance(value,(str,int,float,bool,tuple,list,dict)) or value is None:
        return value
    return default


def tensor_metadata(value):
    if value is None:return None
    # Tensor metadata only; no tensor copy, hashing of values, CPU sync or write.
    import torch
    if not isinstance(value,torch.Tensor):return None
    return dict(shape=list(value.shape),dtype=str(value.dtype),stride=list(value.stride()),
                storage_offset=value.storage_offset(),device=str(value.device),
                requires_grad=bool(value.requires_grad))


def module_metadata(path, module):
    scheme=stored(module,'quant_method')
    inner=stored(scheme,'quant_method')
    return dict(path=path,type=class_name(module),
                mro=[c.__module__+'.'+c.__qualname__ for c in type(module).__mro__],
                weight=tensor_metadata(stored(module,'weight')),
                quant_method=None if scheme is None else class_name(scheme),
                inner_quant_method=None if inner is None else class_name(inner),
                forward=binding_observation(module,'forward'),
                forward_oot=binding_observation(module,'forward_oot'),
                active_forward=binding_observation(module,'_forward_method'))


def quantization_profile(resolver):
    """Actual method identities, including unquantized and unknown projections.

    Do not infer W8A8 from a model name, INT8 weight, or an outer adapter.
    The existing resolver retains its per-scheme selection requirements.
    """
    rows=[]
    for path,module in sorted(resolver.modules.items()):
        outer=stored(module,'quant_method')
        if outer is None:continue
        inner=stored(outer,'quant_method')
        scheme=outer if inner is None else inner
        rows.append(dict(path=path,outer=class_name(outer),inner=None if inner is None else class_name(inner),
                         scheme=class_name(scheme),weight=tensor_metadata(stored(module,'weight')),
                         apply=binding_observation(scheme,'apply'),
                         type_label=stored(scheme,'quant_type') if isinstance(stored(scheme,'quant_type'),str) else None))
    return dict(source='actual module quant_method and nested scheme',layers=rows,
                model_artifact_identity=None,qualification_granted=False)


def feature_profile(resolver, *, group=None, ep=None, cp=None):
    rows=[]
    for layer in resolver.layers:
        name=resolver.names.get(id(layer))
        attention=stored(layer,'self_attn')
        linear=stored(layer,'linear_attn')
        kinds=[]
        if linear is not None:kinds.append('linear_attention')
        if attention is not None:
            mla=stored(attention,'kv_a_proj_with_mqa') is not None or stored(attention,'kv_a_proj') is not None
            sparse=stored(attention,'indexer') is not None
            kinds.append('sparse_mla' if mla and sparse else 'mla' if mla else 'full_attention')
        mlp=stored(layer,'mlp');experts=stored(mlp,'experts')
        rows.append(dict(path=name,attention=kinds or None,ambiguous_attention=len(kinds)>1,
                         mlp='moe' if experts is not None else 'dense' if mlp is not None else None,
                         shared_experts=stored(mlp,'shared_experts') is not None,
                         rope=stored(attention,'rotary_emb') is not None if attention is not None else None,
                         attention_geometry={key:stored(attention,key) for key in ('num_heads','num_kv_heads','head_dim',
                            'kv_lora_rank','q_lora_rank','qk_nope_head_dim','qk_rope_head_dim','v_head_dim')},
                         expert_quant_method=class_name(stored(experts,'quant_method')) if stored(experts,'quant_method') is not None else None))
    model=resolver.model;config=stored(model,'config');text=stored(config,'text_config',config)
    return dict(schema='dcat.model-features.v1',model_type=class_name(model),
                layers=rows,vision=stored(model,'visual') is not None,
                quantization=quantization_profile(resolver),
                vocabulary=stored(text,'vocab_size'),
                rope_parameters=stored(text,'rope_parameters'),
                rope_scaling=stored(text,'rope_scaling'),
                tp=None if group is None else dict(members=list(group.members),rank=group.rank,local_rank=group.local_rank),
                ep=ep,cp=cp,qualification_granted=False)


# Requirements supplement, rather than replace, individual runtime validators.
# In particular the same KV target is not one common lifetime/restore contract.
CONSUMERS = {
 'transient':'numeric consumer after hook; copies/aliases require trace propagation',
 'input':'actual DynamicQuant->QMM of the private operand',
 'weight':'actual QMM/linear read of owned parameter and derived values',
 'weight_scale':'actual quant method scale and fp32 derived scale read',
 'kv':'attention backend read of newly written slots before page release',
 'rope':'fused attention-parent rotary lookup consumer',
 'quant_result':'actual QMM consumes matching quantized value and scale',
 'quant':'actual DynamicQuant -> QMM consumes matching quantized value and scale',
 'quant_scale':'actual QMM per-token scale argument',
 'matmul':'actual local matrix multiply at selected projection',
 'attention':'actual FIA result returned to subsequent numeric consumer',
 'alias':'actual attention writer and alias chain before read',
 'native_input':'actual DynamicQuant read of owned input region',
 'native_attention':'same-layer FIA output then residual norm read',
 'native_kv':'actual Native postwrite region and attention read',
 'communication':'actual TP collective entry or Native HCCL call',
 'vision':'actual Conv3d / forward_oot operand and output consumer',
 'sampling':'real exponential noise consumed by in-place probability division',
 'logits':'full-vocabulary logits consumed at sample_tokens',
}


def mechanism_declaration(definition, recipe_sha256):
    from .role_table import describe
    kind=definition['kind'];handler=definition.get('handler')
    lifetime = ('page generation / legal writer or exact restoration before release' if kind=='kv' else
                'owned parameter bytes and derived copies across requests' if kind=='weight' else
                'owned Native regions until real consumer returns' if kind.startswith('native_') else
                'private per-call operand/result; original input remains unchanged')
    if handler=='misdirect':lifetime+='; source old bytes and destination use separately proved'
    return dict(name=definition['name'],recipe_sha256=recipe_sha256,role=definition['scope'],role_contract=describe(definition['scope']),
                kind=kind,handler=handler,sharding=definition['sharding'],parameters=dict(definition),
                consumer=CONSUMERS.get(kind),restore=lifetime,qualification_granted=False,
                unresolved_contract=kind not in CONSUMERS)


def resolve_record(resolver, definition, recipe_sha256, *, group=None, collective=None):
    declaration=mechanism_declaration(definition,recipe_sha256)
    try:
        if definition['kind']=='communication':
            if collective is None:raise ValueError('V11_RUNTIME_COLLECTIVE_REQUIRED')
            pairs=[('@tp',collective)]
        else:pairs=resolver.resolve(definition['scope'])
        targets=[module_metadata(path,module) for path,module in pairs]
        state='RESOLVED' if targets else 'NOT_APPLICABLE'
        return dict(declaration=declaration,status=state,targets=targets,
                    excluded=resolver.exclusions.get(definition['scope'],[]),
                    rank=None if group is None else group.rank,
                    real_consumer_observed=False,qualification_granted=False)
    except (ValueError,TypeError) as error:
        return dict(declaration=declaration,status='NEEDS_ADAPTATION',reason=str(error),targets=[],
                    rank=None if group is None else group.rank,qualification_granted=False)
