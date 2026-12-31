"""Read JSON metadata only. Operator bindings remain subject to live discovery."""
from collections import Counter
from hashlib import sha256

from fault_injection.b3 import service_projection_plan as plans
from fault_injection.b3.bindings import declarations
from tools.service_validation.artifact_comparison import CONFIG, QUANT, INDEX_ORDER, QUANT_INDEX, signature
from tools.service_validation.projection_manifest import sharing


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def file_bytes(path, limit=128 << 20):
    require(not path.is_symlink() and path.is_file(), 'NOT_REGULAR_FILE:'+path.name)
    require(path.stat().st_size <= limit, 'SIZE_LIMIT:'+path.name)
    with path.open('rb') as file:
        raw = file.read(limit+1)
    require(len(raw) <= limit, 'SIZE_LIMIT:'+path.name)
    return raw


def metadata(folder):
    import json
    from tools.service_validation.artifact_comparison import strict_object, canonical
    docs, hashes = {}, {}
    for name in (CONFIG, QUANT, *INDEX_ORDER):
        path = folder / name
        if name != CONFIG and not path.exists() and not path.is_symlink():
            continue
        raw = file_bytes(path)
        value = json.loads(raw, object_pairs_hook=strict_object)
        require(type(value) is dict and value, 'EMPTY_METADATA:'+name)
        canonical(value)  # includes finite-number validation
        docs[name], hashes[name] = value, sha256(raw).hexdigest()
    indices = [docs[k].get('weight_map') for k in INDEX_ORDER if k in docs]
    index = None
    if indices:
        index = indices[0]
        require(index and type(index) is dict and all(x == index for x in indices)
                and all(isinstance(v,str) and '/' not in v and '\\' not in v and
                        v.endswith('.safetensors') for v in index.values()), 'WEIGHT_MAP')
    cfg = docs[CONFIG]
    text = cfg.get('text_config',cfg)
    require(type(text) is dict and text, 'TEXT_CONFIG')
    return cfg, text, docs.get(QUANT), index, hashes


def infer(text, cfg, quant, index, todo):
    """Choose an ABI by structural evidence. No model label dispatch."""
    indexed = any(k in text for k in ('indexer_head_dim','indexer_n_heads','indexer_budget'))
    joint = any(k in text for k in ('compress_ratios','kv_source_layer_ids','index_source_layer_ids'))
    require(not (joint and indexed), 'AMBIGUOUS_ATTENTION_LAYOUT')
    if joint or indexed:
        if not quant:
            todo.append('核实索引、专家与共享投影的量化格式及物理分片')
        if joint:
            return 'joint', None
        integer = (any(v in ('W8A8_DYNAMIC','W4A8_DYNAMIC') for v in (quant or {}).values())
                   or any(k.endswith(('.weight_scale','.scale_bias','.weight_offset')) for k in index or ()))
        if integer:
            return 'separate',declarations.DYNAMIC
        dtype=text.get('dtype') or text.get('torch_dtype') or cfg.get('dtype') or cfg.get('torch_dtype')
        require(dtype in ('bfloat16','bf16','torch.bfloat16') and
                not (text.get('quantization_config') or cfg.get('quantization_config')), 'UNKNOWN_QSA_FORMAT')
        return 'separate','BF16'
    declarations.geometry_values(text)
    dynamic = declarations.DYNAMIC
    formats = {v for k,v in (quant or {}).items() if k.endswith('.weight') and k.startswith(('language_model.layers.','model.layers.'))
               and ('.self_attn.' in k or '.mlp.' in k)}
    require(formats <= {'FLOAT',dynamic}, 'UNSUPPORTED_LINEAR_QUANT')
    scaled = any(k.endswith(('.weight_scale','.weight_offset')) and k.startswith(('model.language_model.layers.','model.layers.'))
                 for k in index or {})
    if dynamic in formats or scaled:
        require(not formats or formats=={dynamic}, 'MIXED_LINEAR_FORMATS')
        if quant is None:
            todo.append('索引含尺度，须核实 W8A8_DYNAMIC 描述与对称零偏移')
        return 'independent',dynamic
    dtype = text.get('dtype') or text.get('torch_dtype') or cfg.get('dtype') or cfg.get('torch_dtype')
    require(dtype in ('bfloat16','bf16','torch.bfloat16') and
            not (text.get('quantization_config') or cfg.get('quantization_config')),
            'UNKNOWN_LINEAR_FORMAT')
    if quant is None and index is None:
        todo.append('仅据 dtype 推测 BF16，须排除独立量化制品')
    return 'independent','BF16'


def geometry(ref, layout, text):
    n = text['num_hidden_layers']
    require(type(n) is int and 0 < n <= 4096,'LAYER_COUNT')
    if layout.cache != 'independent':
        g = plans.geometry(layout.key,text)
        if layout.cache == 'separate':
            require(len(g['layer_types'])==n and set(g['layer_types']) <=
                    set(ref['layer_roles']['layer_types']), 'QSA_LAYER_TYPES')
        return g
    g = declarations.geometry_values(text)
    for k in declarations.OPTIONAL:
        if g[k] is None and k not in ref['projection']['geometry']:
            del g[k]
    for k in ('num_experts','n_routed_experts','num_experts_per_tok'):
        if k in text:
            require(type(text[k]) is int and text[k]>=0, 'EXPERT_GEOMETRY')
            g[k] = text[k]
    count = g.get('num_experts') or g.get('n_routed_experts')
    if count:
        require(0 < g.get('num_experts_per_tok',0) <= count, 'EXPERT_TOPK')
    return g


def linear(plan, fmt, g, quant, index):
    """Regroup physical modules. Packed QKV and packed Gate/Up each count once."""
    n = g['num_hidden_layers']
    dynamic = fmt == declarations.DYNAMIC
    groups = {}
    for f in plan['families']:
        f.update(layers=list(range(n)), format=fmt, readers=['npu_quant_matmul' if dynamic else 'linear'])
        name = 'bf16_linear'
        if dynamic:
            name = 'packed_dynamic_linear' if len(f['components'])>1 else 'single_dynamic_linear'
        groups.setdefault(name, []).append(f['role'])
    plan['binding_groups'] = [dict(adapter=a,roles=rs,formats=[fmt]) for a,rs in groups.items()]
    gated = any(f['partition']=='column' for f in plan['families'])
    if gated and index is not None and (quant is not None or not dynamic):
        return declarations.check_checkpoint(index,quant,n,dynamic=dynamic)
    # The two inventories are independently optional. Never manufacture the other.
    for i in range(n):
        for f in plan['families']:
            prefix = ('language_model.layers.%d.' if gated else 'model.layers.%d.') % i
            prefix += 'mlp.' if f['partition']=='gate_up' or f['components']==['down_proj'] else 'self_attn.'
            for part in f['components']:
                if quant is not None and dynamic:
                    label = 'gate_up_proj' if f['partition']=='gate_up' and (gated or
                            prefix+'gate_up_proj.weight' in quant) else part
                    require(quant.get(prefix+label+'.weight')==fmt, 'DYNAMIC_DESCRIPTION:'+prefix+label)
                if index is not None:
                    for field in (('weight','weight_scale','weight_offset') if dynamic else ('weight',)):
                        key = ('model.' if gated else '')+prefix+part+'.'+field
                        require(key in index,'CHECKPOINT_FIELD:'+key)
    return None if index is None else n*sum(len(f["components"]) for f in plan["families"])*(3 if dynamic else 1)


def indexed(plan, layout, g, quant, index):
    """Use the reviewed checkpoint component layout, with this artifact's layer ranges."""
    joint = layout.cache=='joint'
    count = g['n_routed_experts' if joint else 'num_experts']
    require(type(count) is int and g['num_experts_per_tok'] <= count <= 65536, 'EXPERT_GEOMETRY')
    plan['sharing'] = sharing(g) if joint else None
    floating=not joint and plan['families'][0]['format']=='BF16'
    if not floating:
        plan['binding_groups'] = plans.reviewed_groups(layout.key)
    plan['weight_map'] = signature(index) if index else None
    for key in ('floating_weights','mtp_deferred','other_embedding_entries','other_embedding_sha256'):
        plan.pop(key,None)
    if not joint and not floating:
        plan['producer_binding'] = plans.producer_binding(layout.key)
    formats = Counter()
    fields = 0
    for f in plan['families']:
        role = f['role']
        layers = list(range(g['num_hidden_layers']))
        if role == 'index_query':
            layers = g['index_source_layer_ids']
        elif role in ('qkv','qsa_index'):
            layers = [i for i,t in enumerate(g['layer_types']) if t!='linear_attention']
        f.update(layers=layers,experts=count if role=='experts' else 1)
        f['weights'] = len(layers)*f['experts']*len(f['components'])
        formats[f['format']] += f['weights']
        parts = ['weight'] if floating else ['weight','weight_scale','weight_offset']
        if f['format']=='W4A8_DYNAMIC':
            parts.append('scale_bias')
        entries = []
        if index is not None or quant is not None:
            require(f['weights']*len(parts) <= max(len(index or {}),len(quant or {})), 'INCOMPLETE_FAMILY:'+role)
            for i in layers:
                for expert in range(f['experts']):
                    prefix = f['checkpoint_prefix'].format(layer=i,expert=expert)
                    for part in f['components']:
                        for field in parts:
                            key = prefix+part+'.'+field
                            if quant is not None:
                                require(quant.get(key)==('FLOAT' if floating else f['format']), 'QUANT_FIELD:'+key)
                            if index is not None:
                                require(key in index, 'CHECKPOINT_FIELD:'+key)
                                entries.append((key,index[key]))
        f.update(indexed_keys=len(entries),key_to_shard_sha256=signature(entries) if entries else None)
        fields += len(entries)
    if floating:
        plan.update(floating_weights=sum(formats.values()),formats=dict(formats),indexed_dynamic=0)
    else:
        plan.update(dynamic_weights=sum(formats.values()),formats=dict(formats),indexed_dynamic=fields)
    return fields if index is not None else None


def patch_headers(folder, index):
    """Read shapes from safetensors headers only. No pickle, model import or tensor IO."""
    import json
    candidates = ('patch_embed.proj.weight','conv1_linear.weight')
    shards = {v for k,v in (index or {}).items() if k.endswith(candidates)}
    files = (folder / name for name in sorted(shards)) if index else folder.glob('*.safetensors')
    for path in files:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
            continue
        with path.open('rb') as stream:
            n = int.from_bytes(stream.read(8),'little')
            require(0<n<=min(100_000_000,path.stat().st_size-8),'PATCH_HEADER')
            fields = json.loads(stream.read(n))
        for key,field in fields.items():
            if key.endswith(candidates):
                yield key.removesuffix('.weight'),len(field['shape'])
