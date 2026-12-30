"""Structural declarations for explicitly exposed linear and decoder boundaries."""
from ..service_catalogue import COMPUTE_MODES, FLOAT_COMPUTE, TILING_NAMES, PAGE_TILING
import math
from pathlib import Path

from ..service_catalogue import CONTRACTS, ROLES, PREVIOUS_SEED, PCP_NAME
from ..service_projection_plan import check

from .registry import FLOAT_FORMATS

DYNAMIC = 'W8A8_DYNAMIC'
# The physical layouts and first readers are independent of model labels.
PARTS = {
    'q_k_v': (('q_proj', 'k_proj', 'v_proj'), 'qkv_proj'),
    'gate_up': (('gate_proj', 'up_proj'), 'gate_up_proj'),
    'column': (('gate_proj',), 'output_gate_proj'),
    'row': (('o_proj', 'down_proj'), None),
}


def kv_partition(heads, kv, width, ordinal):
    check(all(type(x) is int and x>0 for x in (heads,kv,width)) and type(ordinal) is int
          and 0<=ordinal<width and heads%kv==heads%width==0 and (kv%width==0 or width%kv==0),
          'HEAD_PARTITION')
    repeat=max(1,width//kv)
    n=max(1,kv//width)
    start=(ordinal//repeat)*n
    group=ordinal//repeat*repeat
    return dict(q=heads//width, kv=n, heads=list(range(start,start+n)),
                replicas=list(range(group,group+repeat)))


OPTIONAL = ('sliding_window','qk_scale_factor','output_multiplier','final_logit_softcapping')


def geometry_values(text):
    """Normalize only documented full-attention defaults, on both sides of discovery."""
    get = text.get if isinstance(text,dict) else lambda k,d=None: getattr(text,k,d)
    n = get('num_hidden_layers')
    check(type(n) is int and 0<n,'LAYER_COUNT')
    h,q = get('hidden_size'),get('num_attention_heads')
    d = get('head_dim')
    if d is None:
        check(type(h) is int and type(q) is int and q>0 and h%q==0,'HEAD_DIM')
        d = h//q
    kv = get('num_key_value_heads')
    axis = get('layer_types')
    if axis is None:
        axis = ['full_attention']*n
    window = get('sliding_window')
    if get('use_sliding_window') is False and 'sliding_attention' not in axis:
        window = None
    theta = get('layer_rope_theta')
    if theta is None:
        params = get('rope_parameters') or {}
        base = get('rope_theta') or params.get('rope_theta')
        check(set(axis)=={'full_attention'} and window is None and base is not None,
              'UNKNOWN_PROJECTION_ABI')
        theta = [base]*n
    result = {k:get(k) for k in ('hidden_size','num_attention_heads','intermediate_size',
                                'vocab_size','num_hidden_layers',*OPTIONAL)}
    result.update(sliding_window=window,head_dim=d,num_key_value_heads=q if kv is None else kv,
                  layer_types=axis,layer_rope_theta=theta)
    return result


def validate(doc):
    from ..service_model_manifest import _module, _digest, _name
    from .registry import validate_rules
    validate_rules(doc)
    cfg=doc['layer_roles']
    rules=cfg['roles']
    plan=doc['projection']
    g=plan['geometry']
    roots=doc['paths']['roots']
    n=g['num_hidden_layers']
    check(_name(plan['model'])
          and cfg['root'] in roots and set(cfg)-{'pcp'}=={'root','roles','layer_types'}
          and set(rules)=={r.key for r in ROLES}, 'ROLE_SET')
    check(set(plan)-{'metadata_policy'}=={'geometry','model','scope','binding_groups','families','metadata','weight_target'}
          and isinstance(plan['scope'],str) and plan['scope'].strip() and
          all(k in ('config.json','quant_model_description.json','model.safetensors.index.json')
              and _digest(v) for k,v in plan['metadata'].items()),'RELEASE')
    check(all(type(g[k]) is int and g[k]>0 for k in ('num_hidden_layers','hidden_size',
          'intermediate_size','head_dim','vocab_size'))
          and all(g.get(k) is None or (type(g[k]) in (float,int) and math.isfinite(g[k]) and g[k]>0)
                  for k in OPTIONAL) and (g.get('sliding_window') is None or type(g['sliding_window']) is int),
          'GEOMETRY')
    output = (rules['projection_output'] or {}).get('adapters',[])
    if output:
        check(('softcap' in output)==(g.get('final_logit_softcapping') is not None),'HEAD_SOFTCAP')
    check('sliding_attention' not in g['layer_types'] or g.get('sliding_window') is not None,
          'SLIDING_WINDOW')
    kv_partition(g['num_attention_heads'],g['num_key_value_heads'],1,0)
    check(len(g['layer_types'])==len(g['layer_rope_theta'])==n and
          set(g['layer_types'])<=cfg['layer_types'].keys() and
          all(_name(k) and _name(v) for k,v in cfg['layer_types'].items()) and
          all(type(theta) in (float,int) and math.isfinite(theta) and theta>=0 and
              cfg['layer_types'][kind]==('rotary' if theta else 'global_nope')
              for kind,theta in zip(g['layer_types'],g['layer_rope_theta'])), 'LAYER_TYPES')
    suffix=doc['paths']['suffixes']
    check(len(set(suffix.values()))==len(suffix) and
          doc['paths']['capabilities']=={k:k for k in suffix}, 'FAMILY_REFERENCE')
    by_role={k:group for group in plan['binding_groups'] for k in group['roles']}
    fmt=plan['families'][0]['format']
    check(fmt in (DYNAMIC,'BF16',*FLOAT_FORMATS) and all(group['formats']==[fmt] for group in plan['binding_groups']),
          'LINEAR_FORMAT')
    for f in plan['families']:
        role=f['role']
        check(f['partition'] in PARTS,'PARTITION')
        parts,leaf=PARTS[f['partition']]
        name=suffix[role].rsplit('.',1)[-1]
        adapter='packed_dynamic_linear' if len(f['components'])>1 else 'single_dynamic_linear'
        if fmt=='BF16':
            adapter='bf16_linear'
        check((name==leaf and tuple(f['components'])==parts if leaf else
               name in parts and f['components']==[name]) and f['layers']==list(range(n))
              and by_role[role]['adapter']==adapter and f['format']==fmt and
              f['readers']==[rules['projection']['reader']], 'PROJECTION_READER')
    target=plan['weight_target']
    check(set(target)=={'role','layer'} and target['role'] in by_role and
          type(target['layer']) is int and 0<=target['layer']<n,'WEIGHT_TARGET')
    rule=rules['projection']
    if rule and 'status' not in rule:
        check(rule['path'] in by_role and (fmt not in FLOAT_FORMATS or FLOAT_FORMATS[fmt] in rule['adapters'])
              and set(rule['adapters'])-set(FLOAT_FORMATS.values())=={g['adapter'] for g in by_role.values()},
              'PROJECTION_BRANCHES')


def applicability(doc, name, *, pcp_size=1):
    if name==PCP_NAME:
        from .topology import restore_rule
        if restore_rule(doc) is None:
            return 'not_applicable','ROLE_ABSENT'
        return ('candidate',None) if pcp_size>1 else ('not_applicable','PCP_NOT_ENABLED')
    if pcp_size>1:
        # These readers need the original, unpartitioned token-to-request map.
        return 'not_applicable','PCP_LOCAL_ROWS'
    c=CONTRACTS[name]
    rule=doc['layer_roles']['roles'][c.role.key]
    if rule is None:
        return 'not_applicable','ROLE_ABSENT'
    if 'status' in rule:
        return rule['status'],rule['reason']
    if name in TILING_NAMES and not set(rule['adapters']).intersection(
            ('standard_attention_denominator','direct_attention_denominator')):
        adapters=rule['adapters']
        if name==PAGE_TILING:
            return 'not_applicable', ('KERNEL_FIXED_BLOCK_SIZE_128' if 'qsa_denominator' in adapters
                                      else 'SPARSE_PAGE_TILING_UNPROVEN')
        if 'mla_denominator' not in adapters:
            return 'not_applicable','SPARSE_QUERY_PARTITION_UNPROVEN'
    if c.role.key=='projection' and set(rule['adapters']) & {'bf16_linear','qsa_bf16'} and c.mode not in ('previous',*FLOAT_COMPUTE):
        return 'not_applicable','INTEGER_PROJECTION_REQUIRED'
    if c.mode in COMPUTE_MODES and not any(
            f['format'] in ('BF16','W8A8_DYNAMIC') for f in doc['projection']['families']):
        return 'not_applicable','LINEAR_COMPUTE_FORMAT'
    if c.role.key=='image_patches' and 'patch_linear' in rule['adapters'] and c.mode not in (
            'image_previous','patch_input_e4m3fn'):
        return 'not_applicable','CONV3D_GEOMETRY_REQUIRED'
    if name==PREVIOUS_SEED:
        return 'not_applicable','HISTORICAL_VARIANT'
    return 'candidate',None


def catalogue(doc, *, pcp_size=1):
    return {n:dict(status=state,reason=reason,role=c.role.key)
            for n,c in CONTRACTS.items() if n!=PREVIOUS_SEED
            for state,reason in (applicability(doc,n,pcp_size=pcp_size),)}


def projection_paths(doc):
    plan=doc['projection']
    for f in plan['families']:
        for i in f['layers']:
            yield f, i, '.'.join((doc['layer_roles']['root'],str(i),doc['paths']['suffixes'][f['role']]))


def check_checkpoint(index, descriptions, layers, *, dynamic=True):
    """ModelSlim implementations differ in whether missing V is silently accepted."""
    count=0
    for i in range(layers):
        for component in ('q_proj','k_proj','v_proj','gate_proj','o_proj','up_proj','down_proj','mlp.gate_proj'):
            leaf=component.rsplit('.',1)[-1]
            mlp=component in ('up_proj','down_proj','mlp.gate_proj')
            path=f'language_model.layers.{i}.'+('mlp.' if mlp else 'self_attn.')+leaf
            if dynamic:
                label=path if not mlp or leaf=='down_proj' else path.rsplit('.',1)[0]+'.gate_up_proj'
                check(descriptions.get(label+'.weight')==DYNAMIC,'DYNAMIC_DESCRIPTION:'+label)
            for field in (('weight','weight_scale','weight_offset') if dynamic else ('weight',)):
                key='model.'+path+'.'+field
                check(key in index and type(index[key]) is str and Path(index[key]).name==index[key]
                      and index[key].endswith('.safetensors'),'CHECKPOINT_FIELD:'+key)
                count+=1
    return count


def verify_model(doc, model):
    from ..service_projection_binding import metadata_observed
    plan=doc['projection']
    text=model.hf_text_config
    declared=plan['geometry']
    if declared.get('sliding_window') is None and getattr(text,'use_sliding_window',None) is not False:
        check(getattr(text,'sliding_window',None) is None,'MODEL_GEOMETRY')
    actual=geometry_values(text)
    for key in declared.keys() | set(OPTIONAL):
        expected=declared.get(key)
        value=actual[key] if key in actual else getattr(text,key,None)
        if key in OPTIONAL and expected is None:
            if key in ('output_multiplier','qk_scale_factor') and value==1 and type(value) in (int,float):
                continue
            check(value is None,'MODEL_GEOMETRY')
        else:
            check(value==expected and type(value) is not bool,'MODEL_GEOMETRY')
    return metadata_observed(model.model,plan['metadata'])


def explain(result,c):
    descriptions={
        'shared_gate': ('Dense SwiGLU 前截短 Gate 精度，保留 Up 半区','只改私有 Gate，不改源操作数及 Up'),
        'mlp_output': ('移除选中行在残差读者处的 MLP 贡献','保留残差输入与其他行'),
        'residual_destination': ('在标准残差加法前代理注意力目的行错误','只改私有残差的可容纳前缀'),
        'projection_output': ('本地词表投影首列写正无穷，核对汇聚与声明的最终输出','保留权重及其他词表列'),
        'norm': (c.relation,'只修改声明的归一化输出副本，保留权重、其他读者和残差'),
        'matmul_inputs': ('在目标 BF16 矩阵乘前分块构造抵消输入','只改私有的乘法实参'),
    }
    if c.role.key in descriptions and c.mode!='fp16_overflow':
        result['relation'],result['invariant']=descriptions[c.role.key]
        result['timing']=result['consumer']
    if c.mode=='previous_scale':
        result.update(timing='逐个独立量化读者在矩阵乘前选择本请求上一位置的原尺度',
                      metric='分别核对有效行、真实尺度变化、跨步连续性和释放')
    if c.mode=='previous' and result['consumer']=='linear':
        result.update(relation='同一序列末行使用上一行浮点输入',invariant='私有副本，不改门控与残差输入',
                      timing='BF16 Linear 读取前',restore='撤销包装并释放私有副本')
