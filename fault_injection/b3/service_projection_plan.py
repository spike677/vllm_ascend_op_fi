"""Declared scope of the installed projection contracts. No discovery or writes."""
from functools import lru_cache
from hashlib import sha256
import base64
import json
from pathlib import Path

from .service_catalogue import CONTRACTS, PROJECTION, describe
from .service_quant_roles import UNITS


RESOURCE = 'projection_targets.json'
ROUTED_MODULE = '*.mlp.experts.routed_experts'
FIELDS = {
    'q4': ('layer_types','num_experts','indexer_head_dim','indexer_n_heads','indexer_kv_heads',
           'indexer_compress_ratio','indexer_budget'),
    'v41': ('n_routed_experts','n_shared_experts','q_lora_rank','index_n_heads','index_head_dim',
            'kv_source_layer_ids','index_source_layer_ids','candidate_source_layer_id',
            'candidate_topk_blocks','candidate_block_size','index_topk','compress_ratios',
            'engram_layer_ids','sliding_window'),
}
COMMON = ('num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim',
          'hidden_size','num_experts_per_tok')


def check(ok, reason):
    if not ok:
        raise ValueError('PROJECTION_PLAN_'+reason)


def geometry(model, config):
    from .bindings.adapters import canonical, joint
    model = canonical(model)
    def read(key):
        v = config[key] if isinstance(config,dict) else getattr(config,key)
        return list(v) if isinstance(v,(list,tuple)) else v
    values = {k:read(k) for k in COMMON + FIELDS[model]}
    check(all(type(values[k]) is int and values[k]>0 for k in COMMON), 'MODEL_SHAPE')
    if joint(model):
        n = values['num_hidden_layers']
        values['compress_ratios'] = values['compress_ratios'][:n]
    return values


def contract_rows():
    result = []
    for name, spec in CONTRACTS.items():
        if spec.role != PROJECTION:
            continue
        desc = describe(name)
        unit = UNITS[spec.mode]
        check(spec.persistent == unit.startswith('persistent_'), 'PERSISTENCE')
        result.append(dict(name=name, row=desc['row'], mode=spec.mode, gain=spec.gain,
                           version=spec.version, adapter=spec.role.version, unit=unit,
                           relation=spec.relation, invariant=spec.invariant,
                           recovery=('snapshot_with_readback' if spec.persistent else
                                     'restore_borrowed_codes' if spec.mode=='previous' else
                                     'release_private')))
    check(len(result)==len(UNITS) and {r['mode'] for r in result}==set(UNITS), 'CONTRACT_SET')
    return result


PRODUCER_ADAPTER = 'linear_producer.1'


def producer_binding(model):
    # Validate the wheel registry before resolving any external references.
    from .service_reader_bindings import reader_catalogue
    """Release declaration only. It cannot authorize or prove a call."""
    from .bindings.adapters import adapter_for
    selected = adapter_for(model)
    check(selected and selected.cache == 'separate','PRODUCER_MODEL')
    model = selected.key
    return dict(adapter=PRODUCER_ADAPTER,role=PROJECTION.key,unit='producer',
                model=dict(roles=['qkv','qsa_index'],format='W8A8_DYNAMIC',
                           module_glob='*.self_attn.*',closure='complete_pair'),
                framework=dict(producer='npu_dynamic_quant',consumer=reader_catalogue(model)[PROJECTION.consumer],
                               entries=['prepare_input_for_overlap','apply']),
                hardware=dict(dtype='int8',capability='QWEN4EXP_QSA_HOTPATH'),
                topology=dict(qkv='q_gate_k_v',qsa_index='replicated'))


def reviewed_groups(model):
    """Reviewed adapter order and semantic closures. The manifest grants no runtime access."""
    from .bindings.adapters import adapter_for
    selected = adapter_for(model)
    check(selected, 'GROUP_MODEL')
    if selected.cache == 'separate':
        return [dict(adapter='qsa',roles=['qkv','qsa_index'],formats=['W8A8_DYNAMIC'],
                     exclude='FUSED_PAIR_READER_UNBOUND',
                     joint=dict(modes=['saturation','requant'], reader='joint_qkv_indexer.1',
                                operator='triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out')),
                dict(adapter='expert',roles=['experts'],formats=['W4A8_DYNAMIC'])]
    check(selected.cache == 'joint','GROUP_MODEL')
    return [dict(adapter=role,roles=[role],formats=['W8A8_DYNAMIC'])
            for role in ('query','index_query','shared_gate_up','shared_down','experts')]


def binding_groups(plan):
    """Validate a declared set of adapters, independently of product registration."""
    groups=plan['binding_groups']
    check(type(groups) is list and groups and
          all(type(g) is dict and type(g['adapter']) is str and g['adapter']
              and all(type(g[key]) is list and g[key] and all(type(x) is str and x for x in g[key])
                      for key in ('roles','formats')) for g in groups)
          and len({g['adapter'] for g in groups})==len(groups),'GROUP_ADAPTERS')
    return groups


def branch_axes(plan):
    """Bind the ordered declaration, including readers and formats, before any observations."""
    families={f['role']:f for f in plan['families']}
    groups=binding_groups(plan)
    check(len(families)==len(plan['families'])
          and [r for g in groups for r in g['roles']]==list(families),'GROUP_CLOSURE')
    axes={}
    for group in groups:
        points=[]
        for role in group['roles']:
            family=families[role]
            layers=family['layers']
            check(family['format'] in group['formats'] and family['readers']
                  and all(type(x) is str and x for x in family['readers'])
                  and layers and sorted(set(layers))==layers
                  and all(type(i) is int and 0<=i<plan['geometry']['num_hidden_layers']
                          for i in layers),'GROUP_FAMILY')
            points.extend((role,i) for i in layers)
        axes[group['adapter']]=tuple(points)
    return axes


def validate(doc):
    check(type(doc['version']) is int and doc['version']==1 and doc['purpose']=='binding_inventory'
          and doc['executable'] is False and set(doc['models'])=={'q4','v41'}, 'SCHEMA')
    check(doc['models']['q4'].get('producer_binding')==producer_binding('q4'),'PRODUCER_BINDING')
    for model,plan in doc['models'].items():
        check(plan['model']==model and binding_groups(plan)==reviewed_groups(model),'GROUP_PROFILE')
        branch_axes(plan)
    if 'development' in doc:
        check(set(doc['development'])=={'v41_dummy'},'DEVELOPMENT')
        dev=doc['development']['v41_dummy']
        check(dev['model']=='v41' and dev['scope']=='development_dummy' and dev['weight_map'] is None
              and dev['indexed_dynamic']==0 and set(dev['metadata'])=={'config.json','quant_model_description.json'}
              and all(x['indexed_keys']==0 and x['key_to_shard_sha256'] is None for x in dev['families']),
              'DEVELOPMENT_IDENTITY')
    names = set()
    for actual, expected in zip(doc['contracts'],contract_rows(),strict=True):
        key = actual['public']
        check(type(key) is str and key and key not in names and actual==dict(expected,public=key)
              and type(actual['gain']) is type(expected['gain']), 'CONTRACT')
        names.add(key)
    return doc


def checked_resource(filename):
    """The distribution RECORD pins each declaration just as it pins product code."""
    from dcatpfi_tools.service_install import check_owners

    rel = 'fault_injection/b3/'+filename
    item, = (f for f in check_owners().files or () if f.as_posix()==rel)
    path = Path(item.locate())
    check(not path.is_symlink() and path.resolve()==Path(__file__).resolve().with_name(filename), 'ROOT')
    raw = path.read_bytes()
    digest = sha256(raw)
    check(item.hash and item.hash.mode=='sha256' and item.hash.value==
          base64.urlsafe_b64encode(digest.digest()).decode().rstrip('='), 'RECORD')
    return digest.hexdigest(), json.loads(raw)


@lru_cache(maxsize=1)
def bundled():
    from dcatpfi_tools.b3_public_names import service_public_names

    digest, doc = checked_resource(RESOURCE)
    validate(doc)
    names = service_public_names()
    check(all(names[r['public']]['internal_name']==r['name'] and names[r['public']]['source_rows']==[r['row']]
              for r in doc['contracts']), 'PUBLIC_MAP')
    return digest,doc


def installed():
    """Effective service declaration. Packaging always reads bundled resources."""
    from .service_model_manifest import service
    active=service()
    return (active.release.digest,active.package) if active is not None else bundled()


installed.cache_clear=bundled.cache_clear
installed.cache_info=bundled.cache_info
