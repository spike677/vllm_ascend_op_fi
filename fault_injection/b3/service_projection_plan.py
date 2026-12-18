"""Declared scope of the installed projection contracts. No discovery or writes."""
from functools import lru_cache
from hashlib import sha256
import base64
import json
from pathlib import Path

from .service_catalogue import CONTRACTS, PROJECTION, describe


RESOURCE = 'projection_targets.json'
UNITS = {
    'weight':'persistent_weight', 'weight_scale':'persistent_scale',
    'saturation':'producer', 'shared_int8':'producer', 'requant_scale':'producer',
    'requant':'producer', 'floor_fixed':'producer',
    'previous':'borrowed_input', 'transfer':'consumer_scale',
}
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
    def read(key):
        v = config[key] if isinstance(config,dict) else getattr(config,key)
        return list(v) if isinstance(v,(list,tuple)) else v
    values = {k:read(k) for k in COMMON + FIELDS[model]}
    check(all(type(values[k]) is int and values[k]>0 for k in COMMON), 'MODEL_SHAPE')
    if model=='v41':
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


def validate(doc):
    check(type(doc['version']) is int and doc['version']==1 and doc['purpose']=='binding_inventory'
          and doc['executable'] is False and set(doc['models'])=={'q4','v41'}, 'SCHEMA')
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


@lru_cache(maxsize=1)
def installed():
    """The distribution RECORD pins the resource just as it pins product code."""
    from dcatpfi_tools.service_install import check_owners
    from dcatpfi_tools.b3_public_names import service_public_names

    rel = 'fault_injection/b3/'+RESOURCE
    item, = (f for f in check_owners().files or () if f.as_posix()==rel)
    path = Path(item.locate())
    check(not path.is_symlink() and path.resolve()==Path(__file__).resolve().with_name(RESOURCE), 'ROOT')
    raw = path.read_bytes()
    digest = sha256(raw)
    check(item.hash and item.hash.mode=='sha256' and item.hash.value==
          base64.urlsafe_b64encode(digest.digest()).decode().rstrip('='), 'RECORD')
    doc = validate(json.loads(raw))
    names = service_public_names()
    check(all(names[r['public']]['internal_name']==r['name'] and names[r['public']]['source_rows']==[r['row']]
              for r in doc['contracts']), 'PUBLIC_MAP')
    return digest.hexdigest(),doc
