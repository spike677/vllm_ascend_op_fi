"""Configure every internal recipe behind each requested public visual name."""
from fault_injection.b3.entry_contract_catalog import REGISTRY

def validation_config(first,names):
    request=dict(first);request.pop('return_token_ids',None)
    selected={name:'vision' for name,definition in REGISTRY['recipes'].items() if definition['public_name'] in names}
    if {REGISTRY['recipes'][name]['public_name'] for name in selected}!=set(names):raise ValueError('VISION_VALIDATION_PUBLIC_NAME_MISSING')
    return dict(schema='dcat.inject-validation.v1',profiles={'vision':dict(endpoint='chat',timeout_seconds=120,request=request)},recipes=selected)
