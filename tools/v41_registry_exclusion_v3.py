"""A missing registered model is an environment failure, not a model graph."""
import hashlib
import json
from p3_static_registry import upstream_registry,ascend_overrides
from prepare_p3_static_sources import SOURCE,LOCAL
from generate_p3_framework_read_rules import IMAGES


def registry_proof(config):
    architecture='DeepseekV41ForCausalLM'
    assert config['architectures']==[architecture] and not config.get('auto_map')
    manifest=json.loads((LOCAL/'026'/'manifest.json').read_bytes())['files']
    # Read both actual registries. No model module, weight or remote code runs.
    names=('vllm/model_executor/models/registry.py','vllm_ascend/models/__init__.py')
    evidence=[];texts=[]
    for name in names:
        raw=(SOURCE/'026'/name).read_bytes();h=hashlib.sha256(raw).hexdigest()
        expected=manifest[name] if isinstance(manifest,dict) else next(x['sha256'] for x in manifest if x['path']==name)
        if isinstance(expected,dict):expected=expected['sha256']
        assert h==expected,'V41_REGISTRY_SOURCE_DRIFT'
        evidence.append(dict(path=name,sha256=h));texts.append(raw.decode('utf8'))
    upstream=upstream_registry(texts[0]);overrides,gaps=ascend_overrides(texts[1])
    assert not gaps,'V41_REGISTRY_DYNAMIC_REGISTRATION_UNRESOLVED'
    assert architecture not in upstream and all(x['architecture']!=architecture for x in overrides),'V41_ARCHITECTURE_NOW_REGISTERED'
    return dict(status='ENVIRONMENT_ARCHITECTURE_UNAVAILABLE',image_digest=IMAGES['026'],architecture=architecture,
        evidence=evidence,registered_upstream=len(upstream),registered_ascend=len(overrides),
        scope='captured upstream registry plus ascend_model plugin only; no external registration plugins, remote code or HF backend override',
        model_graph=None,model_executed=False,qualification_granted=False)


def predict_unavailable(contract,proof,predict,adapters):
    from framework_analysis.composition_v3 import CONDITIONS
    reason='The declared 0.26 native vLLM/Ascend registry has no DeepseekV41ForCausalLM implementation.'
    facts=dict(public_name=contract['public_name'],internal_name=contract['internal_name'],composition_patterns=contract['composition_patterns'],
        conditions={key:dict(state='ABSENT',reason=reason,decisive_fact=proof['scope'],evidence=proof['evidence'],confidence='HIGH') for key in CONDITIONS},unresolved_dynamic_branches=[])
    result=predict(facts,adapters,fidelity=contract['fidelity'])
    assert result['state']=='EXPECTED_CLOSED'
    return dict(result,contract_id=contract['id'],coverage='ENVIRONMENT_PREREQUISITE_NOT_FAULT_IMPLEMENTATION',selection=contract.get('selection'),
        environment_proof=proof,runtime_requirement='A registered architecture is required before any model object or fault boundary exists.')
