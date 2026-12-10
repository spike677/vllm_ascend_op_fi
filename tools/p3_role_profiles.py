"""Validation requests for all existing semantic roles, from sealed c22 inputs."""
import json,hashlib
from pathlib import Path

NATIVE_SHA='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'

def configure(root,records,registry,*,window_policy=False):
    from contract_b_sampling_cases import originals as sampling_originals
    from contract_b_vision_originals import originals as vision_originals
    from contract_b_vision_validation import validation_config
    from fault_injection.b3.recipes import recipe
    from dcatpfi_tools.b3_validation_requests import ValidationRequests
    samples=sampling_originals();visual=vision_originals()
    text=dict(samples['sampling.noise_bias']['requests'][0]);text.pop('return_token_ids',None)
    vision=validation_config(visual['vision.compute_precision']['requests'][0],['vision.compute_precision'])['profiles']['vision']
    batch=dict(records['quant.batch_scale_crowding']['requests'][0]);batch.pop('return_token_ids',None)
    profiles=dict(text=dict(endpoint='completion',timeout_seconds=120,request=text),vision=vision,
        b8=dict(endpoint='completion',timeout_seconds=120,request=batch))
    if window_policy:
        for profile in profiles.values():profile["recovery_check"]="engineering_observed_clean"
    mapping={}
    for name,entry in registry.items():
        definition,_=recipe(name)
        mapping[name]='vision' if definition['scope']=='vision.patch_conv3d' else 'b8' if entry['public_name']=='quant.batch_scale_crowding' else 'text'
    value=dict(schema='dcat.inject-validation.v1',profiles=profiles,recipes=mapping)
    path=Path(root)/'validation.json';path.write_text(json.dumps(value,indent=2)+'\n')
    digest=hashlib.sha256(path.read_bytes()).hexdigest();plans=ValidationRequests(path,digest,None)
    for name in mapping:plans.plan(name)
    return digest
