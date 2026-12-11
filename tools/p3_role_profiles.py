"""Validation requests for all existing semantic roles, from sealed c22 inputs."""
import json,hashlib
from pathlib import Path

NATIVE_SHA='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'

def configure_kv_window(args,shell,names):
    if names is None or any(name.startswith('kv.') for name in names):
        args=list(args)+['--no-async-scheduling']
        shell=shell.replace('export DCAT_B3_AUTHORITY=', 'export DCAT_B3_KV_ENGINE=1\nexport DCAT_B3_AUTHORITY=')
    return args,shell

def merge_provenance(path,previous):
    current=json.loads(path.read_bytes())
    merged=dict(previous)
    for key,value in current.items():
        old=merged.get(key,{})
        assert 'sha256' in value and (not old or old['sha256']==value['sha256']),'C22_MANIFEST_IDENTITY_DRIFT'
        assert all(old[k]==value[k] for k in old.keys()&value.keys()),'C22_MANIFEST_METADATA_DRIFT'
        merged[key]=dict(old,**value)
    path.write_text(json.dumps(merged,indent=2)+'\n')
    return merged

def configure(root,records,registry,*,window_policy=False,selected_names=None):
    from contract_b_sampling_cases import originals as sampling_originals
    from contract_b_vision_originals import originals as vision_originals
    from contract_b_vision_validation import validation_config
    from fault_injection.b3.recipes import recipe
    from dcatpfi_tools.b3_validation_requests import ValidationRequests
    provenance=Path(root)/'c22-original-manifests-review.json'
    previous=json.loads(provenance.read_bytes()) if provenance.exists() else {}
    samples=sampling_originals();previous=merge_provenance(provenance,previous)
    visual=vision_originals();previous=merge_provenance(provenance,previous)
    text=dict(samples['sampling.noise_bias']['requests'][0]);text.pop('return_token_ids',None)
    vision=validation_config(visual['vision.compute_precision']['requests'][0],['vision.compute_precision'])['profiles']['vision']
    batch=dict(records['quant.batch_scale_crowding']['requests'][0]);batch.pop('return_token_ids',None)
    profiles=dict(text=dict(endpoint='completion',timeout_seconds=120,request=text),vision=vision,
        b8=dict(endpoint='completion',timeout_seconds=120,request=batch))
    if selected_names is None or 'rope.position_clip' in selected_names:
        from contract_b_quant_cases import originals as read_originals
        sealed=read_originals(('rope.position_clip',),{'rope.position_clip'})['rope.position_clip']
        merge_provenance(provenance,previous)
        long_request=dict(sealed['requests'][0]);long_request.pop('return_token_ids',None)
        import contract_readonly_window as w
        token_dir=w.BASE/'v11-contracts-20261207/rope-preparation'
        token_request=json.loads((token_dir/'tokenize-request.json').read_bytes())
        token_raw=(token_dir/'tokenize-response.json').read_bytes()
        assert hashlib.sha256(token_raw).hexdigest()=='0f94b041fd3cc4240568c9891e626c8bdec62963a160beb68782817ff999c551','ROPE_SEALED_TOKEN_SHA'
        token_reply=json.loads(token_raw)
        assert token_request==dict(model=long_request['model'],prompt=long_request['prompt'],add_special_tokens=True),'ROPE_SEALED_TOKEN_REQUEST'
        assert token_reply['count']==len(token_reply['tokens']) and 4096<token_reply['count']<=8184,'ROPE_SEALED_TOKEN_RANGE'
        long_request['prompt']=token_reply['tokens']
        profiles['8k']=dict(endpoint='completion',timeout_seconds=120,request=long_request)
        (Path(root)/'rope8k-tokenize-request.json').write_text(json.dumps(token_request,indent=2)+'\n')
        (Path(root)/'rope8k-tokenize-original.json').write_bytes(token_raw)
        (Path(root)/'rope8k-original.json').write_text(json.dumps(sealed,indent=2)+'\n')
    if window_policy:
        for profile in profiles.values():profile["recovery_check"]="engineering_observed_clean"
    mapping={}
    for name,entry in registry.items():
        definition,_=recipe(name)
        mapping[name]=('vision' if definition['scope']=='vision.patch_conv3d' else
            'b8' if entry['public_name']=='quant.batch_scale_crowding' else
            '8k' if entry['public_name']=='rope.position_clip' and '8k' in profiles else 'text')
    value=dict(schema='dcat.inject-validation.v1',profiles=profiles,recipes=mapping)
    path=Path(root)/'validation.json';path.write_text(json.dumps(value,indent=2)+'\n')
    digest=hashlib.sha256(path.read_bytes()).hexdigest();plans=ValidationRequests(path,digest,None)
    for name in mapping:plans.plan(name)
    return digest


def verify_long_prompt(root,request):
    config=json.loads((Path(root)/'validation.json').read_bytes())
    if '8k' not in config['profiles']:return
    body=config['profiles']['8k']['request']
    token_request=json.loads((Path(root)/'rope8k-tokenize-request.json').read_bytes())
    reply=request('/tokenize',token_request,timeout=60)
    (Path(root)/'rope8k-tokenize.json').write_text(json.dumps(reply,indent=2)+'\n')
    count=reply['count']
    assert type(count) is int and 4096<count and count+body['max_tokens']<=8192,'ROPE_CLIP_THRESHOLD_OR_CONTEXT_NOT_MET'
    assert len(reply['tokens'])==count,'ROPE_TOKENIZE_COUNT_MISMATCH'
    assert reply['tokens']==body['prompt'],'ROPE_TOKENIZER_IDENTITY_DRIFT'
