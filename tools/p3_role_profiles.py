"""Validation requests for all existing semantic roles, from sealed c22 inputs."""
import json,hashlib
from pathlib import Path

NATIVE_SHA='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'

def configure_kv_window(args,shell,names,*,model='qwen38'):
    # MLA has no ordinary full-attention page group. Its frozen KV negatives
    # must still reach admission, but cannot install the full-attention-only
    # engine barrier merely because those negative names are in the queue.
    if model=='v2lite':return args,shell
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

def configure(root,records,registry,*,window_policy=False,selected_names=None,kv_batch=False):
    from p3_request_originals import validation_files
    from fault_injection.b3.recipes import recipe
    from dcatpfi_tools.b3_validation_requests import ValidationRequests
    sealed=validation_files(Path(__file__).resolve().parent)
    profiles=json.loads(sealed['validation.json'])['profiles']
    for profile in profiles.values():profile.pop('recovery_check',None)
    (Path(root)/'c22-original-manifests-review.json').write_text(sealed['c22-original-manifests-review.json'])
    if selected_names is None or 'rope.position_clip' in selected_names:
        for name in ('rope8k-tokenize-request.json','rope8k-tokenize-original.json','rope8k-original.json'):
            (Path(root)/name).write_text(sealed[name])
    else:
        profiles.pop('8k',None)
    if window_policy:
        for profile in profiles.values():profile["recovery_check"]="engineering_observed_clean"
    mapping={}
    for name,entry in registry.items():
        definition,_=recipe(name)
        mapping[name]=('vision' if definition['scope']=='vision.patch_conv3d' else
            'b8' if entry['public_name']=='quant.batch_scale_crowding' else
            '8k' if entry['public_name']=='rope.position_clip' and '8k' in profiles else 'text')
    if kv_batch:
        assert selected_names and set(selected_names)<= {'kv.key_quant.int4.head_post','kv.key_quant.int4.token_post','kv.key_quant.fp8_coarse.token_post'},'C2_KV_BATCH_EXPLICIT_SCOPE'
        for name,entry in registry.items():
            if entry['public_name'] in selected_names:
                definition,_=recipe(name)
                assert definition['kind']=='kv' and definition['handler']=='key_quant'
                mapping[name]='b8'
        assert len(profiles['b8']['request']['prompt'])==8,'C2_KV_BATCH_REQUESTS'
    value=dict(schema='dcat.inject-validation.v1',profiles=profiles,recipes=mapping)
    path=Path(root)/'validation.json';path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8',newline='\n')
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


HCCL_SHA = '379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17'
HCCL_RELATIVE = 'b3-pilot-minimal-r1-20261205/candidates/full-c22/native/libb3_hccl_quant.so'

def configure_native_collective(shell,selected_names,library,actual_sha):
    """Preload only in a dedicated Native trial; all mixed/ordinary queues unchanged."""
    if selected_names != ['comm.allreduce_quant.native']:return shell,[]
    assert actual_sha==HCCL_SHA,'HCCL_ARTIFACT_CHANGED'
    library=Path(library)
    assert library.is_absolute() and library.name=='libb3_hccl_quant.so','HCCL_LIBRARY_PATH'
    marker='exec python -P -m dcatpfi_tools.b3_serve "$@"'
    assert shell.count(marker)==1,'HCCL_SERVICE_ENTRY_REQUIRED'
    exports=('export DCAT_B3_HCCL_LIBRARY=/native-hccl/libb3_hccl_quant.so DCAT_B3_HCCL_SHA256='+HCCL_SHA+'\n'
             'export LD_PRELOAD=/native-hccl/libb3_hccl_quant.so DCAT_B3_HCCL_AUDIT_DIR=/evidence DCAT_B3_HCCL_ENTRY_AUDIT=1\n')
    return shell.replace(marker,exports+marker),[str(library.parent)+':/native-hccl:ro']
