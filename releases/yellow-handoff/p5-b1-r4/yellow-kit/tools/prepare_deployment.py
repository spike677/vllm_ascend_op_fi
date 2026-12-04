"""Create private deployment configuration; no authority or service is started."""
import argparse,hashlib,json,os
from pathlib import Path

def prepare(release,output,profile,cards,source,port):
    release=Path(release).resolve();output=Path(output).resolve()
    if output.exists():raise ValueError('NEW_PRIVATE_CONFIGURATION_DIRECTORY_REQUIRED')
    card_ids=[int(x) for x in cards.split(',')]
    if len(card_ids)!=2 or len(set(card_ids))!=2 or any(c<0 for c in card_ids):raise ValueError('EXPLICIT_TWO_PHYSICAL_CARDS_REQUIRED')
    if source not in ('BLUE_COMBINATION','YELLOW_DEDICATED_INSTANCE'):raise ValueError('DEPLOYMENT_SOURCE_REQUIRED')
    if not 1024<=port<=65535:raise ValueError('PORT_RANGE')
    from dcatpfi_tools.serving_config import descriptors_for
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import validate
    path=release/'registration/formal-registry.json';raw=path.read_bytes();document=json.loads(raw);validate(document)
    rows=json.loads((release/'demo/typical-rows.json').read_bytes())['rows']
    names=list(dict.fromkeys(r['mechanism'] for r in rows if r.get('mechanism') and r['profile']==profile))
    if not names:raise ValueError('PROFILE_NOT_IN_REVIEWED_DEMO')
    descriptors_for(names,profile)
    filenames=dict(postwrite='libdcat_postwrite.so',hccl_quant='libblue_hccl_quant.so',hccl_observe='libhccl_observe.so')
    for key,name in filenames.items():
        if hashlib.sha256((release/'native'/name).read_bytes()).hexdigest()!=document['native_sha256'][key]:raise ValueError('NATIVE_SHA_MISMATCH:'+key)
    actions=['install_formal_l3','install_persistent_runtime','register_persistent_site','register_external_site','configure_product_profiles','product_binding_rpc','optional_effect_measurement']
    actions+=['qwen38.'+n for n in ('bootstrap','configure','select','audit','formal_audit','capture_start','capture_stop','boundary','canary_start','canary_end','finish','environment_audit','cleanup')]
    digest=hashlib.sha256(raw).hexdigest()
    policy=dict(schema='demoncat.deployment.policy.v1',source=source,operators={'product-acceptance':actions,'v2-example':actions},product_operator='product-acceptance',persistent_operator='v2-example',physical_cards=card_ids,registry=dict(path='/release/registration/formal-registry.json',expected_sha256=digest,native_paths={k:'/release/native/'+n for k,n in filenames.items()}))
    host=dict(mechanisms=names,profile=profile,registry_path=str(path),registry_sha256=digest,api_base='http://127.0.0.1:'+str(port),served_model_name='acceptance',operator='product-acceptance',persistent_operator='v2-example',native_library=policy['registry']['native_paths']['postwrite'],native_sha256=document['native_sha256']['postwrite'])
    if profile=='vision_deterministic_64_tokens4':
        image=release/'demo/image.png';host.update(image_path=str(image),image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
    output.mkdir(parents=True,mode=0o700)
    files={}
    for name,value in (('startup-policy.json',policy),('host-config.json',host)):
        dest=output/name;data=(json.dumps(value,indent=2)+'\n').encode();dest.write_bytes(data);dest.chmod(0o600);files[name]=hashlib.sha256(data).hexdigest()
    result=dict(status='CONFIGURATION_ONLY_NOT_STARTED',profile=profile,source=source,physical_cards=card_ids,files=files,qualification_granted=False,note='Mount startup-policy.json read-only at /startup-policy.json and release read-only at /release; use manual vllm serve then dcatpfi-host commands.')
    (output/'configuration.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('release','output','profile','cards','source'):p.add_argument('--'+n,required=True)
    p.add_argument('--port',type=int,default=18947)
    print(json.dumps(prepare(**vars(p.parse_args())),ensure_ascii=False))
