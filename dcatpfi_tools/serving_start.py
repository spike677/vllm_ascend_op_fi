"""Start the installed trusted host against an independently started vLLM service."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import urllib.error
import urllib.parse
import base64


BATCH_CANARY_PROMPTS=(
    'What is 2 + 2? Reply with only the number.',
    'Sort 3, 1, 2 in ascending order. Reply with only the numbers.',
    'What is 8 + 10? Reply with only the number.',
    'Reverse the letters in cat. Reply with only the reversed word.',
    'How many even integers are there from 1 through 16 inclusive? Reply with only the number.',
    'How many even integers are there from 1 through 18 inclusive? Reply with only the number.',
    'How many even integers are there from 1 through 20 inclusive? Reply with only the number.',
    'How many even integers are there from 1 through 22 inclusive? Reply with only the number.')


def sampling_settings(sampling=None):
    settings=dict(temperature=0,seed=42,max_tokens=4,min_tokens=4,ignore_eos=True)
    if sampling is not None:
        settings.update(sampling,return_token_ids=True,return_tokens_as_token_ids=True)
        if settings['max_tokens']<4:settings['min_tokens']=settings['max_tokens']
        if settings['max_tokens']>4:settings.pop('min_tokens',None);settings['ignore_eos']=False
    return settings


def serial_canaries(send, prompts):
    """Trusted internal tuple only; user prompt lists remain one real batch."""
    if type(prompts) is not tuple or not 2<=len(prompts)<=8 or any(type(p)is not str or not p for p in prompts):
        raise ValueError('HOST_BATCH_SERIAL_CANARY_GROUP_REQUIRED')
    return [send(prompt) for prompt in prompts]


def batch_canary_tokens(captured, expected, *, ranks=2):
    if type(ranks)is not int or ranks<1 or type(captured)is not list or len(captured)!=ranks or any(type(rows)is not list or len(rows)!=expected for rows in captured):
        raise ValueError('HOST_BATCH_CANARY_RANK_OR_COUNT_MISMATCH')
    groups=[[r['tokens'] for r in rows] for rows in captured]
    if any(group!=groups[0] for group in groups):raise ValueError('HOST_CANARY_RANK_MISMATCH')
    if any(type(t)is not list or len(t)<2 or any(type(x)is not int or x<0 for x in t) for t in groups[0]):
        raise ValueError('HOST_BATCH_ACTUAL_TOKEN_GROUP_REQUIRED')
    if len({tuple(t) for t in groups[0]})!=expected:raise ValueError('HOST_BATCH_DISTINCT_CANARIES_REQUIRED')
    return groups[0]


class HTTPExecutor:
    def __init__(self,base):
        parsed=urllib.parse.urlsplit(base)
        if parsed.scheme!='http' or parsed.hostname not in ('127.0.0.1','localhost','::1'):
            raise ValueError('PRIVATE_LOCAL_WORKER_CONTROL_REQUIRED')
        self.base=base.rstrip('/')
    def get(self,path,timeout=120):
        with urllib.request.urlopen(self.base+path,timeout=timeout) as response:return json.load(response)
    def post(self,path,payload,timeout=900):
        request=urllib.request.Request(self.base+path,data=json.dumps(payload).encode(),
                                       headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=timeout) as response:return json.load(response)
        except urllib.error.HTTPError as error:
            body=error.read(65537)
            raise RuntimeError('HTTP_REQUEST_FAILED:'+json.dumps(dict(path=path,status=error.code,
                body=body[:65536].decode('utf8',errors='replace'),body_truncated=len(body)>65536))) from error
    def collective_rpc(self,method,*,args=(),kwargs=None,timeout=120):
        observation=getattr(self,'observations',None)
        if observation:
            action=args[0] if args and isinstance(args[0],str) else (kwargs or {}).get('action','')
            observation.event('Worker RPC:'+str(method)+':'+str(action)[:160])
        reply=self.post('/collective_rpc',dict(method=method,args=args,kwargs=kwargs or {},timeout=timeout),timeout=timeout+30)
        return reply['results'] if isinstance(reply,dict) and 'results' in reply else reply


def run(config, root):
    from .serving import serve
    from .serving_config import descriptors_for
    root=Path(root);root.mkdir(parents=True,exist_ok=False,mode=0o700)
    socket_root=root/'sockets';socket_root.mkdir(mode=0o700)
    names=config['mechanisms'];descriptors_for(names,config['profile'])
    raw=Path(config['registry_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=config['registry_sha256']:raise ValueError('HOST_REGISTRY_SHA_MISMATCH')
    document=json.loads(raw);(root/'formal-registry.json').write_bytes(raw)
    ex=HTTPExecutor(config['api_base']);operator=config['operator'];persistent_operator=config['persistent_operator']
    visual=config['profile']=='vision_deterministic_64_tokens4'
    batch=config['profile']=='text_1024_batch8_tokens4'
    image=None
    if visual:
        image_bytes=Path(config['image_path']).read_bytes()
        if hashlib.sha256(image_bytes).hexdigest()!=config['image_sha256']:raise ValueError('HOST_IMAGE_SHA_MISMATCH')
        image='data:image/png;base64,'+base64.b64encode(image_bytes).decode('ascii')
    tp=config.get('tensor_parallel_size',2)
    if type(tp)is not int or tp<1:raise ValueError('HOST_TP_SIZE_INVALID')
    def control(action,payload,principal):
        # A full-profile configure checks every live target and board identity.
        # Keep ordinary control deadlines unchanged; no retries or checks skipped.
        rows=ex.collective_rpc('demoncat_deployment_control',args=(action,payload,principal),
                               timeout=600 if action=='configure' else 120)
        if type(rows) is not list or len(rows)!=tp:raise ValueError('HOST_ALL_RANK_CONTROL_REQUIRED')
        if any(isinstance(r,dict) and r.get('status')=='REFUSED' for r in rows):
            from .scheduler_control import DeploymentControlRefused
            raise DeploymentControlRefused(action,rows,tp)
        return rows
    def suite(action,**options):return control(action,options,operator)
    def persistent(action,options=None):return control(action,options or {},persistent_operator)
    from .observations import Observations
    observations=Observations(root);observations.event('vLLM API 已就绪',profile=config['profile'])
    print('vLLM API 已就绪；profile='+config['profile'],flush=True)
    ex.observations=observations
    from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import MEASURED,policy
    recovery_protocol=policy(config.get('recovery_protocol',MEASURED))
    state=dict(pending=0,uncertain=0,observations=observations,direct_api=recovery_protocol==MEASURED,
               api_base=config['api_base'],served_model_name=config['served_model_name'],tp=tp)
    if state['direct_api']:
        from .scheduler_control import SchedulerControl
        state['scheduler_control']=SchedulerControl(ex)
    def send(prompt,sampling=None):
        if batch and type(prompt)is tuple:
            if sampling is not None:raise ValueError('HOST_BATCH_CANARY_SAMPLING_FIXED')
            return serial_canaries(send,prompt)
        settings=sampling_settings(sampling)
        state['pending']+=1
        try:
            if visual:
                logs=settings.pop('logprobs',None)
                if logs is not None:settings.update(logprobs=True,top_logprobs=logs)
                response=ex.post('/v1/chat/completions',dict(model=config['served_model_name'],**settings,
                    messages=[dict(role='user',content=[dict(type='image_url',image_url={'url':image}),dict(type='text',text=prompt)])]))
                # Preserve all original fields while projecting the common text
                # field needed by the existing measurement interface.
                for choice in response['choices']:choice['text']=choice['message']['content']
                observations.completed(response);return response
            response=ex.post('/v1/completions',dict(model=config['served_model_name'],prompt=prompt,**settings))
            observations.completed(response);return response
        except BaseException:state['uncertain']+=1;raise
        finally:state['pending']-=1
    canary='Describe this image briefly.' if visual else 'Explain briefly why the sky appears blue.'
    if batch:canary=BATCH_CANARY_PROMPTS
    suite('capture_start')
    try:send(canary)
    finally:captured=suite('capture_stop')
    if batch:tokens=batch_canary_tokens(captured,len(canary),ranks=tp)
    else:
        if not captured[0] or any([r['tokens'] for r in rank]!=[r['tokens'] for r in captured[0]] for rank in captured):
            raise ValueError('HOST_CANARY_RANK_MISMATCH')
        tokens=captured[0][0]['tokens']
    if batch:(root/'batch-canary-capture.json').write_text(json.dumps(dict(prompts=canary,ranks=captured,protocol='SERIAL_B1_IN_FIXED_ORDER'),indent=2)+'\n')
    ex.collective_rpc('demoncat_persistent_census',args=('start',))
    try:send(canary[0] if batch else canary)
    finally:census=ex.collective_rpc('demoncat_persistent_census',args=('stop',))
    (root/'census.json').write_text(json.dumps(census,indent=2)+'\n')
    configured=suite('configure',mechanisms=names,censuses=census,canary_tokens=tokens,
        native_library=config.get('native_library'),native_sha256=config.get('native_sha256'),
        recovery_protocol=recovery_protocol)
    if sorted(r.get('rank',-1) for r in configured)!=list(range(tp)):raise ValueError('HOST_CONFIGURE_RANKS_MISMATCH')
    from .availability_projection import project
    availability=project([dict(r,configured=r['mechanisms']) for r in configured],mechanisms=names,tp=tp,model_ready=True)
    state['unavailable']={x['mechanism']:x for x in availability['items'] if x['status']=='MECHANISM_NOT_APPLICABLE'}
    from .records import digest
    state['availability_deployment_sha256']=digest([r['deployment'] for r in sorted(configured,key=lambda x:x['rank'])])
    (root/'availability.json').write_text(json.dumps(availability,ensure_ascii=False,indent=2)+'\n')
    names=[n for n in names if n not in state['unavailable']]
    (root/'configured.json').write_text(json.dumps(configured,indent=2)+'\n')
    mode=config.get('mode','PRODUCT_REGISTERED')
    if mode not in ('PRODUCT_REGISTERED','PRODUCT_ACCEPTANCE_ONLY'):raise ValueError('HOST_MODE_UNKNOWN')
    return serve(ex=ex,suite=suite,persistent=persistent,send=send,canary=canary,state=state,root=root,
        socket_root=socket_root,scenario='acceptance' if mode=='PRODUCT_ACCEPTANCE_ONLY' else 'normal',document=document,implementation=document['implementation_sha256'],
        names=names,profile=config['profile'],product_operator=operator,persistent_operator=persistent_operator)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--config-sha256',required=True)
    parser.add_argument('--evidence-root',type=Path,required=True)
    args=parser.parse_args(argv)
    from .service_index import private_path
    private_path(args.config)
    raw=args.config.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=args.config_sha256:raise ValueError('HOST_CONFIG_SHA_MISMATCH')
    run(json.loads(raw),args.evidence_root)


if __name__=='__main__':main()
