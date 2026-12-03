"""Large-service formal CLI proof. No model mutation outside product providers."""
import json,threading,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run(*,ex,suite,persistent,send,canary,state,root):
    from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
    from shared_profile_sites import config_for,serial_descriptors
    from shared_profile_control import persistent_factories
    from dcat_smoke import run as cli_run
    names=['18.api_half','external.row14_int8_token_post']
    descriptors=serial_descriptors(names,persistent_factories(),'text_1024_tokens4')
    results=[];sampling=dict(max_tokens=6,min_tokens=6,logprobs=5)
    prompt='Explain briefly how rain forms in clouds.'
    for name in names:
        suite('select',mechanism=name);config=config_for(name,descriptors[name]);persist=name.startswith('external.row14_')
        if persist:
            def canary_run():
                persistent('canary_start');send(canary);return persistent('canary_end')
            gate=PersistentIngress(validate_request=lambda r:None if set(r)=={'tokens'} and type(r['tokens']) is int and 0<r['tokens']<8192 else 'FORMAL_REQUEST_OUTSIDE_SERVICE',
                drain_backend=lambda **kw:dict(inflight=state['pending']+state['uncertain'],pending_submissions=state['pending'],aborts_completed=state['uncertain']==0))
            client=PersistentProductClient(ex,config,operator='v2-example',ingress=gate,run_canary=canary_run,canary_request={'tokens':4},
                control_boundary=lambda owner,snapshot:persistent('boundary',dict(owner=owner,snapshot=snapshot)),timeout=120)
        else:client=ProductClient(ex,config,profile=name,operator='product-acceptance',run_canary=lambda:send(canary),drain=lambda:None,timeout=120)
        baseline=send(prompt,sampling);client.attach()
        lock=threading.Lock();observed=dict(active=0,maximum=0,events=[]);barrier=threading.Barrier(2)
        def request(i):
            barrier.wait();queued=time.monotonic()
            with (client.request({'tokens':6}) if persist else client.request()):
                entered=time.monotonic()
                with lock:
                    observed['active']+=1;observed['maximum']=max(observed['maximum'],observed['active'])
                    observed['events'].append(dict(index=i,stage='entered',queued=queued,at=entered))
                try:return send(prompt,sampling)
                finally:
                    with lock:observed['active']-=1;observed['events'].append(dict(index=i,stage='completed',at=time.monotonic()))
        def infer():
            with ThreadPoolExecutor(max_workers=2) as pool:replies=list(pool.map(request,(0,1)))
            if observed['maximum']!=1 or observed['active']:raise ValueError('FORMAL_SERIAL_QUEUE_NOT_PROVEN')
            if client.readiness().get('recovery_required'):raise ValueError('FORMAL_QUEUE_ENTERED_C')
            if any(len(r['choices'][0].get('logprobs',{}).get('tokens',[]))!=6 for r in replies):raise ValueError('FORMAL_MORE_THAN_FOUR_TOKENS_NOT_PROVEN')
            return dict(replies=replies,queue=observed,status=client.status())
        result=cli_run(Path(root)/('formal-large-'+name),client,infer,lambda:suite('audit'),formal_l3_path='/source/formal/candidate-frontend-l3.json')
        off=send(prompt,sampling);health=send(prompt,sampling)
        result['responses']=dict(baseline=baseline,off=off,health=health)
        result['effect_comparison']=dict(
            kind='API_CHOICES_WITH_TOKEN_LOGPROBS_NOT_FULL_LOGITS',
            fault_differs=[reply['choices']!=baseline['choices'] for reply in result['real_request']['replies']])
        (Path(root)/('formal-large-'+name)/'responses.json').write_text(json.dumps(
            dict(prompt=prompt,sampling=sampling,responses=result['responses'],
                 fault=result['real_request']['replies'],effect_comparison=result['effect_comparison']),
            ensure_ascii=False,indent=2)+'\n')
        if baseline['choices']!=off['choices'] or off['choices']!=health['choices']:raise ValueError('FORMAL_LARGE_OFF_HEALTH_NOT_EXACT')
        if not all(result['effect_comparison']['fault_differs']):raise ValueError('FORMAL_LARGE_EFFECT_NOT_OBSERVED')
        result.update(off_health_exact=True,generation_tokens=6,queue=observed,no_permit=suite('formal_audit'))
        if any(r['permit_present'] for r in result['no_permit']):raise ValueError('FORMAL_LARGE_PERMIT_PRESENT')
        results.append(result)
        (Path(root)/'formal-large-summary.json').write_text(json.dumps(dict(results=results),ensure_ascii=False,indent=2))
    return dict(status='FORMAL_LARGE_TWO_MECHANISMS_PASSED',results=results)
