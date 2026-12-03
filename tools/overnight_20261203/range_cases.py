"""Range-only requests through released reference clients. No gate changes."""
import json,os,threading,time,traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from range_plan import scenarios
from range_batch_control import concurrent_control,paired_deltas,controls_equal,fault_deltas

SHORT='List the integers from 1 to 100 in order, separated by commas. Continue until the list is complete.'
LONG=('The blue notebook contains observations of rain, clouds, rivers and forests. '*260)+ '\nSummarize the notebook in one sentence.'
LONG_8K=('The blue notebook contains observations of rain, clouds, rivers and forests. '*400)+ '\nSummarize the notebook in one sentence.'

def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)

def choices(response):
    return [{k:r.get(k) for k in ('text','message','logprobs','token_ids','finish_reason')} for r in response['choices']]

def sampling_settings(mechanism,scenario):
    settings=dict(max_tokens=scenario['tokens'],min_tokens=scenario['tokens'],ignore_eos=True,logprobs=5)
    # Match the published row24 stimulus contract; greedy requests cannot
    # exercise exponential sampling. Other mechanisms keep their old settings.
    if mechanism=='external.row24_exponential_noise':settings['temperature']=.8
    return settings


def canary_settings(mechanism):
    return dict(temperature=.8) if mechanism=='external.row24_exponential_noise' else {}


def run(*,ex,suite,persistent,send,canary,state,root,names,plan):
    from dcatpfi_reference_host.clients import ReferenceProductClient as ProductClient,ReferencePersistentClient as PersistentProductClient
    from dcatpfi_reference_host.session import ReferenceSession
    from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
    from shared_profile_sites import config_for,resolve
    from shared_profile_control import persistent_factories
    from dcat_smoke import validate_audit
    factories=persistent_factories();results=[];summary=dict(status='RUNNING',qualification_granted=False,items=results)
    save(root/'range-summary.json',summary)
    completed={tuple(r) for r in json.loads(os.environ.get('NIGHT_COMPLETED_CASES','[]'))}
    for item in plan:
        name=item['mechanism']
        if name not in names:
            results.append(dict(**item,status='NOT_APPLICABLE_THIS_SERVICE'));save(root/'range-summary.json',summary);continue
        for scenario in scenarios():
            if (name,scenario['name']) in completed:continue
            folder=root/('range-'+name+'-'+scenario['name']);folder.mkdir()
            record=dict(**item,scenario=scenario,status='STARTING',started_at=time.time());save(folder/'result.json',record)
            suite('select',mechanism=name);config=config_for(name,resolve(name,factories));persistent_case=name in factories
            if persistent_case:
                def canary_run():
                    persistent('canary_start');send(canary);return persistent('canary_end')
                gate=PersistentIngress(validate_request=lambda r:None if set(r)=={'tokens'} and type(r['tokens']) is int and 0<r['tokens']<8192 else 'REQUEST_OUTSIDE_SERVICE',
                    drain_backend=lambda **kw:dict(inflight=state['pending']+state['uncertain'],pending_submissions=state['pending'],aborts_completed=state['uncertain']==0))
                client=PersistentProductClient(ex,config,operator='v2-example',ingress=gate,run_canary=canary_run,canary_request={'tokens':4},
                    control_boundary=lambda owner,snapshot:persistent('boundary',dict(owner=owner,snapshot=snapshot)),timeout=120,evidence_root=folder/'reference-evidence')
            else:
                from range_batch_bootstrap import run_canaries
                canary_run=(lambda:run_canaries(send,canary)) if name=='quant.batch_shared_scale' else (lambda:send(canary,canary_settings(name)))
                client=ProductClient(ex,config,profile=name,operator='product-acceptance',run_canary=canary_run,drain=lambda:None,timeout=120,evidence_root=folder/'reference-evidence')
            session=ReferenceSession({name:client},authorize_operator=lambda uid,action:uid==0)
            prompt=(LONG_8K if item['profile']=='8k' else LONG) if scenario['long_prompt'] else SHORT
            sampling=sampling_settings(name,scenario)
            record['request_sampling']={'temperature':0,'seed':42,**sampling}
            try:
                record['capabilities']=client.capabilities()
                # Baseline and post-clean have identical prompt and sampling.
                if item['profile']=='b8' and scenario['concurrency']>1:
                    record['baseline_batch']=concurrent_control(send,prompt,sampling,scenario['concurrency'])
                    record['baseline_batch_repeat']=concurrent_control(send,prompt,sampling,scenario['concurrency'])
                    record['baseline_batch_exact']=controls_equal(record['baseline_batch_repeat'],record['baseline_batch'],choices)
                    record['baseline']=record['baseline_batch'][0]['response']
                    record['effect_comparison']='MATCHED_CONCURRENT_REQUEST_ORDINAL'
                else:record['baseline']=send(prompt,sampling)
                record['baseline_health']=send(canary,dict(logprobs=5))
                if item['profile']=='8k' and scenario['long_prompt'] and not 4096 < record['baseline']['usage']['prompt_tokens'] < 8192:
                    raise ValueError('RANGE_8K_THRESHOLD_NOT_CROSSED')
                enabled=session.dispatch(dict(schema='demoncat.product.cli.v1',action='enable',mechanism=name),principal=0)
                record['enable']=enabled;save(folder/'result.json',record)
                if enabled.get('exit_code')!=0:
                    record['status']='STRUCTURED_ENABLE_REFUSAL'
                else:
                    trace=[];lock=threading.Lock();active=0;maximum=0;barrier=threading.Barrier(scenario['concurrency'])
                    def request(i):
                        nonlocal active,maximum
                        barrier.wait(timeout=60);queued=time.monotonic()
                        try:
                            scope=client.request({'tokens':scenario['tokens']}) if persistent_case else client.request()
                            with scope:
                                with lock:active+=1;maximum=max(maximum,active);trace.append(dict(index=i,event='enter',queued=queued,at=time.monotonic()))
                                try:return dict(index=i,response=send(prompt,sampling))
                                finally:
                                    with lock:active-=1;trace.append(dict(index=i,event='exit',at=time.monotonic()))
                        except Exception as error:return dict(index=i,error=repr(error),traceback=traceback.format_exc())
                    with ThreadPoolExecutor(max_workers=scenario['concurrency']) as pool:record['fault']=list(pool.map(request,range(scenario['concurrency'])))
                    record['queue']=dict(maximum_in_request_scope=maximum,events=trace)
                    if name=='quant.batch_shared_scale':client.poll()
                    record['query']=session.dispatch(dict(schema='demoncat.product.cli.v1',action='status'),principal=0)
                    record['readiness_before_clean']=client.readiness()
                    record['status']='REQUEST_ERROR_OBSERVED' if any('error' in r for r in record['fault']) else 'OBSERVED'
            except Exception as error:
                record.update(status='ERROR_OBSERVED',error=repr(error),traceback=traceback.format_exc())
            finally:
                if session.active is not None:
                    try:record['clean']=session.dispatch(dict(schema='demoncat.product.cli.v1',action='disable'),principal=0)
                    except Exception as error:record['clean_error']=repr(error)
                try:
                    record['readiness_after_clean']=client.readiness()
                    record['audit']=suite('audit');validate_audit(record['audit'])
                    clean=record.get('clean',{})
                    if record.get('clean_error') or clean.get('exit_code',0)!=0 or record['readiness_after_clean'].get('recovery_required'):
                        raise ValueError('RANGE_RECOVERY_NOT_PROVEN')
                    if 'baseline_batch' in record:
                        record['off_batch']=concurrent_control(send,prompt,sampling,scenario['concurrency'])
                        record['off']=record['off_batch'][0]['response']
                        record['off_exact']=controls_equal(record['off_batch'],record['baseline_batch'],choices)
                        record['effects']=fault_deltas(record.get('fault',[]),record['baseline_batch'],choices,enabled=record.get('enable',{}).get('exit_code')==0)
                        if not record['baseline_batch_exact']:record['effect_comparison']='CONCURRENT_BASELINE_UNSTABLE_NO_CAUSAL_CLAIM'
                    else:
                        record['off']=send(prompt,sampling)
                        record['off_exact']=choices(record['off'])==choices(record['baseline'])
                        record['effects']=[choices(r['response'])!=choices(record['baseline']) if 'response' in r else None for r in record.get('fault',[])]
                    record['health']=send(canary,dict(logprobs=5))
                    record['health_exact']=choices(record['health'])==choices(record['baseline_health'])
                    record['usage']=[r['response'].get('usage') for r in record.get('fault',[]) if 'response' in r]
                    if not record['off_exact'] or not record['health_exact']:raise ValueError('RANGE_OFF_HEALTH_NOT_EXACT')
                except Exception as error:record.update(recovery_error=repr(error),stop_service=True)
                if client.control is not None:client.control.store.suspend()
                record['ended_at']=time.time();save(folder/'result.json',record)
                results.append(dict(mechanism=name,scenario=scenario['name'],status=record['status'],path=str(folder/'result.json'),
                    effects=record.get('effects'),usage=record.get('usage'),off_exact=record.get('off_exact'),health_exact=record.get('health_exact'),stop_service=record.get('stop_service',False)))
                save(root/'range-summary.json',summary)
            if record.get('stop_service'):
                summary['status']='STOPPED_RECOVERY_UNPROVEN';save(root/'range-summary.json',summary)
                raise ValueError('RANGE_SERVICE_ISOLATED:'+name+':'+scenario['name'])
    summary['status']='OBSERVATIONS_COMPLETE';save(root/'range-summary.json',summary);return summary
