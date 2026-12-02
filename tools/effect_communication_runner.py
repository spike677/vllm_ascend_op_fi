"""Communication harness scalar collection; pinned 16-token deployment only."""
import hashlib,time
from tools.effect_raw_questions import manifest
from tools.effect_raw_adapter import ScalarCollector
from tools.product_effect_adapter import ProductAdapter
from tools.product_effect_probe import run,summarize,verify,canonical
from tools.effect_consistency import review_files
from tools.extract_registration_record import DEPLOYMENT


def questions():
    q=manifest(True)
    prefix='Read these numbers: '+', '.join(str(x) for x in range(1,90))+'. '
    for item in q['questions']:item['prompt']=prefix+item['prompt']
    q.update(generation_tokens=16,sha256=hashlib.sha256(canonical(q['questions'])).hexdigest(),
        deployment_trigger='Original communication long prefill prefix, each of eight questions, 16 real generated tokens')
    return q


def collect(*,ex,client_factory,boot,actual,mechanism,source_sha,root):
    if mechanism not in ('external.row38_entry_int8','external.row38_hccl_int8'):
        raise ValueError('COMMUNICATION_EFFECT_VARIANT_UNREVIEWED')
    q=questions();identity={k:actual.get(k) for k in DEPLOYMENT}
    label='comm38_native' if mechanism=='external.row38_hccl_int8' else 'comm38'
    identity.update(mechanism=mechanism,source_manifest_sha256=source_sha,api_logprob_keys='token_id')
    def sender(prompts,sampling):
        choices=[];timings=[]
        for index,prompt in enumerate(prompts):
            payload=dict(model='acceptance',prompt=prompt,min_tokens=16,ignore_eos=True,
                return_token_ids=True,return_tokens_as_token_ids=True,**sampling)
            started=time.monotonic();reply=ex.post('/v1/completions',payload)
            if len(reply['choices'])!=1:raise ValueError('COMMUNICATION_SERIAL_CHOICE_REQUIRED')
            choices.append(dict(reply['choices'][0],index=index))
            timings.append(dict(index=index,seconds=time.monotonic()-started,api_request_id=reply.get('id'),includes_queue_time=True))
        return dict(choices=choices,request_timings=timings)
    def collector(session):
        return ScalarCollector(boot,session,mechanism=mechanism,implementation_sha256=source_sha,questions=q,
            output=root/('EFFECT-RAW-'+label+'-'+session.owner+'-cycle'+str(session.effect_cycle)+'.json'))
    target=root/('effect_'+label+'.json')
    result=run(ProductAdapter(client_factory,sender,identity,scalar_collector_factory=collector,consistency_contract=True),
        [item['prompt'] for item in q['questions']],max_tokens=16,checkpoint=lambda raw:target.write_bytes(canonical(raw)+b'\n'))
    from tools.effect_service_session import finish_or_defer
    pending=finish_or_defer(result,target)
    if pending is not None:return pending
    result['consistency_review']=review_files(result);raw=canonical(result)+b'\n';target.write_bytes(raw)
    page=summarize(result,raw);verify(page);(root/('effect_'+label+'_page.json')).write_bytes(canonical(page)+b'\n')
    return result['consistency_review']
