"""Reuse established B8 and 8K workloads and collectors, without product edits."""
import hashlib,json
from pathlib import Path


def batch_send(ex,prompts,sampling):
    from product_http_probe import effect_payload
    reply=ex.post('/v1/completions',dict(effect_payload(prompts,sampling),return_token_ids=True))
    if len(reply.get('choices',[]))!=8 or sorted(c['index'] for c in reply['choices'])!=list(range(8)):
        raise ValueError('B8_EIGHT_REAL_HTTP_PROMPT_REPLIES_REQUIRED')
    return dict(reply,submission='ONE_HTTP_PROMPT_LIST_EIGHT_ENGINE_REQUESTS')


def plan(ex,profile,source):
    from tools.effect_raw_questions import manifest
    from tools.effect_raw import canonical
    sampling=dict(temperature=0,seed=42,logprobs=5,max_tokens=4)
    if profile=='text_1024_batch8_tokens4':
        return dict(questions=manifest(True),sampling=sampling,sender=lambda p,s:batch_send(ex,p,s),
            batched=True,max_context=1024,prompt_sender=lambda p:ex.post('/v1/completions',p))
    if profile!='text_8192_tokens4':raise ValueError('EXPLICIT_SPECIAL_PROFILE_REQUIRED')
    q=json.loads((Path(source)/'long-questions.json').read_bytes())
    if hashlib.sha256(canonical(q['questions'])).hexdigest()!=q['sha256']:raise ValueError('LONG_QUESTIONS_SHA')
    from tools.effect_8k_scoring import policy,validate,MECHANISM
    validate(MECHANISM,8192,q,None)
    from tools.effect_text_runner import send
    return dict(questions=q,sampling=sampling,sender=lambda p,s:send(ex,p,s),max_context=8192,
        prompt_sender=None,api_prompt_scoring=policy())


def collect_batch(ex,create,boot,*,actual,source_sha,root,questions):
    from tools.effect_raw_adapter import ScalarCollector
    from tools.product_effect_adapter import ProductAdapter
    from tools.product_effect_probe import run,canonical
    from tools.effect_service_session import finish_or_defer
    from tools.extract_registration_record import DEPLOYMENT
    mechanism='quant.batch_shared_scale'
    identity={k:actual.get(k) for k in DEPLOYMENT}
    identity.update(mechanism=mechanism,source_manifest_sha256=source_sha,api_logprob_keys='token_id')
    def collector(session):
        return ScalarCollector(boot,session,mechanism=mechanism,implementation_sha256=source_sha,
            questions=questions,batch=True,prompt_sender=lambda p:ex.post('/v1/completions',p),
            output=root/('EFFECT-RAW-'+mechanism+'-'+session.owner+'-cycle'+str(session.effect_cycle)+'.json'))
    target=root/('effect_'+mechanism+'.json')
    result=run(ProductAdapter(create,lambda p,s:batch_send(ex,p,s),identity,scalar_collector_factory=collector,consistency_contract=True),
        [q['prompt'] for q in questions['questions']],checkpoint=lambda raw:target.write_bytes(canonical(raw)+b'\n'))
    pending=finish_or_defer(result,target)
    if pending is None:raise ValueError('FINAL_BATCH_SERVICE_CAPTURE_REQUIRED')
    return pending
