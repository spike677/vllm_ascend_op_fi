"""Fixed-question three-cycle bridge for existing text external providers."""
import hashlib,time


def send(ex,prompts,sampling):
    """Use real serial HTTP submissions; never pre-register request IDs."""
    choices=[];timings=[]
    for index,prompt in enumerate(prompts):
        payload=dict(model='acceptance',prompt=prompt,min_tokens=4,ignore_eos=True,
            return_token_ids=True,return_tokens_as_token_ids=True,**sampling)
        if payload.get('max_tokens')!=4:raise ValueError('TEXT_EFFECT_FOUR_TOKENS_REQUIRED')
        started=time.monotonic();reply=ex.post('/v1/completions',payload)
        if len(reply.get('choices',[]))!=1:raise ValueError('TEXT_EFFECT_SERIAL_CHOICE_REQUIRED')
        choices.append(dict(reply['choices'][0],index=index))
        timings.append(dict(index=index,seconds=time.monotonic()-started,api_request_id=reply.get('id'),includes_queue_time=True))
    return dict(choices=choices,request_timings=timings)


def nonfinite_phase(ex,prompts,sampling,phase,*,tp):
    """Same approved 39op policy as the standalone public probe."""
    if phase!='fault':return send(ex,prompts,sampling)
    ex.collective_rpc('rows_control',args=('trace_start',dict(phase='fault',hash_only=True,nonfinite_evidence=True)))
    actual=dict(sampling);actual.pop('logprobs',None)
    try:reply=send(ex,prompts,actual)
    finally:observed=ex.collective_rpc('rows_control',args=('trace_stop',{}))
    from tools.nonfinite_effect import validate
    validate(observed,ranks=tp,steps=len(prompts)*sampling['max_tokens'])
    return dict(reply,nonfinite_logits=dict(tp=tp,max_tokens=sampling['max_tokens'],ranks=observed),
        probabilities='UNAVAILABLE_NONFINITE_LOGITS')


def run(ex,client_factory,boot,*,mechanism,actual,source_sha,root,sampler=False,questions=None,api_prompt_policy=None):
    from tools.effect_raw_questions import manifest
    from tools.effect_raw_adapter import ScalarCollector
    from tools.product_effect_adapter import ProductAdapter
    from tools.product_effect_probe import run as probe,summarize,verify,canonical
    from tools.effect_consistency import review_files
    from tools.extract_registration_record import DEPLOYMENT
    questions=manifest(True) if questions is None else questions
    if len(questions.get('questions',[]))!=8 or questions.get('generation_tokens')!=4:
        raise ValueError('TEXT_EFFECT_EIGHT_QUESTIONS_FOUR_TOKENS_REQUIRED')
    if sampler and mechanism!='external.row24_exponential_noise':raise ValueError('TEXT_SAMPLER_VARIANT_UNREVIEWED')
    if sampler:questions['trigger']='temperature=0.8, seed=42; real exponential-noise consumer; logits need not change'
    identity={k:actual.get(k) for k in DEPLOYMENT}
    identity.update(mechanism=mechanism,source_manifest_sha256=source_sha,api_logprob_keys='token_id')
    def collector(session):
        return ScalarCollector(boot,session,mechanism=mechanism,implementation_sha256=source_sha,
            questions=questions,sampler=sampler,api_prompt_policy=api_prompt_policy,output=root/('EFFECT-RAW-'+mechanism+'-'+session.owner+'-cycle'+str(session.effect_cycle)+'.json'))
    target=root/('effect_'+mechanism+'.json')
    result=probe(ProductAdapter(client_factory,lambda prompts,sampling:send(ex,prompts,sampling),identity,
        phase_sender=(lambda prompts,sampling,phase:nonfinite_phase(ex,prompts,sampling,phase,tp=identity['tp']))
            if mechanism=='39.output_proxy' else None,
        scalar_collector_factory=collector,consistency_contract=True),
        [q['prompt'] for q in questions['questions']],temperature=.8 if sampler else 0,
        checkpoint=lambda raw:target.write_bytes(canonical(raw)+b'\n'))
    from tools.effect_service_session import finish_or_defer
    if api_prompt_policy is not None:result['api_prompt_scoring']=api_prompt_policy
    pending=finish_or_defer(result,target)
    if pending is not None:return pending
    result['consistency_review']=review_files(result);raw=canonical(result)+b'\n';target.write_bytes(raw)
    page=summarize(result,raw);verify(page)
    pagefile=root/('effect_'+mechanism+'_page.json');pagefile.write_bytes(canonical(page)+b'\n')
    return dict(status=result['consistency_review']['status'],raw=dict(path=str(target),sha256=hashlib.sha256(raw).hexdigest()),
        page=dict(path=str(pagefile),sha256=hashlib.sha256(pagefile.read_bytes()).hexdigest()),
        qualification_granted=False,scope='DEVELOPMENT_ONLY_FINAL_IDENTITY_REGRESSION_REQUIRED')
