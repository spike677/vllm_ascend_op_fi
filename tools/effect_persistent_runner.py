"""Three-cycle test bridge, retaining the existing persistent client and ingress."""
import time
from tools.effect_persistent_adapter import PersistentAdapter
from tools.effect_raw_adapter import ScalarCollector
from tools.effect_raw_questions import manifest
from tools.product_effect_probe import run,summarize,verify,canonical
from tools.effect_consistency import review_files
from tools.extract_registration_record import DEPLOYMENT


def collect(*,create,rpc,send,actual,source_sha,root,variant='row21_param_perturb',trace=None):
    from demoncat.runtime.vllm_ascend.worker_extension.qwen38.catalog import ROW14_VARIANTS,ROW40_VARIANTS
    if variant not in ('row21_param_perturb','row2_faulty_requant','row2_param_perturb','row12_lm_head_weight',*ROW14_VARIANTS,*ROW40_VARIANTS):
        raise ValueError('PERSISTENT_EFFECT_VARIANT_NOT_ADAPTED')
    mechanism='external.'+variant;questions=manifest(True)
    if variant in ROW14_VARIANTS+ROW40_VARIANTS:
        import hashlib
        prefix='Read these numbers: '+', '.join(str(x) for x in range(1,90))+'. '
        for question in questions['questions']:question['prompt']=prefix+question['prompt']
        questions['sha256']=hashlib.sha256(canonical(questions['questions'])).hexdigest()
    label='persistent21' if variant=='row21_param_perturb' else variant
    identity={k:actual.get(k) for k in DEPLOYMENT}
    identity.update(mechanism=mechanism,source_manifest_sha256=source_sha,api_logprob_keys='token_id')
    def sender(prompts,sampling):
        rows=[];timings=[]
        for index,prompt in enumerate(prompts):
            start=time.monotonic();reply=send(prompt,sampling)
            if len(reply['choices'])!=1:raise ValueError('PERSISTENT_EFFECT_SERIAL_CHOICE_REQUIRED')
            rows.append(dict(reply['choices'][0],index=index))
            timings.append(dict(index=index,seconds=time.monotonic()-start,api_request_id=reply['id'],includes_queue_time=True))
        return dict(choices=rows,request_timings=timings)
    def collector(session):
        return ScalarCollector(lambda action,**options:rpc(action,options),session,mechanism=mechanism,
            implementation_sha256=source_sha,questions=questions,
            output=root/('EFFECT-RAW-'+label+'-'+session.owner+'-cycle'+str(session.effect_cycle)+'.json'))
    target=root/('effect_'+label+'.json')
    class KVNonfiniteAdapter(PersistentAdapter):
        def infer_phase(self,prompts,sampling,phase):
            if phase!='fault':return self.infer(prompts,sampling)
            if trace is None:raise ValueError('KV_NONFINITE_TRACE_REQUIRED')
            trace('trace_start',phase='fault',hash_only=True,nonfinite_evidence=True)
            actual=dict(sampling);actual.pop('logprobs',None)
            try:reply=self.infer(prompts,actual)
            finally:observed=trace('trace_stop')
            from tools.nonfinite_effect import validate
            validate(observed,ranks=2,steps=len(prompts)*sampling['max_tokens'])
            return dict(reply,nonfinite_logits=dict(tp=2,max_tokens=sampling['max_tokens'],ranks=observed),
                probabilities='UNAVAILABLE_NONFINITE_LOGITS')
    adapter=KVNonfiniteAdapter if variant in ROW40_VARIANTS else PersistentAdapter
    result=run(adapter(create,sender,identity,scalar_collector_factory=collector,consistency_contract=True),
        [q['prompt'] for q in questions['questions']],checkpoint=lambda raw:target.write_bytes(canonical(raw)+b'\n'))
    from tools.effect_service_session import finish_or_defer
    pending=finish_or_defer(result,target)
    if pending is not None:return pending
    result['consistency_review']=review_files(result);raw=canonical(result)+b'\n';target.write_bytes(raw)
    page=summarize(result,raw);verify(page)
    (root/('effect_'+label+'_page.json')).write_bytes(canonical(page)+b'\n')
    return result['consistency_review']
