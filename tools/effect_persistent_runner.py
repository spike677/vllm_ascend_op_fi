"""Three-cycle test bridge, retaining the existing persistent client and ingress."""
import time
from tools.effect_persistent_adapter import PersistentAdapter
from tools.effect_raw_adapter import ScalarCollector
from tools.effect_raw_questions import manifest
from tools.product_effect_probe import run,summarize,verify,canonical
from tools.effect_consistency import review_files
from tools.extract_registration_record import DEPLOYMENT


def collect(*,create,rpc,send,actual,source_sha,root):
    mechanism='external.row21_param_perturb';questions=manifest(True)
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
            output=root/('EFFECT-RAW-persistent21-'+session.owner+'-cycle'+str(session.effect_cycle)+'.json'))
    target=root/'effect_persistent21.json'
    result=run(PersistentAdapter(create,sender,identity,scalar_collector_factory=collector,consistency_contract=True),
        [q['prompt'] for q in questions['questions']],checkpoint=lambda raw:target.write_bytes(canonical(raw)+b'\n'))
    result['consistency_review']=review_files(result);raw=canonical(result)+b'\n';target.write_bytes(raw)
    page=summarize(result,raw);verify(page)
    (root/'effect_persistent21_page.json').write_bytes(canonical(page)+b'\n')
    return result['consistency_review']
