"""One original random-sampling request, no owner/permit/fault; save full pages."""
from contract_b_module_window import load,sha,rpc
from contract_b_quant_cases import generate,C22_SHA
from contract_foundation_window import zero
import contract_readonly_window as w


MANIFEST_SHA='5802adea0279e1501c5df1f6b533f4e96d6daa2677422ec4879a41ab6d0c8c3d'

def capture():
    source=w.BASE/'rc1-acceptance-20261206/a19';root=source/'daily-comparison/sampling_noise_bias'
    assert sha(source/'SHA256SUMS.json')==MANIFEST_SHA,'SAMPLING_ORIGINAL_MANIFEST_SHA'
    manifest=load(source/'SHA256SUMS.json')
    for item in (root/'review.json',root/'baseline/summary.json',root/'baseline/0-4.request.json'):assert sha(item)==manifest[str(item.relative_to(source))]
    review=load(root/'review.json')
    assert review['status']=='PASSED' and review['source_manifest_sha256']==C22_SHA
    file=root/'baseline/0-4.request.json';assert sha(file)==manifest[str(file.relative_to(source))]
    request=load(file);request.pop('request_id',None)
    assert request['temperature']==1 and request['seed']==42 and request['max_tokens']==4
    expected=load(root/'baseline/summary.json')[0]
    from contract_b_module_window import normalized
    expected=normalized(expected)
    folder=w.ROOT/'sampling-readonly';folder.mkdir()
    started=False;result={}
    try:
        started=True
        rpc('logits_contract_start',{'phase':'baseline'})
        rows=generate(folder,'original',request)
        assert rows==[expected],'SAMPLING_READONLY_C22_BASELINE_DIFFER'
        result=dict(status='OUTPUT_EQUAL_TO_C22',fault_installed=False,qualification_granted=False)
    except Exception as error:
        result=dict(status='READONLY_PREPARATION_FAILED',error=repr(error),fault_installed=False,qualification_granted=False)
    finally:
        if started:
            stopped=rpc('logits_contract_stop');w.save('sampling-readonly/capture-summary.json',stopped)
            assert all(r['ok'] for r in stopped),'SAMPLING_OBSERVER_STOP_FAILED'
            for i in range(max(r['value']['page_count'] for r in stopped)):
                w.save('sampling-readonly/page-%05d.json'%i,rpc('logits_contract_page',{'index':i}))
            result['contract_review_status']=[r['value'].get('review') for r in stopped]
        audit=rpc('audit');zero(audit);w.save('sampling-readonly/audit.json',audit)
    w.save('sampling-readonly/review.json',result)
    return result
