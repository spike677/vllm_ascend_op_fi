"""Independent private traffic checks after a four-Worker cold read.

No launch, lifecycle, administrative RPC, grant, routing override or release.
The only allowed submissions are ordinary requests from the isolated tester.
"""
import hashlib

from fault_injection.b3.environment import fingerprint
from . import paired_q4,paired_routes
from .paired_resident import review_replacement
from .dedicated_review import require
from .replica_archive import success_series
from .visual_cases import ENDPOINT


def completed(before,after,size):
    """No prior traffic. A counter on one engine cannot cover the other."""
    a,b=[success_series(s,model=paired_q4.SERVED) for s in (before,after)]
    require(a and b and set(a)==set(b) and not any(a.values()),'COLD_COUNTER_GENERATION')
    finished=[0,0]
    for series,count in b.items():
        labels=dict(series)
        require(set(labels)=={'engine','model_name','finished_reason'} and
                (labels['finished_reason']=='length' or count==0),'COLD_FINISH_REASON')
        finished[int(labels['engine'])]+=count
    require(min(finished)>0 and sum(finished)==size,'COLD_ENGINE_COVERAGE')
    return finished


def _readings(doc,tag,fresh,reference):
    """Pin the collection context to the service and cold receipt on either side."""
    status=doc(tag+'-idle')
    paired_q4.audit(status,[fresh])
    require(all(x['value']['trace'] is None for x in status['ranks']),'COLD_TRACE')
    metrics=doc(tag+'-metrics')
    require(metrics['api_boot']==fresh['api_boot'] and metrics['run']==fresh['frontend']['run']
            and metrics['reference']==reference and metrics['port']==fresh['frontend']['port']
            and metrics['path']=='/metrics' and metrics['http']==200 and
            type(metrics['lines']) is list and all(type(x) is str and
                x.startswith('vllm:request_success_total{') for x in metrics['lines']),'COLD_SOURCE')
    return metrics['lines']


def _replay(doc,fresh,cold):
    name='replacement'
    reference=cold['cold_receipt']
    before=_readings(doc,name+'-before',fresh,reference)
    bodies=paired_routes.request_bytes(doc('route-images'))
    rows=doc(name+'-new')
    seen=set()
    paired_routes.check_responses(rows,list(range(len(bodies))),bodies,seen)
    for row in rows:
        response=row['response']
        choice,=response['choices']
        require(choice['finish_reason']=='length' and
                (response['usage'].get('prompt_tokens_details') or {}).get('cached_tokens')==0
                and len(response.get('prompt_token_ids') or ())==response['usage']['prompt_tokens']
                and bool(row['text'].strip() or row['reasoning'].strip()),'COLD_COMPLETION')
    after=_readings(doc,name+'-after',fresh,reference)
    counts=completed(before,after,len(rows))
    return dict(cold,private_inference=dict(complete=counts,requests=len(rows),
                receipt=fingerprint(rows),requests_sha256=[hashlib.sha256(b).hexdigest() for b in bodies],
                ids_sha256=fingerprint(sorted(seen)),counters=fingerprint([before,after]),
                final_status=fingerprint(doc(name+'-after-idle')),tp_sum_proven=False,
                expert_consumption_proven=False,source_engine_per_request_proven=False),
                pending=[x for x in cold['pending'] if x not in
                         ('new_inference_both_engines','post_request_audit')])


def replay(doc,cycle,*,variant):
    fresh,=doc('startup')
    cold=review_replacement(cycle,fresh,doc('resident-read'),variant=variant)
    return _replay(doc,fresh,cold)


def _execute(io,cycle,variant):
    doc=io.doc
    require(not io.started('replacement'),'COLD_TRAFFIC_STARTED')
    fresh,=doc('startup')
    cold=review_replacement(cycle,fresh,doc('resident-read'),variant=variant)
    reference=cold['cold_receipt']
    require(cold['originals_match'] and not cold['release_allowed'] and not cold['recovery_proven'],
            'COLD_NOT_HELD')
    boot=fingerprint(fresh)
    bodies=paired_routes.request_bytes(doc('route-images'))

    def observe(tag):
        io.idle(tag+'-idle')
        io.metrics(tag+'-metrics',reference)
        return _readings(doc,tag,fresh,reference)

    before=tuple(observe('replacement-before'))
    counters=success_series(before,model=paired_q4.SERVED)
    require(counters and not any(counters.values()),'COLD_PREVIOUS_TRAFFIC')
    io.infer('replacement-new',ENDPOINT,tuple(enumerate(bodies)))
    after=tuple(observe('replacement-after'))
    # Re-read identities after the one allowed wave, without repeating any call.
    require(fingerprint(doc('startup')[0])==boot and len(doc('startup'))==1 and
            fingerprint(doc('resident-read'))==reference and
            tuple(doc('replacement-before-metrics')['lines'])==before and
            tuple(doc('replacement-after-metrics')['lines'])==after,'COLD_RECEIPT_DRIFT')
    return _replay(doc,fresh,cold)


def execute(io,cycle,*,variant):
    """Use only with an independently provisioned and authorized private test copy."""
    try:
        return _execute(io,cycle,variant)
    except BaseException as first:
        try:
            io.isolate()
        except BaseException as error:
            raise first from error
        raise
