"""Extra isolated requests for V4.1. No changes to injection or cleanup commands."""
import json
import os
from pathlib import Path

from index_review52 import require, waves, sha
from service_trial21 import INDEX_WHEEL, REVIEWED, SHARED


def protocol(paired):
    if paired:
        return dict(wheel=INDEX_WHEEL,targets=[SHARED],series='shared-prefill-v1')
    return dict(wheel=INDEX_WHEEL,targets=sorted(REVIEWED))


def only_shared(plan):
    require(plan in (protocol(False),protocol(True)),'INDEX_SCOPE')
    return plan==protocol(True)


def constrain(doc,plan):
    require(set(doc['targets'])==REVIEWED and doc['scope']=='isolated-development','INDEX_TARGETS')
    if only_shared(plan):
        return dict(doc,targets={SHARED:doc['targets'][SHARED]})
    return doc


def series_batches(seed,shared,paired):
    if not paired:
        return waves(seed,shared=shared)
    # Use one normal array request. A leading short choice can be admitted alone.
    # Do not control or infer which members the device will schedule together.
    require(shared and seed==[list(range(30+10*i,94+10*i-i%3)) for i in range(8)],'INDEX_PEERS')
    peers=seed[1:]
    result=[]
    for (target,) in waves(seed,shared=False):
        group=peers[:4]+[target]+peers[4:]
        require(sum(map(len,group))<=2048 and len(set(map(tuple,group)))==8,'INDEX_BATCH')
        result.append(group)
    return result


def answer_length(i,paired):
    return 4 if not paired and i==4 else 1


def verify_plan(plan, build, *, model, operation, flag):
    enabled=build['sha256']==INDEX_WHEEL
    require(enabled==(plan is not None)==(flag=='isolated'),'INDEX_PLAN')
    if enabled:
        only_shared(plan)
        require(model=='v41' and operation=='multi-measure','INDEX_SCOPE')
    return enabled


def request(trial, marker, label, info, batch, tokens):
    """No stale or half-written marker. No retry after a model exception."""
    require(sha(info['deployment']) and info['variant'] in REVIEWED and
            info['phase'] in ('off','on','restored') and type(info['case']) is int
            and 0<=info['case']<6,'INDEX_PHASE')
    payload=json.dumps(dict(info,prompts=batch),sort_keys=True,separators=(',',':')).encode()
    require(len(payload)<32768,'INDEX_BUDGET')
    # Driver is the only writer. Make the file durable before admitting this request.
    with marker.open('xb') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    try:
        return trial.infer(label,batch,tokens)
    finally:
        require(not marker.is_symlink() and marker.read_bytes()==payload,'INDEX_MARKER_CHANGED')
        marker.unlink()


def series(trial, name, phase, deployment, key=None):
    from service_window_controller import EVIDENCE, idle, receipt_id
    require(trial.INDEX_TRACE and trial.MEASURE and trial.V41 and trial.MULTI and
            (phase=='on')==(key is not None) and name in REVIEWED,'INDEX_SERIES')
    def health():
        state=trial.status()
        if key is None:
            idle(state,deployment)
        else:
            require(receipt_id(state)==deployment and state['active_key']==key and key['name']==name
                    and state['exit_code']==0 and not state['inflight']
                    and all(r['ok'] and r['value']['owner']==key['owner'] for r in state['ranks']),
                    'INDEX_BINDING')
        return state
    before=health()
    trial.save('index-'+phase+'-initial',before)
    paired=only_shared(json.loads(Path('/trial/index-protocol.json').read_bytes()))
    for i,batch in enumerate(series_batches(trial.SAMPLE['prompt'],name==SHARED,paired)):
        label=f'index-{phase}-{i}'
        marker=dict(variant=name,phase=phase,case=i,deployment=deployment)
        request(trial,EVIDENCE/'index-request.json',label,marker,batch,answer_length(i,paired))
        state=health()
        trial.save(label+'-status',state)
        for row in state['ranks']:
            tap=row['value']['trace']
            require(tap and tap['failed'] is None,'INDEX_TAP:'+str(tap))
            if key is not None:
                report=row['value']['report']
                require(not report['missing'] and not report['first_failure'] and
                        not report['rejected'] and not report['attempts']['failed'],'INDEX_CONSUMER')
