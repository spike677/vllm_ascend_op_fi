"""Full C28 proof: actual norm source, Native leases, DQ and QMM."""
from .contract_dataflow import capture_events,tensor_key,DataflowIndex
from .environment import fingerprint
from .foundation_binding import require
from .native_input_fragment import reviewed_native_copy
from .quant_contract_join import join_float_apply,DQ


def review_native_pairs(pages,required_sites,*,handler):
    # C28's numerical consumer is the real DQ, followed by the real QMM
    # consuming that exact q/scale pair. It does not grant C02/GDN output
    # consumption or change the generic output-replacement review.
    require(handler in (None,'input_buffer_swap'),'NATIVE20_HANDLER_SCOPE')
    index=DataflowIndex(pages,());events=index.events;frames=index.frames
    opened={};pairs=[]
    for e in events:
        if e['kind']=='quant_apply_begin':
            require(e['apply_call_id'] not in opened,'NATIVE20_DUPLICATE_APPLY')
            opened[e['apply_call_id']]=e
        elif e['kind']=='quant_apply_end':
            b=opened.pop(e['apply_call_id'],None);require(b is not None,'NATIVE20_MISSING_APPLY')
            notices=frames[b['frame']]['scheduler_notices']
            require(len(notices)==1 and notices[0] and all(type(n) is int and n>0 for n in notices[0].values()),
                'NATIVE20_SCHEDULED_TOKENS')
            proof=join_float_apply(b,e,events,scheduled_tokens=sum(notices[0].values()),handler=handler)
            producers=[v for v in events if v['kind']=='module_output' and v.get('apply_call_id')==b['apply_call_id']
                and v['site']==b['site'] and v['frame']==b['frame'] and v['sequence']==e['sequence']+1]
            require(len(producers)==1 and producers[0]['outputs']==e['outputs'],'NATIVE20_ACTUAL_RETURN')
            pairs.append(proof)
    require(not opened and pairs and {p['site'] for p in pairs}==set(required_sites),'NATIVE20_QMM_TARGET_COVERAGE')
    for frame in frames:
        sites=[p['site'] for p in pairs if p['frame']==frame]
        require(len(sites)==len(required_sites) and set(sites)==set(required_sites),'NATIVE20_QMM_FRAME_COVERAGE')
    return dict(pairs=pairs,sha256=fingerprint(pairs),consumer='ACTUAL_DQ_AND_QMM_PAIR',C02_granted=False,C03_granted=False)


def review(report):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'}),'NATIVE20_REPORT_SHA')
    require(report['complete'] and not report['errors'],'NATIVE20_INCOMPLETE')
    fault=report['phase']=='fault';sites=set(report['roles']['decoder.native_residual_projection'])
    group=report['tp_group']
    require(group['members']==report['members'] and group['members'][group['local_rank']]==report['rank'],
        'NATIVE20_ACTUAL_GROUP')
    quant=review_native_pairs(report['pages'],sites,handler='input_buffer_swap' if fault else None)
    events=capture_events(report['pages']);frames={e['frame']:e for e in events if e['kind']=='frame_begin'}
    proofs=[];probed=set()
    for b in (e for e in events if e['kind']=='native20_apply_before'):
        require(b['site'] in sites,'NATIVE20_SITE')
        source=events[b['source_sequence']];notice=frames[b['frame']]['scheduler_notices']
        require(source['kind']=='native20_norm_source' and source['frame']==b['frame']
            and b['site'].startswith(source['decoder']+'.') and source['sequence']<b['sequence']
            and source['sha256']==b['proof']['source_sha256'],'NATIVE20_ACTUAL_SOURCE_JOIN')
        require(len(notice)==1 and len(notice[0])==1 and set(notice[0])==set(b['requests'])
            and sum(notice[0].values())==b['proof']['rows'],'NATIVE20_ACTUAL_ROWS')
        ends=[e for e in events if e['kind']=='native20_apply_after' and e['before_sequence']==b['sequence']]
        require(len(ends)==1,'NATIVE20_APPLY_COMPLETION');end=ends[0]
        require(end['frame']==b['frame'] and end['site']==b['site']
            and end['restored_sha256']==b['proof']['target_sha256'],'NATIVE20_RESTORED_ORIGINAL')
        matching=[e for e in events if e['kind']=='quant_apply_begin' and e['site']==b['site']
            and e['frame']==b['frame'] and e['sequence']<b['sequence']]
        require(len(matching)==1 and tensor_key(matching[0]['inputs']['x'][0])==tensor_key(b['target'][0]),
            'NATIVE20_REAL_APPLY_INPUT')
        inner=events[b['sequence']+1:end['sequence']]
        if fault:
            calls=[e for e in inner if e['kind']=='native20_fault'];require(len(calls)==1,'NATIVE20_SINGLE_FAULT')
            call=calls[0];dq=events[call['dq_sequence']]
            require(dq['kind']=='operator' and dq['schema']==DQ and b['sequence']<dq['sequence']<call['sequence']
                and call['restored_sha256']==end['restored_sha256'],'NATIVE20_ACTUAL_DQ')
            require(dq['outputs']==call['returned_pair'],'NATIVE20_UNCHANGED_DQ_PAIR')
            leases=[events[i] for i in call['lease_sequences']]
            require(all(e['frame']==b['frame'] and e['requests']==b['requests'] for e in leases),'NATIVE20_LEASE_STEP')
            native=reviewed_native_copy(leases,b['target'][0],b['proof'],dq['sequence'],source['value'][0])
        else:
            native=None
            if 'private_probe' in b:
                p=b['private_probe'];require(p['status']=='PRIVATE_NATIVE_ROUNDTRIP_PASSED'
                    and p['original_sha256']==p['restored_sha256']==b['proof']['target_sha256']
                    and p['native_regions']==0 and p['original_bytes_unchanged'],'NATIVE20_PRIVATE_ABI')
                probed.add(b['site'])
        proofs.append(dict(frame=b['frame'],site=b['site'],requests=b['requests'],rows=b['proof']['rows'],native=native))
    require(proofs and {p['site'] for p in proofs}==sites,'NATIVE20_TARGET_COVERAGE')
    if not fault:require(probed==sites,'NATIVE20_PRIVATE_ALL_TARGETS')
    if fault:
        require(report['recipe_name']=='b3.row20.input_buffer_swap' and report['handler']=='input_buffer_swap'
            and set(report['active_sites'])==sites and set(report['counter_delta'])==sites
            and all(c[0]==c[1]>0 and c[2]==0 for c in report['counter_delta'].values()),'NATIVE20_COUNTERS')
    return dict(proofs=proofs,sha256=fingerprint(proofs),quant_sha256=quant['sha256'],
        frames_sha256=fingerprint([{k:v for k,v in p.items() if k!='native'} for p in proofs]),qualification_granted=False)
