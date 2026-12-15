"""Join V4.1 capacity-eight controls, product routes and independent computation evidence."""
from collections import Counter
import json
import tarfile
from pathlib import Path

from gates_admission21 import case_passed, installation
from q4_compare19 import pack
from q4_preflight19 import check, sha
from review_admission21 import replay
from service_accept20 import (ROOT, SHARED, deployed, documented_command, finished,
                              linux_checks, originals, receipt)
from service_review20 import read_archive
from service_trial21 import CONTRACT_WHEEL, V41
from source_review21 import validate_routes


def runs_match(plain, measured):
    a,b=plain['group'],measured['group']
    check(a['deployment']==b['deployment'] and a['deployment_sha256']==b['deployment_sha256']
          and a['ranks']==b['ranks'] and a['group_sha256']!=b['group_sha256']
          and a['archive']!=b['archive'], 'MIXED_DEPLOYMENTS')
    check(plain['targets']==measured['targets'] and plain['parsed']==measured['parsed'],
          'SELECTION_CHANGE')


def waves(step):
    shared=step['public']==SHARED
    schedule=[1,1,2,3]+([8] if shared else [])
    ranks=step['ranks']
    check(ranks and all([x['requests'] for x in r['waves']]==schedule for r in ranks),'REQUEST_SHAPE')
    result=[]
    for i,count in enumerate(schedule):
        first=ranks[0]['waves'][i]
        check(all(r['waves'][i]==first for r in ranks),'RANK_DIFFERENCE')
        calls=Counter()
        for key,n in first['histogram'].items():
            size=int(key.split('-')[0])
            check(0<size<=count and n>0,'WAVE_SIZE')
            calls[size]+=n
        check(sum(calls.values())==first['attempts']==first['consumed']==
              first['hits']+first['skips']>0 and not first['failed'] and
              max(calls)==first['observed_max'],'WAVE_COUNTS')
        if shared:
            check(first['hits']==sum(n for k,n in calls.items() if k>=2)
                  and first['skips']==calls[1],'SHARING_OUTSIDE_BATCH')
        result.append(dict(requests=count,max_actual=max(calls),attempts=first['attempts'],
                           hits=first['hits'],consumed=first['consumed'],skips=first['skips'],
                           histogram=first['histogram'],membership=first['membership']))
    return result


def evidence_files(tag):
    folder=Path('.codex-tmp/dcat-blue-1215-service-'+tag)
    data,hashes,_=read_archive(folder)
    # read_archive hashes every file but does not keep the API payloads in memory.
    with tarfile.open(folder/'evidence.tar.gz','r|gz') as archive:
        for item in archive:
            if item.isfile() and item.name.startswith('device/attempt-') and item.name.endswith('.raw'):
                blob=archive.extractfile(item).read()
                check(item.name not in data and sha(blob)==hashes[item.name],'RAW_DRIFT')
                data[item.name]=blob
    return data,hashes


def sample_proof(step,files,hashes,definition,measured):
    # The installed recipe still exposes the historic catalogue family. Verify
    # it separately. It does not determine the current site or its ownership.
    legacy,=definition['legacy']
    recipe=dict(definition['semantic'],scope=legacy['scope'])
    items=step['command_and_result_sha256']
    folder,={n[:-4] for n in items if n.endswith('/open')}
    profile=[]
    for i in range(len(step['ranks'][0]['waves'])):
        query=folder+'query-'+str(i)
        work=folder+'work-'+str(i)
        raw='device/'+work+'.raw'
        def output(key):
            path='device/'+key+'.json'
            check(items[key]==hashes[path],'REQUEST_PROOF')
            return json.loads(files[path])
        record=output(work)
        actual=sorted(json.loads(files[raw])['choices'],key=lambda c:c['index'])
        check([x['index'] for x in actual]==list(range(len(record['prompts']))) and
              [x.get('token_ids') or x['logprobs']['tokens'] for x in actual]==record['tokens'] and
              [x['text'] for x in actual]==record['text'],'ACTUAL_ANSWERS')
        for r in output(query)['ranks']:
            entry=r['value']
            check(entry['recipe']==recipe
                  and bool(entry['report']['examples'])==measured,'CONTRACT_DRIFT')
        profile.append(dict(input_sha256=sha(pack(record['prompts'])),output_sha256=hashes[raw],
                            status_sha256=items[query]))
    return profile


def verify_run(tag,measured,names,usage):
    doc=receipt(tag)
    scope=replay(tag,'v41',artifact=CONTRACT_WHEEL)
    config=doc['native_preflight']
    check(doc['build']['sha256']==CONTRACT_WHEEL and finished(doc) and not doc['qualification_granted']
          and doc['release']['reason']=='completed' and doc['listener']['socket_only']
          and doc['listener']['business_status']==404 and config['plugin'] and
          config['launch']==documented_command(usage,'v41',8)
          and config['measure'] is measured and doc['listener']['measure'] is measured
          and not doc['closed'] and all(r['profile']=='v41-tp2-ep2' and r['capacity']==8 and
          r['tp']==r['ep']==[0,1] for r in doc['profiles']),'WRONG_INSTANCE')
    if not measured:
        deployed(doc,CONTRACT_WHEEL)
    expected={(p,'dcat') for p in names}
    if not measured:
        expected|={(p,'cfe') for p in names}|{('quant.scale_overestimate','reopen')}
    check(validate_routes(doc,scope['group'])==expected,'MISSING_ROUTE')
    data,hashes=evidence_files(tag)
    rows=[]
    for step in doc['validated']:
        public=step['public']
        spec=names[public]['semantic']
        check(step['site']==V41[2] and step['native_serve'] and step['measured_native'] is measured and
              not step['real_elf'] and step['audit'] and step['recovered'] and
              (step['primitive'],step['row'],step['semantic'],step['adapter'],step['consumer'])==
              (spec['mode'],spec['row'],spec['semantic_version'],spec['adapter_version'],spec['consumer']),
              'ROW_DEFINITION')
        samples=sample_proof(step,data,hashes,names[public],measured)
        w=waves(step)
        valid=(step['passed'] and all(r['metrics'] and r['idle_audit'] for r in step['ranks'])
               if measured else case_passed(step,names[public],scope['group']['ranks']))
        rows.append(dict(public=public,route=step['mode'],row=step['row'],proof=samples,waves=w,
                         site=step['site'],consumer=step['consumer'],recovered=step['recovered'],
                         legacy_scope=names[public]['legacy'][0]['scope'],role=names[public]['profiles']['v41']['role'],
                         audited=step['audit'],verified=bool(valid),off_delta=step['off_token_difference'],
                         text_delta=step['changed_text'],token_delta=step['changed_tokens'],
                         ranks=[dict(rank=r['rank'],metrics=r['metrics'],writes=r['physical_writes'],
                                     snapshots=r['physical_recovery']) for r in step['ranks']]))
    return dict(window=tag,sha256=sha((ROOT/(tag+'-review.json')).read_bytes()),
                scope=scope,linux=linux_checks(tag,doc),rows=rows,measurement=measured)


def compare(formal,baseline,measure):
    names,usage=installation(CONTRACT_WHEEL)
    primary=verify_run(formal,False,names,usage)
    diagnostic=verify_run(measure,True,names,usage)
    runs_match(primary['scope'],diagnostic['scope'])
    controls=originals(formal,baseline,receipt(formal))
    merged=[]
    for name in sorted(names,key=lambda k:(names[k]['semantic']['row'],k)):
        routes=[s for s in primary['rows'] if s['public']==name]
        sample,=[s for s in diagnostic['rows'] if s['public']==name]
        check(all([p['input_sha256'] for p in row['proof']]==[p['input_sha256'] for p in sample['proof']]
                  for row in routes),'SAMPLE_VARIATION')
        merged.append(dict(public=name,row=sample['row'],formal={x['route']:x['verified'] for x in routes},
                           independent_measurement=sample['verified'],consumer=sample['consumer'],
                           recovery=all(r['audited'] and r['recovered'] for r in [*routes,sample])))
    return dict(build=CONTRACT_WHEEL,baseline=baseline,exact_control=controls,
                control_sha256=sha((ROOT/(formal+'-control.json')).read_bytes()),
                product=primary,diagnostic=diagnostic,rows=merged,
                real_weights=False,field_elf=False,a3_hardware=False,qualification_granted=False)


def bind_review(items, measurement, decisions, proof_sha):
    expected={('v41',item['public']) for item in items}
    check(len(items)==len(expected)==len(measurement)==len(decisions)
          and expected==set(decisions)=={('v41',r['public']) for r in measurement},'MANUAL_SET')
    linked=[]
    for item in items:
        name=item['public']
        decision=decisions['v41',name]
        fact,=[r for r in measurement if r['public']==name]
        check(item['row']==fact['row']==int(decision['row']) and
              decision['evidence_sha256']==proof_sha and
              item['routes']==sorted(k for k,v in fact['formal'].items() if v),'MANUAL_BINDING')
        check(not item['calculation_reuse'] and not item['mechanism_reference'],'CROSS_CAPACITY_REUSE')
        if fact['independent_measurement'] and fact['recovery'] and all(fact['formal'].values()):
            linked.append(name)
            item.update(mechanism=decision['level'],mechanism_reference=proof_sha,calculation_reuse=False,
                        independent_review=decision)
        else:
            check(decision['level']=='证据不足','UNPROVEN_MECHANISM')
    return sorted(linked)


def reviewed(formal,baseline,measure,load):
    from gates_admission21 import evidence
    from projection_review21 import decisions, CONTRACTS, pinned
    pinned(ROOT.parent.parent/'fault-contracts-41.json',CONTRACTS)
    path=ROOT/'v41-multi-dev7.json'
    table=ROOT/'v41-multi-dev7.tsv'
    proof=compare(formal,baseline,measure)
    check(pack(proof)==path.read_bytes(),'MULTI_REPLAY')
    result=evidence('v41',formal,baseline,load,wheel=CONTRACT_WHEEL)
    check(result['scope']==proof['product']['scope'] and result['control']==proof['exact_control'],
          'MIXED_CONTROLS')
    result['linked']=bind_review(result['records'],proof['rows'],decisions(table),sha(path.read_bytes()))
    result['independent_measurement']=dict(window=measure,source=path.name,sha256=sha(path.read_bytes()),
                                          review_sha256=sha(table.read_bytes()))
    # A fresh, independently reviewed calculation substitutes for historical reuse here.
    result['reuse']=False
    result['measured']=len(result['linked'])==len(result['records'])
    return result


def checked_measurements(result):
    measure=result['independent_measurement']['window']
    check(result==reviewed(result['window'],result['baseline'],measure,result['load']),'MEASUREMENT_DRIFT')
    return [measure+'-review.json','v41-multi-dev7.tsv','v41-multi-dev7.json']


if __name__=='__main__':
    import sys
    result=compare(*sys.argv[1:])
    (ROOT/'v41-multi-dev7.json').write_bytes(pack(result))
    for key in ('product','diagnostic'):
        cases=result[key]['rows']
        print(key,len(cases),sum(r['verified'] for r in cases),sum(r['off_delta'] for r in cases))
