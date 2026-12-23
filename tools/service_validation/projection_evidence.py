"""Verify isolated, unarmed projection observations from an archived window."""
import hashlib
import json
from zipfile import ZipFile
from pathlib import Path


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def unarmed(folder, data, hashes, info, *, attention=False):
    source = 'attention' if attention else 'projection'
    marker = 'attention_survey' if attention else 'survey'
    def get(key):
        return json.loads(data['device/'+key+'.json'])

    inputs=folder/'in'
    manifest=json.loads(data['in/inputs.json'])
    check({k for k in manifest if k.endswith('_survey.py')}=={source+'_survey.py'}
          and 'index-protocol.json' not in manifest
          and all(Path(name).name==name and hashlib.sha256((inputs/name).read_bytes()).hexdigest()==sha
                  for name,sha in manifest.items()), 'SURVEY_INPUT_MANIFEST')
    artifact=inputs/info['build']['wheel']
    check(hashlib.sha256(artifact.read_bytes()).hexdigest()==info['build']['sha256'], 'SURVEY_WHEEL')
    with ZipFile(artifact) as wheel:
        expected={name:hashlib.sha256(wheel.read(name)).hexdigest()
                  for name in wheel.namelist() if name.endswith('.py')}
    check(not any(k.startswith('device/attempt-') or k in ('device/scoped-trial.json','device/initial.json')
                  for k in hashes) and get('completed')=={marker:True,'qualification_granted':False,'injections':0},
          'SURVEY_WRITE')
    original=get('survey-before')
    ranks=[w['rank'] for w in original['identity']]
    check(ranks and len(ranks)==len(set(ranks))==len({w['boot'] for w in original['identity']}),
          'SURVEY_RANKS')
    session=dict(service=original['service'],workers=original['identity'],
                 arguments=info['native_preflight']['launch'][2:],
                 build=manifest['build.json'],profile=manifest['profile.json'])
    check(get('identity')['id']==hashlib.sha256(json.dumps(session,sort_keys=True).encode()).hexdigest()
          and get('identity')['read_only'] is True, 'SURVEY_RECEIPT_ID')
    records={}
    for w in original['identity']:
        code=w['software']
        check(code['sha256']==info['installed']['sha256'] and code['version']==info['installed']['version']
              and 'site-packages' in code['root'] and f'fault_injection/b3/service_{source}_survey.py' in code['loaded']
              and all(expected.get(k)==v for k,v in code['loaded'].items()) and w['survey_only']
              and w['eager'] and w['measure'] and w['tp']==ranks,'SURVEY_DEPLOYMENT')
        key=f"device/{source}-{w['rank']}.jsonl"
        rows=[json.loads(line) for line in data[key].splitlines()]
        check(rows and all(x['boot']==w['boot'] and x['call']==i and x['rank']==w['rank']
              and x['tp']==ranks and x['qualified'] is False for i,x in enumerate(rows)), 'SURVEY_GENERATION')
        records[w['rank']]=rows

    def counts(state):
        check(state['identity']==original['identity'] and state['service']==original['service']
              and state['inflight']==0 and state['active_key'] is None and state['exit_code']==0
              and [r['rank'] for r in state['ranks']]==ranks,'SURVEY_SESSION')
        result={}
        for item in state['ranks']:
            v=item['value']
            t=v['trace']
            check(item['ok'] and v['owner'] is None and v['report']['idle'] and v['report']['pins']==0
                  and t['read_only'] and not t['pending'] and not t['failed'] and not t['dropped'],
                  'SURVEY_IDLE')
            result[item['rank']]=t['calls']
        return result

    profile=json.loads((inputs/'profile.json').read_bytes())
    return get, original, records, counts, profile


def review(folder, data, hashes, info):
    get,original,records,counts,profile=unarmed(folder,data,hashes,info)
    inputs=folder/'in'
    check(profile['operation']=='roles-measure' and profile['model'] in ('v41','q4'), 'SURVEY_PROFILE')
    prompts=([list(range(30+10*i,94+10*i-i%3)) for i in range(8)] if profile['model']=='v41'
             else json.loads((inputs/'prompts.json').read_bytes())['prompt'])
    start=counts(original)
    observed=[]
    for i,width in enumerate((1,3,8,1)):
        after=counts(get('survey-after-%s'%i))
        req=get('survey-%s'%i)
        check(req['prompts']==prompts[:width] and len(req['tokens'])==width and
              all(len(t)==4 for t in req['tokens']), 'SURVEY_INPUT')
        sample={}
        for rank,events in records.items():
            check(0<=start[rank]<after[rank]<=len(events), 'SURVEY_BOUNDS')
            calls=events[start[rank]:after[rank]]
            check(all(not c['truncated'] for c in calls), 'SURVEY_TRUNCATED')
            sample[str(rank)]=[dict((k,v) for k,v in row.items() if k!='boot') for row in calls]
        observed.append(dict(requested=width,request_sha256=hashes['device/survey-%s.json'%i],
                             response_sha256=hashes['device/survey-%s.raw'%i],steps=sample))
        start=after
    check(all(len(rows)==start[r] for r,rows in records.items()), 'SURVEY_TRAILING')
    return dict(protocol='projection-survey-v1', business=observed, qualified=False,
                actual_native_symbol=False, accumulator_proven=False, injections=0,
                jsonl_sha256={k:val for k,val in hashes.items() if k.startswith('device/projection-')})


def observe_target_read(name, model, *, deployment_ok, scope, prepare, close, runner, batch,
                        rows, positions, edge, receipt, prior=None):
    """Join one observed V2 target projection to its own committed decode prefix.

    positions is the independent valid device-position readback, before padding.
    This read-only verifier never installs a hook, runs a sampler or authorizes a write.
    """
    from dcatpfi_tools.service_transition_evidence import ExternalCacheScope
    from fault_injection.b3.readonly_v2_rows import RequestAttempt, forward_ranges, settle_forward
    from fault_injection.b3.service_admission import observe_role

    def stop(reason, decision='BLOCKED'):
        return dict(decision=decision, reason=reason, write_authorized=False, qualified=False)

    if type(scope) is not ExternalCacheScope:
        return stop('NO_CACHE_SCOPE')
    for phase, observations in (('prepare',prepare),('close',close)):
        condition=scope.review(phase,observations)
        if condition!='KV_CONDITION_ONLY':
            return stop(condition)
    who=receipt.get('attempt')
    if (type(who) is not RequestAttempt or who!=edge.get('attempt')
            or who.generation!=scope.generation or not any(
                (who.engine,who.rank,who.boot)==member[:3] for member in scope.members)
            or any(record.get(k)!=getattr(scope,k) for record in (edge,receipt)
                   for k in ('service','owner','domain'))):
        return stop('ATTEMPT_DRIFT')
    if who.role!='target':
        return stop('ASSISTANT_READ_ONLY','SKIP')
    axis=forward_ranges(runner,batch,rows)
    if axis['status']!='PARTIAL':
        return stop(axis['reason'])
    index=rows['request_to_row'].get(who.request)
    if index is None or who.slot!=axis['ranges'][index]['slot']:
        return stop('REQUEST_SLOT_DRIFT')
    span=axis['ranges'][index]
    left,right=span['forward']
    a,b=span['logits']
    # Only linear target verification and ordinary decode are interpreted.
    # A compacted row axis or a partial prefill needs separate observations.
    if (b-a!=right-left or type(positions) not in (tuple,list) or len(positions)!=axis['valid']
            or any(type(p) is not int or p<0 for p in positions[left:right])
            or any(positions[j]!=positions[j-1]+1 for j in range(left+1,right))):
        return stop('FORWARD_POSITION_AXIS')
    anchor=positions[left]
    pos=edge.get('position')
    if type(pos) is not int or not anchor<=pos<anchor+right-left:
        return stop('READER_OUTSIDE_FORWARD')
    drafts=receipt.get('drafts')
    if type(drafts) not in (tuple,list) or len(drafts)+1!=b-a:
        return stop('DRAFT_WIDTH')
    settled=settle_forward(anchor,drafts,receipt.get('returned'),receipt.get('rejected'),
                           receipt.get('scheduled'),receipt.get('final'),receipt.get('computed_end'),
                           attempt=who)
    if settled['status']=='UNKNOWN':
        return stop(settled['reason'])
    if pos>=settled['computed_end']:
        return stop('REJECTED_DRAFT','SKIP')
    if pos+1>=settled['final_end']:
        return stop('UNCOMMITTED_OUTPUT','SKIP')
    donor=pos-1 if pos>anchor else None
    if donor is None and type(prior) is dict:
        previous=prior.get('attempt')
        if (type(previous) is RequestAttempt and all(prior.get(k)==getattr(scope,k)
                for k in ('service','owner','domain'))):
            donor=previous.previous_position(prior,who,pos,recompute=receipt.get('recompute'))
    frame=dict(role=who.role,producer=who.producer,attempt=who,position_proven=True,
               phase='verify' if drafts else 'ordinary',predecessor=donor is not None,
               trigger=receipt.get('trigger'))
    result=observe_role(name,model,deployment_ok=deployment_ok,edge=edge,frame=frame,cache=condition)
    return dict(result,qualified=False,position=pos,previous_input=donor,
                last_input=settled['last_input'],settlement=settled['status'])
