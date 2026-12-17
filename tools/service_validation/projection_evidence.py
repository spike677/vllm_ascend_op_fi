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
