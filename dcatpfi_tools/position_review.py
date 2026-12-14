"""Single-site proposal and local evidence review. Never grants qualification."""
from pathlib import Path
from .position_adapter import development
from .position_groups import require,review
from .records import load,sha_file,digest


def propose(facts_file,request_file,rules_file,module):
    facts=load(facts_file)
    name='b3.row19.accumulation_precision'
    review(facts)
    rules=load(rules_file)
    selection=development(facts,{name:rules[name]})[name]
    require(any(x['module']==module for x in selection['shared']),'NO_SHARED_CANDIDATE')
    request=load(request_file)
    require(request.get('temperature')==0 and request.get('n',1)==1 and
            isinstance(request.get('prompt'),str) and 1<=request['max_tokens']<=4,'SERIAL_B1')
    site=module+'.weight'
    workers=[]
    for r in facts:
        g=r['geometry']
        p=r['params'][site]
        e=r['events'][module]
        require(module in g['vocab_shards'] and r['pid']>0,'VOCAB_OWNER')
        require(p['module']==module and p['aliases']==1 and p['dtype']=='bfloat16' and
                len(p['shape'])==2 and p['shape'][1]>=32 and not p['nz'],'BF16_WEIGHT_REQUIRED')
        require(not e.get('ambiguous_weight') and e['dispatch_calls']==e['consumer_calls']>0 and
                e['first']['shape']==e['last']['shape']==[1,p['shape'][0]] and
                'aten::mm' in e['operator'] and 'all_gather' in e['consumer'],'NEED_MM_TO_GATHER')
        workers.append(dict(rank=r['rank'],pid=r['pid'],geometry=g))
    return dict(facts_sha256=sha_file(facts_file),request_sha256=sha_file(request_file),
                rules_sha256=sha_file(rules_file),workers=workers,qualification_granted=False,
                rows={name:dict(candidate=True,trials=[site])})


def record(folder,plan_file,facts_file):
    path=Path(folder)
    manifest=load(path/'hashes.json')
    require(set(manifest)=={k+'.json' for k in ('base','repeat','arm','fault','close','after','result')},
            'INCOMPLETE_ARCHIVE')
    for f,h in manifest.items():require(sha_file(path/f)==h,'CHANGED_ORIGINAL')
    def get(k):return load(path/(k+'.json'))
    plan=load(plan_file)
    data=get('result')
    spec=data['spec']
    facts=load(facts_file)
    review(facts)
    require(not data['qualification_granted'] and data['restored'] and
            plan['facts_sha256']==sha_file(facts_file) and spec['plan_sha256']==sha_file(plan_file)
            and spec['request_sha256']==plan['request_sha256'] and spec['site'] in plan['rows'][spec['name']]['trials'],
            'BINDING_CHANGED')
    expected={w['rank']:w['pid'] for w in facts}
    require(spec['participants']==sorted(expected),'RANK_SET')
    require(get('base')==get('repeat')==get('after') and get('fault'),'BASELINE_OR_RECOVERY')
    for stage in ('arm','close'):
        ranks=get(stage)
        require(len(ranks)==len(expected) and {w['rank']:w['pid'] for w in ranks}==expected,'RANK_DRIFT')
        for w in ranks:
            require(not w.get('error') and w['name']==spec['name'] and w['site']==spec['site'],'TRIAL_ERROR')
            if stage=='close':
                require(w['restored'] and not w['failed'] and w['writes']==w['reads']>0 and w['changed']>0
                        and len(w.get('boundary',[]))==w['writes'],'NO_CONSUMER_PROOF')
    require(data['workers']==get('close') and data['evidence']==digest(
        [spec,get('base'),get('arm'),get('fault'),get('close'),get('after')]),'EVIDENCE_MISMATCH')
    return dict(name=spec['name'],site=spec['site'],state='LOCAL_DEVELOPMENT_ONLY',
                facts_sha256=sha_file(facts_file),manifest_sha256=sha_file(path/'hashes.json'),
                evidence=data['evidence'],qualification_granted=False)
