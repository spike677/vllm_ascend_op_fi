"""Replay a historical multi-case load failure. Do not change its window verdict."""
import json
from pathlib import Path


def require(ok, code):
    if not ok:
        raise ValueError(code)


def replay(root, output):
    if __package__:
        from .replay.load import review_load
        from .replay.receipts import pack, read, read_archive, sha
    else:
        from replay.load import review_load
        from replay.receipts import pack, read, read_archive, sha
    formal=read(output/'vt8-join.json')
    failure=read(output/'vtl8-failure.json')
    wheel=formal['artifact']
    initials=[]
    for window, archive in [('vt8',formal['formal_archive']),('vtl8',failure['archive'])]:
        data,hashes,proof=read_archive(root/('dcat-blue-1215-service-'+window))
        require(proof['archive']==archive and proof['build']['sha256']==wheel,'SEGMENT_ARTIFACT')
        def get(key):
            return json.loads(data['device/'+key+'.json'])
        initials.append(get('initial'))
    require(failure['guard_ended'] and failure['release']['removed'] and
            failure['release']['exit']==0 and failure['no_process_after']==[2,5] and
            not failure['passed'],'SEGMENT_RELEASE')
    def stable(d):
        return {k:v for k,v in d.items() if k not in ('boot','pid')}
    a,b=initials
    require([stable(i) for i in a['identity']]==[stable(i) for i in b['identity']]
            and all(x['boot']!=y['boot'] for x,y in zip(a['identity'],b['identity'],strict=True)),
            'SEGMENT_RUNTIME')
    info=dict(build=proof['build'],device=dict(image=get('begin')['image']))
    completed={}
    try:
        review_load(get,hashes,info,completed_case=completed.__setitem__)
    except ValueError as error:
        if str(error)!='CONSUMPTION':
            raise
    else:
        raise ValueError('SEGMENT_FIRST_ERROR_MISSING')
    require(list(completed)==[0] and 'representatives' not in info,'SEGMENT_BOUNDARY')
    first=completed[0]
    require(first['public']==get('load-0')['public']=='norm.variance_over'
            and get('load-1')['public']=='rope.position_row_swap'
            and first['passed'] and first['audit'] and all(first['conditions'].values())
            and len(first['restored'])==3 and all(t['recovery_result']=='state_verified'
            and not t['off_token_difference'] for t in first['restored']),'SEGMENT_EVIDENCE')
    final=[]
    for i,old in enumerate(failure['representatives']):
        last=get(f'attempt-0/load-{i}/close')
        counts=[dict(rank=r['rank'],**r['final']['attempts'],error=r['final']['first_failure'])
                for r in last['ranks']]
        require(counts==old['stages']['close'],'SEGMENT_FIRST_RECEIPT')
        final.append(counts)
    sites={}
    for public, trial in formal['variants'].items():
        recipe=trial['recipe']
        if recipe['role']!='norm':
            continue
        require(recipe['consumer']=='dsa_v41_forward' and set(trial['routes'])==(
                    {'dcat','cfe','reopen'} if public=='norm.output_gain' else {'dcat','cfe'})
                and all(r['audit'] and r['recovery']=='state_verified' for r in
                        [*trial['routes'].values(),trial['measurement']]), 'SEGMENT_FORMAL')
        def view(report):
            return {i:{k:v for k,v in rank.items() if k not in ('permit','witness','reason')}
                    for i,rank in report['sites'][recipe['name']]['discovery'].items()}
        require(view(a)==view(b) and set(view(a))=={'0','1'},'SEGMENT_DISCOVERY')
        reasons=[r.get('reason') for r in b['sites'][recipe['name']]['discovery'].values()]
        require(reasons==([None]*2 if public==first['public'] else
                         ['ValueError SERVICE_TRIAL_TARGET']*2),'SEGMENT_PERMISSION')
        sites[public]=dict(load_reasons=reasons,static_view_sha256=sha(pack(view(a))),reader=recipe['consumer'],
                           recovery=recipe['restore'],loaded_in_this_segment=public==first['public'])
    require(len(sites)==3,'SEGMENT_COVERAGE')
    return dict(artifact=wheel,formal_archive=formal['formal_archive'],load_archive=proof['archive'],
                direct_case=first,contracts=sites,rank_totals=final,
                scope='dev1508 V4.1 A2 TP2/EP2. Compare structural discovery only. Boot, object witness and permits remain local.',
                first_error='CONSUMPTION',failed_case=get('load-1')['public'],
                whole_window_passed=False,qualification_granted=False)
