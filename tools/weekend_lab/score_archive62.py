"""Offline fixed baseline scoring from authenticated measurement or formal per-request data."""
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from q4_compare19 import pack
from q4_preflight19 import check, read, sha
from score_reference62 import triple, log_row
from service_review20 import OUTPUT, read_archive
from service_recovery20 import BLUE


def permits_off_pair(artifact,row):
    """Validate a sealed token-only trial before reading the two extra OFF RPCs."""
    from service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_WHEEL, RANGE_V41_WHEEL
    routes={OUTPUT_WHEEL:(23,'projection.nonfinite','output_inf','3.1.0'),
            REPLAY_OUTPUT_WHEEL:(23,'projection.nonfinite','output_inf','3.2.0'),
            RANGE_V41_WHEEL:(39,'matmul.accumulation_range','full_k_cancellation','3.0.0')}
    return routes.get(artifact)==tuple(row.get(k) for k in ('row','public','primitive','semantic'))


def steps(index,get,waves,legacy,previous):
    def boundary(label):
        ranks=get(label)['ranks']
        t=[r['value']['trace'] for r in ranks]
        check({r['rank'] for r in ranks}=={0,1} and len(t)==2 and t[0]==t[1] and
              not t[0]['failed'] and not t[0]['dropped'],'TRACE_DRIFT')
        return t[0]['calls']
    def size(name):
        return sum(len(row) for row in get(name)['tokens'])
    def backwards(hi,name):
        left=size(name)
        stop=hi
        while hi>0 and left>0:
            left-=index[hi-1]['shape'][0]
            hi-=1
        check(left==0 and hi<stop,'PARTIAL_CALL')
        return list(range(hi+1,stop+1))
    works=['first','later'] if legacy else ['work-'+str(i) for i in range(waves)]
    anchors=['a','b'] if legacy else ['query-'+str(i) for i in range(waves)]
    calls=[boundary(k) for k in anchors]
    check(all(0<a<b<=len(index) for a,b in zip(calls,calls[1:])),'WORK_INTERVAL')
    intervals=[list(range(a+1,b+1)) for a,b in zip(calls,calls[1:])]
    check(all(sum(index[x-1]['shape'][0] for x in span)>=size(k)
              for span,k in zip(intervals,works[1:],strict=True)),'WORK_SIZE')
    # If a preceding idle boundary exists, first-wave prefill can add rows.
    # The latest possible end still leaves the required number of work rows.
    # All competing assignments must agree before using any reference score.
    lower=max((x for x in previous if x<calls[0]),default=None)
    if lower and sum(item['shape'][0] for item in index[lower:calls[0]])!=size('base')+size(works[0]):
        # The first request must emit its tokens on separate consecutive
        # generation steps. Only use fully observed requests at this boundary.
        base=list(range(lower+1,calls[0]-max(map(len,get(works[0])['tokens']))+1))
    else:
        base=backwards(backwards(calls[0],works[0])[0]-1,'base')
    after=list(range(calls[-1]+1,boundary('idle')+1))
    check(after and after[-1]<=len(index),'OFF_INTERVAL')
    return [base,intervals[-1],after]


def report(tag):
    src=Path('.codex-tmp/dcat-blue-1215-service-'+tag)
    doc=read(OUTPUT/(tag+'-review.json'))
    d,h,info=read_archive(src)
    check(info['archive']==doc['archive'] and info['build']==doc['build']
          and doc['device']['result']=='FINISHED' and doc['guard_ended']
          and not doc['qualification_granted'],'RECEIPT')
    legacy=tag=='r5'
    profiles=doc['profiles']
    check(len(profiles)==2 and {p['rank'] for p in profiles}=={0,1} and
          len({p['profile'] for p in profiles})==1 and
          BLUE.get(profiles[0]['profile'])==doc['device']['image'],'SCORE_IMAGE')
    q4=profiles[0]['profile']=='q4-tp2'
    if not legacy:
        check(('--skip-tokenizer-init' in doc['native_preflight']['launch'])==(not q4),'SCORE_TOKENIZER')
    scope_path=OUTPUT/(tag+'-scope.json')
    deployment=None
    if scope_path.is_file():
        scope=read(scope_path)
        check(scope['group']['archive']==info['archive'] and scope['artifact']==doc['build']['sha256']
              and scope['verified_routes']>0,'SCORE_SCOPE')
        deployment=scope['group']['deployment_sha256']
    elif tag=='qad7':
        group=read(OUTPUT/'q4-dev7.json')['scope']['group']
        check(group['archive']==info['archive'],'PROJECTION_SCOPE')
        deployment=group['deployment_sha256']
    identity=dict(image=doc['device']['image'],model=doc['model'],profiles=profiles,
                  launch=doc.get('native_preflight',{}).get('launch'),build=doc['build']['sha256'])
    paths=['device/logits-rank-'+r+'/' for r in ('0','1')]
    def index(root):
        return [json.loads(x) for x in d.get(root+'index.jsonl',b'').splitlines()]
    idx=index(paths[0])
    check(idx==index(paths[1]),'LOGIT_RANKS')
    for i,item in enumerate(idx,1):
        check(i==item['step'] and item['dtype']=='torch.bfloat16' and
              item['shape'][1]==248320 and all(h[p+f'{i:05d}.bin']==item['sha256'] for p in paths),
              'SCORE_VOCAB_OR_HASH')
    previous=[]
    if idx:
        for path,blob in d.items():
            if path.endswith(('/idle.json','-idle.json')) and path.startswith('device/'):
                ranks=json.loads(blob).get('ranks',[])
                calls=[x.get('value',{}).get('trace',{}).get('calls') for x in ranks]
                if calls and all(c==calls[0] for c in calls) and type(calls[0]) is int:
                    previous.append(calls[0])
    cases=[]
    needed=set()
    for row in doc['validated']:
        if row['mode']!='dcat':
            continue
        check(row['passed'] and row['audit'] and row['recovered'],'NO_VALID_ROUTE')
        stem=('row'+str(row['row'])+'-'+row['primitive']+'-' if legacy else
              'attempt-0/'+row['primitive']+'-dcat/')
        def get(label):
            return json.loads(d['device/'+stem+label+'.json'])
        waves=len(row['ranks'][0]['waves'])
        check(all(len(r['waves'])==waves for r in row['ranks']) and waves>=2,'WAVE_COUNT')
        labels=['base','later' if legacy else 'work-'+str(waves-1),'restored']
        fn=['device/'+stem+k for k in labels]
        check(all(row['command_and_result_sha256'][stem+k]==h['device/'+stem+k+'.json']
                  for k in labels) and get('result')['audit'] and
              get('close')['recovery_proven'],'STAGE_LINK')
        parts=[get(k) for k in labels]
        spans=steps(idx,get,waves,legacy,previous) if idx else [[],[],[]]
        needed.update(f+'.raw' for f in fn)
        pair_paths=['device/'+stem+'score-'+k for k in ('base','restored')]
        if any(f+'.json' in d for f in pair_paths):
            check(not q4 and permits_off_pair(info['build']['sha256'],row)
                  and doc['listener']['measure'] and not idx and all(f+'.json' in d for f in pair_paths),
                  'OFF_SCORE_SCOPE')
            needed.update(f+'.raw' for f in pair_paths)
        needed.update(paths[0]+f'{i:05d}.bin' for span in spans for i in span)
        cases.append((row,parts,fn,spans))
    selected={}
    with tarfile.open(src/'evidence.tar.gz','r|gz') as t:
        for m in t:
            if m.isfile() and m.name in needed:
                data=t.extractfile(m).read()
                check(sha(data)==h[m.name] and m.name not in selected,'TRACE_SOURCE')
                selected[m.name]=data
    check(needed==selected.keys(),'MISSING_RECEIPTS')
    def block(span):
        rows=[]
        for step in span:
            x=idx[step-1]
            vectors=np.frombuffer(selected[paths[0]+f'{step:05d}.bin'],dtype='<u2').reshape(x['shape'])
            rows.extend(log_row(v,step,n) for n,v in enumerate(vectors))
        return rows
    result=[]
    seen=set()
    for row,parts,fn,spans in cases:
        values=[(v,selected[f+'.raw']) for v,f in zip(parts,fn,strict=True)]
        ids=[json.loads(raw)['id'] for _,raw in values]
        check(all(isinstance(k,str) and k for k in ids) and len(set(ids))==3 and not seen.intersection(ids),
              'SCORE_REQUEST_REUSED')
        seen.update(ids)
        matched=triple(values,[block(span) for span in spans],skip_text=not q4)
        matched.update(row=row['row'],public=row['public'],semantic=row['semantic'],
            stages=[dict(file=f,request_id_sha256=sha(rid.encode()),record=h[f+'.json'],raw=h[f+'.raw'],steps=stepset)
                    for f,rid,stepset in zip(fn,ids,spans,strict=True)])
        names=[f.rsplit('/',1)[0]+'/score-'+k for f,k in zip((fn[0],fn[-1]),('base','restored'))]
        if all(f+'.raw' in selected for f in names):
            from service_choice33 import choices
            from tools.service_validation.off_score_pair import pair
            docs=[json.loads(d[f+'.json']) for f in names]
            check(docs[0]['ended']<=parts[0]['started']<parts[-1]['ended']<=docs[1]['started']
                  and all(x['prompts']==parts[0]['prompts'] for x in docs),'OFF_SCORE_REQUEST')
            records=[selected[f+'.raw'] for f in names]
            extra_ids=[json.loads(x)['id'] for x in records]
            check(len(set(extra_ids))==2 and not seen.intersection(extra_ids),'OFF_SCORE_REUSED')
            seen.update(extra_ids)
            off=pair(*(choices(raw,data) for raw,data in zip(records,docs,strict=True)))
            off['files']=[dict(path=f,record=h[f+'.json'],raw=h[f+'.raw']) for f in names]
            off['same_as_token_protocol']=[v['tokens']==r['tokens'] for v,r in zip(docs,(parts[0],parts[-1]))]
            matched['separate_off_pair']=off
        result.append(matched)
    check(result and len({x['public'] for x in result})==len(result),'DUPLICATE_RESULT')
    return dict(tag=tag,model='q4' if q4 else 'v41',sample=not q4,
                measured=bool(idx) or doc.get('listener',{}).get('measure',False),
                archive=info['archive'],wheel=doc['build']['sha256'],image=doc['device']['image'],
                deployment_sha256=deployment,installation=doc['installed']['version'],
                environment_sha256=sha(pack(identity)),profiles=profiles,profile_sha256=sha(pack(profiles)),
                trace_index=[h.get(p+'index.jsonl') for p in paths],
                reference='baseline.token_ids',policy='common_prefix_including_first_difference_if_scored',
                qualification_granted=False,results=result)


if __name__=='__main__':
    for tag in sys.argv[1:]:
        out=report(tag)
        (OUTPUT/(tag+'-scores.json')).write_bytes(pack(out))
        for m in out['results']:
            a=m['score']
            print(tag,m['public'],m['effective'],m['requested'],m['trace'],
                  '' if not a else round(a['fault']['delta_nll'],6))
