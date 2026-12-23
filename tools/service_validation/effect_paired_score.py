"""Score verified temperature comparisons. Uses Python's standard library only.

Response-level judgements are supplied separately, keyed only by prompt and
output. Neither mode nor lifecycle stage contributes to a label.
"""
from collections import Counter
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import json

STAGES=('baseline','active','after')
MODES=('greedy','random')
ANSWERS=('correct','wrong','unfinished','unclear','unanswered')
TAGS=('incoherent','switch','fragment')


def require(ok,message):
    if not ok:
        raise ValueError(message)


def identity(prompt,text):
    return sha256(json.dumps([prompt,text],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def lexicon(raw,run):
    pairs=[(int(k),v) for k,v in raw['candidates']]
    pool=dict(pairs)
    require(len(pool)==len(pairs)==len(set(pool.values()))==run['pool']
            and all(0<=i<run['vocabulary'] and len(ch)==1 for i,ch in pairs)
            and sha256(repr(sorted(pairs)).encode()).hexdigest()
            ==raw['pool_sha256']==run['pool_details']['pool_sha256'],'POOL_IDENTITY')
    return pool


def token_obs(ids,pool):
    total=len(ids)
    require(total>0,'EMPTY')
    same=sum(a==b for a,b in zip(ids,ids[1:]))
    run=max(len(list(g)) for _,g in groupby(ids))
    # Check three consecutive copies, distinguishing a repeated phrase from
    # a run of a single token. Token boundaries stay inside each response.
    phrase=next((w for w in range(2,5) for i in range(total-3*w+1)
                 if len(set(ids[i:i+w]))>1 and ids[i:i+w]*3==ids[i:i+3*w]),0)
    symbols=''.join(pool[x] for x in ids if x in pool)
    return dict(adjacent=same,pairs=total-1,run=run,period=phrase,
                repeats=run>=3 or bool(phrase),candidates=symbols,
                unique_candidates=len(set(symbols)))


def observations(records,stage,pool,labels):
    result=[]
    for pair in records:
        req=pair['payload']
        response=pair[stage]
        ids=response['token_ids']
        key=identity(req['prompt'],response['text'])
        obs=token_obs(ids,pool)
        # Verify a decoded pool token really appeared in the returned text.
        require(not (Counter(obs['candidates'])-Counter(response['text'])),'POOL_TEXT')
        result.append(dict(case=pair['case'],id=response['id'],key=key,
                           finish=response['finish'],tokens=len(ids),
                           exact=ids==pair['baseline']['token_ids'],
                           **obs,**labels.get(key,{})))
    return result


def describe(rows,task):
    lengths=[r['tokens'] for r in rows]
    candidates=''.join(r['candidates'] for r in rows)
    info=dict(n=len(rows),tokens=sum(lengths),mean_length=sum(lengths)/len(rows),
              range=[min(lengths),max(lengths)],exact=sum(r['exact'] for r in rows),
              length=sum(r['finish']=='length' for r in rows),
              stop=sum(r['finish']=='stop' for r in rows),
              adjacent=sum(r['adjacent'] for r in rows),pairs=sum(r['pairs'] for r in rows),
              longest=max(r['run'] for r in rows),run3=sum(r['run']>=3 for r in rows),
              repeats=sum(r['repeats'] for r in rows),
              candidate_responses=sum(bool(r['candidates']) for r in rows),
              candidate_count=len(candidates),unique_candidates=len(set(candidates)),
              duplicate_in_reply=sum(len(r['candidates'])-r['unique_candidates'] for r in rows))
    if task=='effect.output_degrade':
        for r in rows:
            require(r.get('answer') in ANSWERS and type(r.get('self_corrected')) is bool
                    and r.get('reason') and (not r['self_corrected'] or r['answer']=='correct'),
                    'ANSWER_LABEL')
        info.update({k:sum(r['answer']==k for r in rows) for k in ANSWERS})
        info['self_corrected']=sum(r['self_corrected'] for r in rows)
    if task=='effect.garbled':
        for r in rows:
            require('tags' in r and type(r['tags']) is list and set(r['tags'])<=set(TAGS)
                    and len(set(r['tags']))==len(r['tags']), 'TEXT_LABEL')
        info.update({k:sum(k in r['tags'] for r in rows) for k in TAGS})
        info['any_label']=sum(bool(r['tags']) for r in rows)
        info['overlapping']=sum(len(r['tags'])>1 for r in rows)
    return info


def transitions(before,during):
    require([r['case'] for r in before]==[r['case'] for r in during],'PAIRED_CASES')
    out={}
    for x,y in zip(before,during):
        out.setdefault(x['answer']+'->'+y['answer'],[]).append(x['case'])
    return out


def score(evidence,support,labels):
    pool=lexicon(support,next(r for r in evidence['runs'] if r['name']=='effect.rare_char'))
    summary={}
    samples=[]
    keys=set()
    for run in evidence['runs']:
        name=run['name']
        tag=run['tag']
        require(tag not in summary and len(run['records'])==16,'RUN')
        details={}
        for mode in MODES:
            records=[r for r in run['records'] if r['mode']==mode]
            require(len({p['case'] for p in records})==len(records)==8,'CASES')
            obs={s:observations(records,s,pool,labels) for s in STAGES}
            detail={s:describe(obs[s],name) for s in STAGES}
            for s,rows in obs.items():
                samples.extend(dict(tag=tag,mode=mode,stage=s,**r) for r in rows)
                if name in ('effect.output_degrade','effect.garbled'):
                    keys.update(r['key'] for r in rows)
            if name=='effect.output_degrade':
                detail['active_vs_baseline']=transitions(obs['baseline'],obs['active'])
                detail['after_vs_baseline']=transitions(obs['baseline'],obs['after'])
            waves=run['waves'].values()
            bounds=[sum(w['changed_bounds'][mode][i] for w in waves) for i in (0,1)]
            require(sum(w[mode+'_rows'] for w in waves)==detail['active']['tokens']
                    and 0<=bounds[0]<=bounds[1]<=detail['active']['tokens'],'COUNTERS')
            detail['changed_bounds']=bounds
            details[mode]=detail
        summary[tag]=dict(name=name,cap=run['cap'],
                          changed=sum(w['changed'] for w in run['waves'].values()),
                          eligible=sum(w['logical_rows'] for w in run['waves'].values()),
                          mixed=sum(w['mixed_calls'] for w in run['waves'].values()),**details)
    require(keys==set(labels) and len(samples)==len({r['id'] for r in samples})
            ==evidence['completions'],'SCORE_ROSTER')
    return dict(summary=summary,samples=samples)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    args=parser.parse_args()
    def read(k):
        return json.loads((args.path/(k+'.json')).read_bytes())
    result=score(read('verified'),read('candidate-support'),read('judgements'))
    require(result==read('scored'),'SCORE_MISMATCH')
    print('OK',len(result['summary']),'cycles',len(result['samples']),'responses')


if __name__=='__main__':
    main()
