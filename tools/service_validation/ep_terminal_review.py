"""Reconcile the two request suffixes with physical EP receipts.

The two incoming DP schedulers may reorder requests. Within each wave
the two uncached prefill lengths must be distinct. Do not infer membership
from submission order, response IDs or the expert chosen by a prior run.
"""
from collections import Counter
from hashlib import sha256
import json

from .dedicated_review import require
from .visual_cases import previous_request,previous_samples


def inputs(images,rows,indices):
    require([v['index'] for v in rows]==indices and len(rows)==2,'ENDPOINTS')
    prompts=[]
    for i,v in zip(indices,rows,strict=True):
        payload=previous_request(images[i],i)
        raw=json.dumps(payload,sort_keys=True).encode()
        body=v['response']
        tokens=body['prompt_token_ids']
        usage=body['usage']
        require(sha256(raw).hexdigest()==v['input_sha256'] and
                len(tokens)==usage['prompt_tokens'] and usage['completion_tokens']==4 and
                not (usage.get('prompt_tokens_details') or {}).get('cached_tokens'),'PROMPT_DRIFT')
        prompts.append(tokens)
    full,short=prompts
    require(1<len(short)<len(full) and full[:len(short)]==short,'CONTINUATION_PREFIX')
    return {len(t):dict(index=i,tail=t[-2:],input_sha256=v['input_sha256'])
            for i,v,t in zip(indices,rows,prompts,strict=True)}


def prefill(pair,group,layout,expected):
    """This follows the independent physical address and reader check in routes()."""
    left,right=pair
    require(left['ids']==right['ids'] and left['extent']==right['extent'] and
            left['step']==right['step'],'TERMINAL_STEP')
    dest={e:r for r,owned in zip(layout.members,layout.slots,strict=True) for e in owned}
    selected=Counter()
    observed=[]
    for dp,r in enumerate(pair):
        frame=r['frame']
        if frame['dummy']:
            continue
        start=dp*r['extent']
        for n,state in zip(frame['counts'],frame['requests'],strict=True):
            if n>1:
                require(n in expected,'TERMINAL_LENGTH')
                old,new=left['ids'][start+n-2:start+n]
                experts=sorted(set(old).intersection(new))
                ranks=[dest[e] for e in experts]
                selected.update(ranks)
                observed.append(dict(engine=dp,step=r['step'],length=n,request=state,
                                     experts=experts,owners=ranks,**expected[n]))
            start+=n
    for rank,r in zip(group,pair,strict=True):
        require(r['adjacent']==selected[rank],'TERMINAL_OWNER')
        if r['reads']:
            require([v['role']for v in r['reads']]==['w13','w2'] and
                    all(v['eligible']==v['restored']==selected[rank] and v['source_intact']
                        and 0<=v['changed']<=selected[rank] for v in r['reads']),'TERMINAL_RESTORE')
        else:
            require(not selected[rank],'TERMINAL_MISSING_READER')
    return observed


def check(doc,label,images,layout,group):
    batches=previous_samples()
    before=inputs(images,doc(label+'-base'),batches[0])
    require(inputs(images,doc(label+'-restored'),batches[0])==before,'OFF_INPUT')
    cursor=0
    seen=set()
    evidence=[]
    for i,indices in enumerate(batches):
        wave=doc(label+'-wave-'+str(i))
        prompt=inputs(images,wave,indices)
        for record in wave:
            ids=record['response']['prompt_token_ids']
            require(ids[16:82]==[248053]+[248056]*64+[248054],'TERMINAL_IMAGE')
        require(i or prompt==before,'ON_INPUT')
        require(set(prompt)=={101,93} and prompt[93]['tail']==[1829,4874]
                and prompt[101]['tail']==[248068,248069],'TERMINAL_SUFFIX')
        ranks=doc(label+'-query-'+str(i))['ranks']
        records=[r['value']['report']['records'] for r in ranks]
        rows=[]
        for pair in zip(*(x[cursor:] for x in records),strict=True):
            rows.extend(prefill(pair,group,layout,prompt))
        require(sorted(x['length'] for x in rows)==sorted(prompt),'UNMATCHED_INPUT')
        for x in rows:
            require(x['request'] not in seen,'REPEATED_PREFILL')
            seen.add(x['request'])
        evidence.append(rows)
        cursor=len(records[0])
    return evidence
