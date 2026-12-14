"""Independent, offline Qwen4 trial summary. Keep full evidence at site."""
import argparse
import hashlib
import json
from pathlib import Path

def require(test,why):
    if not test:
        raise ValueError(why)

def check(root,row,expected):
    def sha(data):
        return hashlib.sha256(data).hexdigest()
    facts=json.loads((root/'field.json').read_bytes())
    require(sha(json.dumps(facts,sort_keys=True).encode())==expected,'IDENTITY_CHANGED')
    require(row in facts['profile'],'WRONG_PROFILE')
    ids={w['rank']:w['pid'] for w in facts['workers']}
    require(len(facts['workers'])==2 and set(ids)=={0,1},'WORKERS')
    out=root/('row-'+str(row))
    def read(key):
        return json.loads((out/(key+'.json')).read_bytes())
    sums=read('SHA256SUMS')
    require(set(sums)=={p.name for p in out.iterdir()}-{'SHA256SUMS.json'},'INCOMPLETE_SET')
    for name,h in sums.items():
        f=out/name
        require(f.is_file() and not f.is_symlink() and sha(f.read_bytes())==h,'DAMAGED '+name)
    detail=dict(row=row,identity=expected,evidence_sha256=sha((out/'SHA256SUMS.json').read_bytes()),
                image=facts['host']['image'],qualification_granted=False)
    if 'failure.json' in sums:
        return dict(detail,status='STOP_REQUIRED',error=read('failure')['traceback'].strip().splitlines()[-1][:200])
    res=read('result')
    require(res['complete'] and res['reviewed_sha']==expected and res['qualification_granted'] is False,'RESULT')
    requests=set()
    def tokens(k):
        reply=read(k)
        if row in (16,17,32):
            raw=read(k+'-chat')
            require(len(raw['choices'])==1 and raw['choices'][0]['token_ids']==reply['choices'][0]['token_ids'],'VISION')
        else:
            raw=reply
        require(raw['id'] and raw['id'] not in requests,'REQUEST_REUSE')
        requests.add(raw['id'])
        choices=sorted(raw['choices'],key=lambda c:c['index'])
        require([c['index'] for c in choices]==list(range(8 if row==10 else 1)),'INDICES')
        require(all(c['token_ids'] and all(type(t) is int and t>=0 for t in c['token_ids']) for c in choices),'TOKENS')
        return [c['token_ids'] for c in choices]
    base=tokens('long-base0' if row==6 else 'base0')
    for stage in ('observe','inject'):
        label=str(row)+'-'+stage
        cmp=read(label+'-comparison')
        require(cmp['hit'] and cmp['qualification_granted'] is False,'NO_HIT')
        for op in ('arm','close','audit'):
            replies=read(label+'-'+op)
            require(len(replies)==2 and {w['rank']:w['pid'] for w in replies}==ids,'WORKER_CHANGED')
            for w in replies:
                require(not w.get('error'),'WORKER_ERROR')
                if op=='audit':
                    require(w['idle'],'NOT_IDLE')
                    continue
                require(w['owner']=='field-'+expected[:16]+'-'+label,'OWNER_CHANGED')
                if op!='close':
                    continue
                require(w['restored'] and w['site'],'NOT_RESTORED')
                if w.get('non_owner'):
                    require(row==12 and not any(w[k] for k in ('reads','writes','proof','changed')),'NON_OWNER')
                    continue
                require(w['reads']>0 and w['calls']>0,'NO_CONSUMER')
                if stage=='observe':
                    require(w['writes']==w['changed']==0,'OBSERVE_WRITE')
                else:
                    require(w['writes']>0 and w['changed']>0,'NO_WRITE')
                    require(len(w['proof']) in {2:(1,),12:(1,),21:(1,2)}.get(row,(0,)),'PROOF')
                    require(all(p['before_sha256']==p['restored_sha256'] for p in w['proof']),'BYTES')
            if op=='close':
                require(sum(not w.get('non_owner') for w in replies)==(1 if row==12 else 2),'OWNERSHIP')
                detail[stage]=dict(counts=[[w[k] for k in ('rank','writes','reads','changed')] for w in replies],
                                   sites=[w['site'] for w in replies],answer_changed=cmp['text_changed'],
                                   answer_restored=cmp['text_restored'],exact=cmp['exact'])
        current=tokens(label)
        health=tokens(label+'-health')
        detail[stage].update(tokens_changed=[i for i,t in enumerate(current) if base[i]!=t],
                             unrestored_tokens=[i for i,t in enumerate(health) if base[i]!=t])
    return dict(detail,status='REVIEW_REQUIRED')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('row',type=int)
    parser.add_argument('reviewed_sha')
    args=parser.parse_args()
    summary=check(args.root,args.row,args.reviewed_sha)
    print(json.dumps(summary,ensure_ascii=False))
    if summary['status']=='STOP_REQUIRED':
        raise SystemExit(5)
