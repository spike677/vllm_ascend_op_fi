"""Check one Muse TP4 control cycle and sanitized, independently recorded request facts.

This offline cross-check does not acquire engine or remote transport evidence.
"""
import json
from pathlib import Path
import re
import sys


def check(condition,code):
    if not condition:
        raise ValueError(code)


def merge(receipts, facts):
    tp=facts['ordered_tp']
    check(len(tp)==4 and len(set(tp))==4 and all(type(x) is int for x in tp),'TP_ROSTER')
    boots={}
    axis={}
    seen=set()
    key=receipts[0]['generation']
    check(key==facts['generation'] and re.fullmatch('[a-f0-9]{32}',key),'GENERATION')
    check(len(receipts)==4,'CONTROL_COUNT')
    for i,op in enumerate(receipts):
        phase='active' if i<2 else 'clean'
        check(op['confirmation']=='all_groups' and op['phase']==phase and
              op['generation']==key and op['effect']==facts['effect'] and op['level']==facts['level'] and
              op['command'] in (('inject','enable'),('query','status'),('clean','disable'),('query','status'))[i]
              and op['receipt'] not in seen,'CONTROL')
        seen.add(op['receipt'])
        check(i not in (1,3) or op['same_operation'] is True,'OPERATION')
        check(len(op['workers'])==4 and {w['rank'] for w in op['workers']}==set(tp),'WORKERS')
        for w in op['workers']:
            k=w['rank']
            check(w['tp']==tp and set(w['world'])==set(tp) and w['dp']==[k] and w['engine']==0
                  and w['model']==facts['alias'] and w['boot']==boots.setdefault(k,w['boot'])
                  and w['ok'] is True and w['runner']=='MRv2' and not w['sampling_error']
                  and w['receipt']==op['receipt'] and w['phase']==phase
                  and all(w[n]==op[n] for n in ('generation','effect','level')),'IDENTITY')
            check(w['attached']==(i<2) and w['pending']==0 and w['stopped']==(i>=2),'IN_FLIGHT')
            sample=w['sampling']
            check(sample['target']=='apply_sampling_params' and sample['draft_steps']==5,'DRAFT_ROUTE')
            transfer=w['transfer']
            check(transfer['config']['connector']==facts['connector'] and
                  transfer['config']['role']==facts['role'] and transfer['worker']
                  and not transfer['pending'] and not transfer['errors'] and
                  not transfer['failed_receiving'],'TRANSFER')
            if i:
                check(transfer['lifecycle']=='observed','TRANSFER_UNOBSERVED')
                check(axis.setdefault(k,(sample,w['counters']))==(sample,w['counters']),'LATE_ACTIVITY')
    requests={}
    for w in receipts[1]['workers']:
        pos=w['sampling']['positions']
        check(pos['format']=='returned-v1' and not pos['omitted'] and not pos['conflicts'],'PARTIAL_DETAIL')
        totals=0
        for req,detail in pos['requests'].items():
            events=requests.setdefault(req,{})
            data=bytes.fromhex(detail['bits'])
            check(len(data)<=512 and sum(bool(x) for x in data)==detail['rows']
                  and sum(x&1 for x in data)==detail['changed'],'POSITION_ROWS')
            totals+=detail['rows']
            for n,flag in enumerate(data,detail['first']):
                if flag:
                    check(flag&128 and (flag&1 or not flag&6)
                          and (flag&8 or not flag&112)
                          and events.setdefault(n,flag)==flag,'TP_CONFLICT')
        check(totals+pos['replayed']==w['counters'].get('eligible',0),'COUNTS')
    check(requests and set(requests)=={f['request'] for f in facts['attempts']}
          and len(requests)==len(facts['attempts']),'TRIAL_ROSTER')
    summary=[]
    for attempt in facts['attempts']:
        rid=attempt['request']
        events=requests[rid]
        engine=attempt['engine']
        remote=attempt.get('remote')
        first,count=engine['first'],engine['committed']
        check(engine['request']==rid and type(count) is int and count>=0 and type(first) is int
              and first>=0 and count<=len(events) and engine['source_ref']
              and type(attempt['body_length']) is int and attempt['body_length']>=0
              and attempt['finish_reason'],'COMMIT_SOURCE')
        check(all(n in events for n in range(first,first+count)),'COMMIT_AXIS')
        kept=[events[n] for n in range(first,first+count)]
        if remote is not None:
            check(remote['request']==rid and remote['generation']==key and remote['source_ref']
                  and type(remote['tokens']) is int and remote['tokens']>=0,'REMOTE_SOURCE')
        read=bool(remote and remote['completed'] is True and remote['tokens']>0)
        verified=sum(bool(x&8) for x in kept)
        summary.append(dict(request=rid,returned=len(events),committed=count,
             remote_completion_supplied=read,verified=verified,
             changed=sum(x&1 for x in kept),overtook=sum(bool(x&2) for x in kept),
             selected=sum(bool(x&4) for x in kept),accepted=sum(bool(x&16) for x in kept),
             bonus=sum(bool(x&32) for x in kept),corrected=sum(bool(x&64) for x in kept),
             finish_reason=attempt['finish_reason'],body_length=attempt['body_length'],
             joint=read and any((x&9)==9 for x in kept)))
    return dict(check='offline_consistency_only',trials=summary,
                joint_requests=sum(x['joint'] for x in summary),qualified=False)


def main(paths):
    check(len(paths)==5,'expected inject.json active.json clean.json after.json facts.json')
    items=[json.loads(Path(p).read_text(encoding='utf-8-sig')) for p in paths]
    result=merge(items[:4],items[4])
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['joint_requests'] else 3


if __name__=='__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except (KeyError,TypeError,ValueError,OSError,IndexError) as exc:
        sys.exit('UNVERIFIED '+str(exc))
