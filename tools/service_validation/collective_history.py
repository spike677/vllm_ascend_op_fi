"""Re-read archived row-38 observations without assigning a new binding or qualification."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from fault_injection.b3.native_hccl_evidence import validate_log

HISTORY = {
    'q4': ('q4-field18e-r1', '280d49656fb78a97dbdede35d06cff6f31e19bbcbce61c4551f00d7fea68313e'),
    'v41': ('v41-dspair-r3','49c6e6cd7f4ecfb9d72a4ab4dc9e9c9f1581241af754a02e7e4bbc39ace0d4f8'),
}


def check(ok, msg):
    if not ok:
        raise ValueError('HISTORICAL_TP_' + msg)


def ordered(members, records):
    """Rank is global, ordinal is local. Arrival order need not be TP order."""
    check(len(members)>1 and len(set(members))==len(members)==len(records)
          and all(type(m) is int and m>=0 for m in members),'MEMBERS')
    table={row['rank']:row for row in records}
    check(all(type(row['rank']) is int for row in records) and set(table)==set(members),'REPLIES')
    for i,rank in enumerate(members):
        row=table[rank]
        raw=row.get('geometry',row)
        check(raw['tp']==members and raw['rank']==rank and
              ('tp_rank' not in raw or raw['tp_rank']==i), 'TP_ORDER')
    return [table[rank] for rank in members]


def qwen(doc, facts):
    workers=doc['workers']
    members=workers[0]['tp']
    phases=[workers]+[facts[k] for k in ('preflight','inject-arm','inject-close','inject-audit')]
    groups=[ordered(members,p) for p in phases]
    check(len({r['boot'] for r in workers})==len(workers) and
          len({r['owner'] for r in groups[2]})==1, 'OWNER')
    seen=[]
    for w,pre,arm,close,end in zip(*groups,strict=True):
        check(w['boot'] and len({x['pid'] for x in (w,pre,arm,close,end)})==1 and
              pre['idle'] and pre['native_idle'] and arm['owner']==close['owner']
              and end['idle'] and end['native_idle'],'LIFETIME')
        check(close['mode']==38 and close['writes']==close['reads']==close['calls']==1
              and not close['pending'] and close['restored'] and close['native_idle'],'CLOSE')
        step,=close['steps']
        count=math.prod(step['shape'])
        log=validate_log(step['log'],fault=True,count=count)
        check(log[0]['pid']==w['pid'] and log[0]['send']==step['send'] and
              step['caller_preserved'] and step['quantized']==step['reference']
              and step['before']!=step['quantized'] and step['scale']==step['expected_scale']
              and 0<step['changed']==close['changed']<=count,'NATIVE')
        seen.append(dict(rank=w['rank'],calls=close['calls'],shape=step['shape'],count=count,
                         changed=step['changed'],scale=step['scale'],log=step['log_sha256'],
                         output=step['output'], idle_after_audit=end['idle']))
    check(len({(tuple(x['shape']),x['output']) for x in seen})==1,'OBSERVED_RESULT')
    return dict(tp=members,rows=seen,boundary='HcclAllReduce',algorithm='local INT8 roundtrip',
                boot_in_every_event=False,stream_id_logged=False, network_format_proven=False)


def deepseek(doc, facts):
    members=facts['arm'][0]['geometry']['tp']
    groups=[ordered(members, facts[k]) for k in ('arm','disarm','clean')]
    check(len({r['boot'] for r in groups[0]})==len(members)
          and len({r['session'] for r in groups[0]})==1,'SESSION')
    seen=[]
    for a,d,c in zip(*groups,strict=True):
        check(all(r['ok'] and r['boot'] and r['session'] and all(r[k]==a[k] for k in
              ('pid','boot','geometry','session')) for r in (a,d,c)) and c['idle'],'CLEAN')
        detail=d['counts']
        n=detail['writes']
        check(n==detail['reads']==len(detail['overlaps'])>0 and detail['changed']>0
              and not detail['failed'] and detail['restored'] and detail['boundary']==['all_reduce']*n
              and detail['consumers']==['c10d::allreduce_']*n,'READER')
        shapes=[]
        for i,o in enumerate(detail['overlaps'],1):
            check(o['write']==i and o['matched'] and o['numeric'] and o['relative']==0
                  and o['op']=='c10d::allreduce_','OVERLAP')
            shapes.append(o['shape'])
        seen.append(dict(rank=a['rank'],calls=n,shapes=shapes,changed=detail['changed'],
                         idle_at_disarm=d['idle'],idle_after_clean=c['idle']))
    check(all(r['shapes']==seen[0]['shapes'] for r in seen),'OBSERVED_CALLS')
    return dict(tp=members,rows=seen,boundary='c10d::allreduce_',algorithm='ternary',
                native_symbol_proven=False,network_format_proven=False)


def inspect(folder):
    result={}
    for model,(name,expected) in HISTORY.items():
        tag,body=(folder/(name+'-facts.txt')).read_bytes().rstrip(b'\r\n').split(b' ',1)
        check(sha256(body).hexdigest()==tag.decode()==expected,'ORIGINAL')
        doc=json.loads(body)
        check(doc['model']==model,'MODEL')
        row=doc['rows']['38']
        item=(qwen if model=='q4' else deepseek)(doc,row['facts'])
        result[model]=dict(item,window=name,body_sha256=expected,kit=doc['kit'],version=row['version'],
                           current_wheel_proven=False,qualification_granted=False)
    return result


if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[1])),sort_keys=True,indent=2))
