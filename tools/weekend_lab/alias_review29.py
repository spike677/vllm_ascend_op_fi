"""Check the same-generation reader separately from the number of private updates."""
from role_review24 import sha
from service_recovery20 import check


def q4_wave(report,prior):
    now=report['readback']
    old=prior.get('readback',{})
    attempts=report['attempts']
    before=prior.get('attempts',{})
    hist=report['batches']
    rows=sum(int(k.split('-')[0])*n for k,n in hist.items())
    check(report['role']=='alias' and report['mode']=='alias_lost_update' and
          report['reader']=='causal_conv1d_update' and not report['first_failure'] and
          not report['missing'] and not attempts['failed'] and
          report['steps']==sum(report['phases'].values()) and
          sum(hist.values())==sum(report['phases'].get(k,0) for k in ('mixed','decode'))==
          attempts['attempts']==attempts['consumed'] and rows==report['readers']==now['writes'],
          'ALIAS_CALLS')
    check(set(now)=={'writes','reads','changed','retired'} and
          all(type(v) is int and v>=old.get(k,0) for k,v in now.items()) and
          0<=report['awaiting_read']<=max(int(k.split('-')[0]) for k in hist) and
          now['reads']+now['retired']+report['awaiting_read']==now['changed']<=now['writes']
          and attempts['hits']<=now['reads'],'ALIAS_ACCOUNTING')
    delta={k:v-old.get(k,0) for k,v in now.items()}
    check(delta['writes']>=delta['changed']>0 and
          delta['reads']>=attempts['hits']-before.get('hits',0)>0,'ALIAS_WAVE')
    return delta


def q4_samples(recipe,records):
    check(recipe['mode']=='alias_lost_update' and recipe['consumer']=='causal_conv1d_update'
          and recipe['gain']==1,'ALIAS_CONTRACT')
    for key,sample in records.items():
        edges=sample['reads']
        count=int(key.split('-')[0])
        check(sha(sample['output']) and sample['step']>=2 and
              0<len(edges)<=count and len({x['slot'] for x in edges})==len(edges)
              and len({x['request_slot'] for x in edges})==len(edges),'ALIAS_SAMPLE')
        for edge in edges:
            check(edge['slot']>0 and edge['request_slot']>=0 and edge['from_position']>=0 and
                  edge['position']==edge['from_position']+1 and
                  sha(edge['original']) and sha(edge['private']) and
                  edge['original']==edge['consumed']!=edge['private'],'ALIAS_RECURRENT_READER')
    return records
