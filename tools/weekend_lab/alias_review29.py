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

def verify_decoded(joined, identity, maps, logits):
    """Link a sampled update to the service PIDs and library, without inferring kernels from maps."""
    check(maps['image']==joined['image'] and maps['wheel']==joined['artifact'] and
          not maps['qualification_granted'] and maps['actual_operator_execution'] is False and
          logits['archive']==joined['measurement_archive'] and not logits['formal_logits']
          and logits['same_indices'] and not logits['nonfinite_tensors'],'ALIAS_RUNTIME')
    pids={str(r['rank']):r['pid'] for r in identity}
    workers={str(r['rank']):r for r in maps['ranks']}
    check(len(pids)==len(identity)==len(maps['ranks'])==len(workers) and
          pids=={r:w['pid'] for r,w in workers.items()} and
          len(set(pids.values()))==len(pids)>0,'ALIAS_WORKER')
    for public,variant in joined['variants'].items():
        check(variant['dispatch'].keys()==pids.keys()==variant['samples'].keys() and
              public in logits['post_clean'] and not logits['post_clean'][public]['nonfinite'],
              'ALIAS_COVERAGE')
        for rank,entry in variant['dispatch'].items():
            d=entry['dispatch']
            lib=d['native']
            binary=maps['libraries'][lib['path']]
            check(lib['path'] in workers[rank]['libraries'] and
                  binary['sha256']==lib['sha256'] and sha(lib['sha256']) and
                  binary['build_id'] and d['reader']==variant['recipe']['consumer'],'ALIAS_S2')
            samples=variant['samples'][rank]
            check(samples and any(int(k.split('-')[0])>1 for k in samples),'ALIAS_MULTI')
            q4_samples(variant['recipe'],samples)
            for route in [*variant['routes'].values(),variant['measurement']]:
                data=route['readback'][rank]
                check(data['writes']>=data['changed']>=data['reads']>0 and
                      data['reads']+data['retired']==data['changed'] and
                      route['audit'] and route['recovery']=='state_verified','ALIAS_RETIRED')
    return {'workers':pids,'post_clean_nonfinite':0,'formal_logits':False}
