"""Verify the V4.1 SWA publisher, causal reader and installed alias/combined KV witnesses."""
import tail_review63 as tail
from cache_review34 import READS, verify_integer_key
from role_review24 import checked_band, sha
from service_recovery20 import check

READER='npu_sparse_flash_mla'


def wave(report,prior):
    role,mode=report['role'],report['mode']
    alias=role=='alias'
    check((alias and mode=='alias_lost_update') or (role=='main_cache' and mode in READS),'SWA_ROLE')
    band=checked_band(report,role=role)
    hist=report['batches']
    n=sum(int(k.split('-')[0])*v for k,v in hist.items())
    hits=report['attempts']['hits']-prior.get('attempts',{}).get('hits',0)
    check(sum(hist.values())==band['checked'] and n==report['readers'] and
          not report['missing'] and hits>0 and band['checked']>prior.get('swa_band',{}).get('checked',0),
          'SWA_WAVE')
    if alias:
        check('joint_cache' not in report,'ALIAS_MODE')
        return dict(band=band,hits=hits)
    key=READS[mode]
    now=report['joint_cache']
    old=prior.get('joint_cache',{})
    valid={'writers','prefill','changed',key}
    if mode=='tail_column':
        valid.update(('restored_tail','changed_features'))
    check(set(old)<=set(now)<=valid and
          all(type(v) is int and v>=old.get(k,0) for k,v in now.items()) and
          now['writers']+now.get('prefill',0)==n and now['writers']>=now['changed']>=now[key]
          >=report['attempts']['hits'] and 0<=report['tracked']<=8,'JOINT_COUNTERS')
    delta={k:v-old.get(k,0) for k,v in now.items()}
    if mode=='tail_column':
        tail.counters(delta)
    check(delta['writers']>=delta['changed']>=delta[key]>=hits,'JOINT_NEXT_TOKEN')
    return dict(band=band,hits=hits,counts=delta)


def edge(x,quant,gain):
    check(x['page']>0 and x['query']>=0 and x['position']>=0 and
          x['position']%128==x['offset'] and x['next_position']==x['position']+1 and
          x['next_offset']==x['offset']+1<128 and
          sha(x['written']) and sha(x['normal']) and x['written']!=x['normal'],'JOINT_READ_EDGE')
    if quant:
        r=x['proof']
        check('destination' not in x and sha(x['prefix']) and x['prefix']==x['saved_prefix'] and
              x['reference']==r['key'] and x['changed']==r['changed'] and x['scale']==r['scale'],
              'JOINT_TAIL')
        verify_integer_key(r,x['normal'],x['written'],64,gain)
    else:
        dst=x['destination']
        check('reference' not in x and 'proof' not in x and dst['page']==x['page'] and
              0<=dst['offset']==x['offset']-1 and dst['position']==x['position']-1 and
              dst['normal']==x['written'] and dst['written']==x['normal'],'JOINT_WRONG_SLOT')


def samples(recipe,records):
    mode=recipe['mode']
    alias=mode=='alias_lost_update'
    quant=mode=='key_post_int4'
    if mode=='tail_column':
        tail.contract(recipe,True)
    else:
        check((alias or mode in READS) and recipe['consumer']==READER and
              recipe['role']==('alias' if alias else 'main_cache') and recipe['gain']==(16 if quant else 1)
              and recipe['semantic_version']==('2.0.0' if alias else '2.1.0'),'JOINT_SEMANTIC')
    result={}
    for group,s in records.items():
        count=int(group.split('-')[0])
        detail=s['detail']
        m=detail['metrics']
        if detail['code']=='NO_OPERAND_CHANGE':
            check(m['changed']==0 and not m.get('reads'),'FALSE_MISS')
            continue
        check(detail['code']=='CHANGED' and sha(s['source']) and sha(s['output']) and
              len(s['per_request_output'])==count and all(map(sha,s['per_request_output'])) and
              m['changed']>=m['changed_rows']>0 and sha(m['cache_read']),'SWA_SAMPLE')
        if alias:
            check(m['changed_only_tail'] is True and sha(m['writer']) and m['writer']!=m['original'] and
                  s['source']==m['original']==m['updates']==m['cache_read'] and
                  m['mapping'] and all(p>0 and 0<=o<128 for p,o in m['mapping']),'SWA_LOST_WRITE')
        else:
            reads=m['reads']
            check(m['expected']==m['cache_read'] and sha(m['submitted']) and
                  len(reads)==m['changed']==m['writes'][READS[mode]]<=count and
                  len({x['query'] for x in reads})==len({x['page'] for x in reads})==len(reads),
                  'JOINT_PUBLISHED')
            if mode=='tail_column':
                tail.counters(m['writes'])
                check(tail.reads(reads,count,recipe['gain'],True)==m['changed_features']
                      ==m['writes']['changed_features'],'TAIL_EFFECT')
            else:
                for x in reads:
                    edge(x,quant,recipe['gain'])
        result[group]=dict(m,step=s['step'],source=s['source'],output=s['output'],
                           per_request_output=s['per_request_output'])
    return result

def verify_decoded(joined,identities,maps):
    from cache_review34 import decoded_environment
    workers=decoded_environment(joined,identities,maps)
    findings={}
    for public,v in joined['variants'].items():
        check(v['dispatch'].keys()==workers[0]['pids'].keys()==v['samples'].keys(),'SWA_GROUP')
        recipe=v['recipe']
        alias=recipe['role']=='alias'
        findings[public]={}
        for rank,record in v['dispatch'].items():
            branch=record['dispatch']
            check(branch['producer']=='kv_norm.forward' and branch['writer']=='inplace_partial_rotary_mul'
                  and branch['publisher']=='npu_scatter_nd_update_sk' and branch['consumer']==READER
                  and branch['overlap'] is True and (alias or (branch['joint_kv'] is True and
                  not branch['replay'] and branch['partial_slice']==[448,512])),'SWA_NATIVE_PATH')
            observed=v['samples'][rank]
            check(observed and any(int(k.split('-')[0])>1 for k in observed),'SWA_MULTI')
            geometry=v.get('comparison',{}).get('measurement_dispatch',v['dispatch'])[rank]['replica']['geometry']
            check(geometry[1:]==[128,1,512],'SWA_OBSERVED_LAYOUT')
            pages=[]
            for s in observed.values():
                check(sha(s['output']) and sha(s['cache_read']) and sha(s['source']),'SWA_OPERAND')
                if alias:
                    pages.extend(p for p,_ in s['mapping'])
                else:
                    for x in s['reads']:
                        if recipe['mode']=='tail_column':
                            tail.edge(x,recipe['gain'],True,geometry)
                        else:
                            edge(x,recipe['mode']=='key_post_int4',recipe['gain'])
                        pages.append(x['page'])
            check(pages and min(pages)>0 and max(pages)<geometry[0],'SWA_OBSERVED_PAGE')
            findings[public][rank]=dict(observed=len(pages),groups=sorted(observed))
            for route in [*v['routes'].values(),v['measurement']]:
                stat=route['swa'][rank]
                check(route['audit'] and route['recovery']=='state_verified'
                      and stat['swa_band']['checked']==route['counts'][rank]['consumed']>0
                      and (alias or stat['joint_cache'][READS[recipe['mode']]]>0),'SWA_JOINED_ROUTE')
    return dict(windows=workers,samples=findings,formal_logits=False,actual_kernel_inferred=False)

def pool_evidence(recipe, formal, measurement, rank, samples, a, b, limit):
    """Compare logical SWA roles only. Physical coordinates belong to the measurement boot."""
    check(set(formal)=={'dcat','cfe'} and set(measurement)=={'dcat'} and samples, 'POOL_ROUTES')
    for route in [*formal.values(),measurement['dcat']]:
        stats=route['swa'][rank]
        counts=route['counts'][rank]
        band=stats['swa_band']
        check(route['audit'] and route['recovery']=='state_verified' and counts['hits']>0
              and not counts['failed'] and band['window']==128
              and band['checked']==counts['consumed']>0, 'POOL_COUNTERS')
    pages=[]
    for s in samples.values():
        check(sha(s['cache_read']) and sha(s['source']) and s['changed']>0, 'POOL_SAMPLE')
        if recipe['role']=='alias':
            check(s['mapping'] and s['changed_only_tail'] and
                  s['original']==s['updates']==s['cache_read'], 'POOL_ALIAS')
            for page,offset in s['mapping']:
                check(type(offset) is int and 0<=offset<b[1], 'POOL_OFFSET')
                pages.append(page)
        else:
            check(s['expected']==s['cache_read'] and s['reads'], 'POOL_SCATTER')
            for x in s['reads']:
                if recipe['mode']=='tail_column':
                    tail.edge(x,recipe['gain'],True,b)
                    check(x['position']<limit,'TAIL_POOL_POSITION')
                else:
                    edge(x, recipe['mode']=='key_post_int4', recipe['gain'])
                    check(x['next_position']<limit, 'POOL_POSITION')
                pages.append(x['page'])
    check(pages and all(type(page) is int and 0<page<b[0] for page in pages), 'POOL_RANGE')
    return dict(formal_geometry=a,measured_geometry=b,measured_samples=len(pages),
                measured_page_min=min(pages),measured_page_max=max(pages),
                formal_samples_transferred=False)
