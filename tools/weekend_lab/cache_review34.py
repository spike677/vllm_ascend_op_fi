"""Review actual QSA store and subsequent attention records per rank and per wave."""
import math

from role_review24 import sha
from service_recovery20 import check

READER='generic_block_sparse_attention'
READS={'key_post_int4':'read_quantized','misdirect_k':'read_misdirected'}


def q4_wave(report,prior):
    """A skipped tail is not a later reader. Only the per-wave increment gives credit."""
    mode=report['mode']
    check(report['role']=='main_cache' and mode in READS and report['reader']==READER,'CACHE_CALL')
    read=READS[mode]
    counts=report['attempts']
    now=report['cache']
    old=prior.get('cache',{})
    hist=report['batches']
    store=report['main_writes']
    consumers=report['gbsa']
    steps=sum(hist.values())
    rows=sum(int(k.split('-')[0])*n for k,n in hist.items())
    check(not report['first_failure'] and not report['missing'] and not counts['failed'] and
          steps==counts['attempts']==counts['consumed']==sum(store.values()) and
          report['steps']==steps+now.get('prefill_only',0) and
          set(store)=={'independent'} and set(consumers)<={'out','copy'} and
          sum(consumers.values())>=steps and rows==report['readers']==now['writers'],
          'CACHE_MAIN_WRITER')
    check(set(now)<={'prefill_only','writers','current_visible','changed',read} and
          set(old)<=set(now) and all(type(v) is int and v>=old.get(k,0) for k,v in now.items()) and
          rows>=now.get('current_visible',0) and rows>=now['changed']>=now.get(read,0)>=counts['hits'],
          'CACHE_COUNTS')
    delta={k:v-old.get(k,0) for k,v in now.items()}
    hits=counts['hits']-prior.get('attempts',{}).get('hits',0)
    check(delta['writers']>=delta['changed']>=delta.get(read,0)>=hits>0,'CACHE_LATER_READER')
    return delta


def q4_samples(recipe,records):
    mode=recipe['mode']
    check(mode in READS and recipe['consumer']==READER and recipe['semantic_version']=='2.0.0' and
          recipe['gain']==(16 if mode=='key_post_int4' else 1),'CACHE_CONTRACT')
    for group,sample in records.items():
        count=int(group.split('-')[0])
        edges=sample['reads']
        check(sha(sample['output']) and sample['step']>=2 and 0<len(edges)<=count and
              len({x['request_slot'] for x in edges})==len(edges) and
              len({x['page'] for x in edges})==len(edges),'CACHE_SAMPLE')
        for edge in edges:
            check(edge['page']>0 and edge['request_slot']>=0 and edge['position']>=0 and
                  edge['next_position']==edge['position']+1 and edge['next_slot']==edge['slot']+1 and
                  edge['next_slot']//128==edge['page']==edge['slot']//128 and
                  edge['position']%128==edge['slot']%128 and edge['key']!=edge['source'] and
                  all(sha(edge[k]) for k in ('source','key','value')),'CACHE_POSITION')
            if mode=='key_post_int4':
                ref=edge['reference']
                check('destination' not in edge and ref['gain']==recipe['gain'] and
                      math.isfinite(ref['scale']) and ref['scale']>0 and
                      0<ref['changed']<=ref['elements']==256 and
                      0<ref['saturated']<=256 and 0<ref['distinct']<=15 and
                      ref['key']==edge['key'],'CACHE_QUANT_REFERENCE')
            else:
                dst=edge['destination']
                check('reference' not in edge and sha(dst['value']) and
                      all(dst[k]==edge[k] for k in ('page','request_slot','next_slot','next_position')) and
                      dst['position']>=0 and dst['position']+1==edge['position'] and
                      dst['slot']+1==edge['slot'] and dst['slot']//128==edge['page'] and
                      dst['source']==edge['key'] and dst['key']==edge['source'],'CACHE_DESTINATION')
    return records
