"""Review actual QSA store and subsequent attention records per rank and per wave."""
import math

from role_review24 import sha
import tail_review63 as tail
from service_recovery20 import check

READER='generic_block_sparse_attention'
READS={'tail_column':'read_tail','key_post_int4':'read_quantized','misdirect_k':'read_misdirected'}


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
    writer_types={'independent','lightning_v2'} if mode=='tail_column' else {'independent'}
    check(not report['first_failure'] and not report['missing'] and not counts['failed'] and
          steps==counts['attempts']==counts['consumed']==sum(store.values()) and
          report['steps']==steps+now.get('prefill_only',0) and
          set(store)<=writer_types and set(consumers)<={'out','copy'} and
          sum(consumers.values())>=steps and rows==report['readers']==now['writers'],
          'CACHE_MAIN_WRITER')
    valid={'prefill_only','writers','current_visible','changed',read}
    if mode=='tail_column':
        valid.update(('restored_tail','changed_features'))
    check(set(now)<=valid and
          set(old)<=set(now) and all(type(v) is int and v>=old.get(k,0) for k,v in now.items()) and
          rows>=now.get('current_visible',0) and rows>=now['changed']>=now.get(read,0)>=counts['hits'],
          'CACHE_COUNTS')
    delta={k:v-old.get(k,0) for k,v in now.items()}
    if mode=='tail_column':
        tail.counters(delta)
        check(delta['current_visible']>=delta['changed'],'TAIL_VISIBILITY')
    hits=counts['hits']-prior.get('attempts',{}).get('hits',0)
    check(delta['writers']>=delta['changed']>=delta.get(read,0)>=hits>0,'CACHE_LATER_READER')
    return delta


def verify_integer_key(ref, source, written, elements, gain, *, require_lattice=True):
    """Only independent full-row predictions may match. Never mask the stored bytes."""
    check(gain==ref['gain']==16 and math.isfinite(ref['scale']) and ref['scale']>0 and
          0<ref['changed']<=ref['elements']==elements and 0<ref['saturated']<=elements and
          0<ref['distinct']<=15 and sha(written) and sha(source) and sha(ref['key']),
          'CACHE_QUANT_REFERENCE')
    if 'positive_zero_key' not in ref and not require_lattice:
        check(ref['key']==written,'CACHE_QUANT_REFERENCE')
        return 'exact'
    check(ref['source']==source and ref['actual']==written and sha(ref['positive_zero_key'])
          and ref['prefix_unchanged'] is True and ref['numeric_mismatches']==ref['other_bit_mismatches']==0
          and 0<=ref['changed_zero_signs']<=ref['negative_zero_codes']<=ref['zero_codes']<=elements
          and ref['zero_codes']+ref['saturated']<=elements,'CACHE_VALUE_DIFFERENCE')
    import struct
    obs=ref['lattice']
    check(obs and obs['cpu_scale']==struct.pack('>f',ref['scale']).hex() and
          obs['device_scale'] in (obs['cpu_scale'],obs['reciprocal_scale']) and
          all(len(bytes.fromhex(obs[k]))==4 for k in ('maximum','device_scale','reciprocal_scale')) and
          obs['code_mismatches']==obs['invalid_codes']==obs['invalid_writeback']==0 and
          0<=obs['at_m32']<=elements,'CACHE_DEVICE_CODE')
    if ref['changed_zero_signs']==0:
        check(ref['key']==written and obs['first_difference'] is None,'CACHE_QUANT_REFERENCE')
        return 'exact'
    first=obs['first_difference']
    check(ref['key']!=written==ref['positive_zero_key'] and
          ref['changed_zero_signs']==ref['negative_zero_codes'] and first and
          first['cpu_code']==first['device_code']==0 and first['expected_bf16']=='8000' and
          first['stored_bf16']=='0000' and 0<=first['index']<elements,'CACHE_ZERO_SIGN')
    return 'positive_zero'


def q4_samples(recipe,records):
    mode=recipe['mode']
    if mode=='tail_column':
        tail.contract(recipe,False)
        for group,s in records.items():
            check(sha(s['output']) and s['step']>0,'TAIL_GBSA')
            tail.reads(s['reads'],int(group.split('-')[0]),recipe['gain'],False)
        return records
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
                check('destination' not in edge,'CACHE_QUANT_REFERENCE')
                verify_integer_key(ref,edge['source'],edge['key'],256,recipe['gain'],require_lattice=False)
            else:
                dst=edge['destination']
                check('reference' not in edge and sha(dst['value']) and
                      all(dst[k]==edge[k] for k in ('page','request_slot','next_slot','next_position')) and
                      dst['position']>=0 and dst['position']+1==edge['position'] and
                      dst['slot']+1==edge['slot'] and dst['slot']//128==edge['page'] and
                      dst['source']==edge['key'] and dst['key']==edge['source'],'CACHE_DESTINATION')
    return records

def decoded_environment(joined, identities, maps):
    """Bind S2 paths to this pair of S3 windows, without inferring dispatch from mapped libraries."""
    from pathlib import Path
    check(len(maps)==len(identities)==2,'CACHE_S2_PAIR')
    deployments=[]
    stamps=[]
    for identity,info in zip(identities,maps):
        ids={str(x['rank']):x['pid'] for x in identity}
        live={str(x['rank']):x for x in info['ranks']}
        check(info['image']==joined['image'] and info['wheel']==joined['artifact'] and
              info['level']=='S2' and not info['qualification_granted'] and
              not info['actual_operator_execution'] and not info['source_binary_equivalence_proven'] and
              len(live)==len(identity)==len(info['ranks'])==len(set(ids.values())) and
              ids=={k:w['pid'] for k,w in live.items()},'CACHE_S2_ID')
        libs=info['libraries']
        paths={}
        for k,w in live.items():
            names={Path(p).name for p in w['libraries']}
            check({'libtorch_npu.so','libcust_opapi.so'}<=names and
                  all(p in libs and sha(libs[p]['sha256']) for p in w['libraries']),'CACHE_S2_PATH')
            paths[k]={p:libs[p]['sha256'] for p in w['libraries']}
        deployments.append(dict(paths=paths,jit=info['jit']))
        stamps.append(dict(pids=ids,mapped={k:len(v) for k,v in paths.items()}))
    check(deployments[0]==deployments[1],'CACHE_S2_DRIFT')
    return stamps


def verify_decoded(joined,identities,maps,logits):
    check(logits['archive']==joined['measurement_archive'] and not logits['formal_logits']
          and logits['same_indices'] and not logits['nonfinite_tensors'],'CACHE_LOGITS')
    workers=decoded_environment(joined,identities,maps)
    reads={}
    for public,v in joined['variants'].items():
        check(v['dispatch'].keys()==workers[0]['pids'].keys()==v['samples'].keys()
              and public in logits['post_clean'] and not logits['post_clean'][public]['nonfinite'],
              'CACHE_COVERAGE')
        recipe=v['recipe']
        mode=recipe['mode']
        reads[public]={}
        for rank,entry in v['dispatch'].items():
            branch=entry['dispatch']
            check(branch['consumer']==recipe['consumer']==READER and
                  (mode=='tail_column' or (not branch['hot'] and not branch['parent_fused']
                    and not branch['fuse_indexer'])),'CACHE_QSA_BRANCH')
            samples=q4_samples(recipe,v['samples'][rank])
            check(samples and any(int(k.split('-')[0])>1 for k in samples),'CACHE_MULTI')
            groups={}
            for key,s in samples.items():
                if mode=='tail_column':
                    tail.reads(s['reads'],int(key.split('-')[0]),recipe['gain'],False,
                               entry['replica']['shape'])
                if mode=='key_post_int4':
                    groups[key]=[verify_integer_key(e['reference'],e['source'],e['key'],256,recipe['gain'])
                                 for e in s['reads']]
                else:
                    groups[key]=len(s['reads'])
            reads[public][rank]=groups
            for route in [*v['routes'].values(),v['measurement']]:
                w=route['main_cache'][rank]
                if mode=='tail_column':
                    tail.counters(w['cache'])
                    check(branch['writers']==['independent','lightning_v2'] and
                          set(w['main_writes'])<=set(branch['writers']) and
                          sum(w['main_writes'].values())>0,'TAIL_QSA_SELECTION')
                check((mode=='tail_column' or set(w['main_writes'])=={'independent'})
                      and sum(w['gbsa'].values())>0 and
                      w['cache']['changed']>=w['cache'][READS[mode]]>0 and
                      route['audit'] and route['recovery']=='state_verified','CACHE_QSA_ROUTE')
    return dict(windows=workers,samples=reads,formal_logits=False,actual_kernel_inferred=False)

def cache_boundary(switch, prefix, ranks):
    """Require release of readers even when this deployment has no prefix index."""
    applied=switch['evidence']['applied']
    engine=applied['engine']
    workers=applied['workers']
    check(len(workers)==len(ranks) and {r['rank'] for r in workers}==set(ranks) and
          all(r['local_cache_isolated'] is True and r['synchronized'] is True
              for r in workers),'CACHE_LOCAL_WORKERS')
    state=engine['prefix_reset'] if prefix else engine
    check((prefix or engine.get('prefix_reset') is None) and
          applied['proof']['prefix_reset_verified'] is prefix and applied['proof']['resume_allowed'] and
          engine['admission_closed'] and engine['wait_complete'] and
          (not prefix or state['success'] is True) and state['has_work'] is False and
          all(type(state[k]) is int and state[k]==0 for k in
              ('active_sequences','batch_queue','requests','live_old_readers','reusable_old_blocks',
               'duplicates','aliases')),'CACHE_RETIREMENT')
