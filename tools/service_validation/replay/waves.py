"""Reader-level checks for cache, alias, gate and expert waves."""
from . import recovery as tail
if __package__ == 'replay':
    from service_trial21 import gate_wave, require
else:
    from ..service_trial21 import gate_wave, require
if __package__ == 'replay':
    from service_trial21 import moe_wave
else:
    from ..service_trial21 import moe_wave
from .recovery import check, checked_band

READER='generic_block_sparse_attention'
READS={'tail_column':'read_tail','key_post_int4':'read_quantized','misdirect_k':'read_misdirected'}


def cache_wave(report,prior):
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


def joint_wave(report,prior):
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


def alias_wave(report,prior):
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


def check_gate_wave(rows, previous, waves, micro):
    reports={x['rank']:x['value']['report'] for x in rows}
    require(len(reports)==len(rows)==len(waves) and {w['rank'] for w in waves}==set(reports),
            'GATE_DUPLICATE_RANK')
    joined=gate_wave(reports,previous,micro=micro)
    for wave in waves:
        proof=joined['by_rank'][wave['rank']]
        require(all(wave[k]==proof[k] for k in ('attempts','consumed','skips','hits')),
                'GATE_WAVE_MISMATCH')
        # Only proven padding on a member with no eligible rows may skip.
        # A real multi-request forward is still required.
        wave['gate']=proof
        if not proof['valid']:
            wave['matched']=joined['verified'] and (wave['requests']==1 or wave['observed_max']>1)
    return reports


def group_wave(rows,prior,role,micro,*,membership=None):
    reports={r['rank']:r['value']['report'] for r in rows}
    check(len(rows)==len(reports)==len(prior) and role in ('expert_routing','expert_capacity'),'MOE_MEMBERS')
    joined=moe_wave(reports,prior,micro=micro,capacity=role=='expert_capacity',membership=membership)
    return joined,reports


def cross_check(wave,joined):
    """Keep per-rank hit counts. A read by a non-owner cannot count as a write."""
    check(len(wave)==len(joined['by_rank']) and len(wave) in (2,8) and
          {x['rank'] for x in wave}==set(joined['by_rank']),'MOE_ALL_RANKS')
    for current in wave:
        proof=joined['by_rank'][current['rank']]
        check((proof['calls'],proof['changed'])==(current['consumed'],current['hits']),'MOE_PROGRESS')
        current['dispatch']=proof
        current['local_write']=current['hits']>0
        current['matched']=joined['verified'] and (
            current['requests']==1 or current['observed_max']>1)
