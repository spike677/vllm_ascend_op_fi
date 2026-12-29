"""Recovery, alias and consumption checks for a sealed wave."""
import re

BLUE = {'q4-tp2':'sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7',
        'v41-tp2-ep2':'sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1'}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_clean(close, end, persistent, *, vocabulary=False):
    group = {x['rank'] for x in end['identity']}
    check(group and all(i['tp']==[x['rank'] for x in end['identity']] for i in end['identity'])
          and len(group)==len(end['identity'])==len(close['ranks'])==len(end['ranks'])
          and {r['rank'] for r in close['ranks']}=={r['rank'] for r in end['ranks']}==group, 'CLEAN_GROUP')
    check(close['recovery_proven'] and not close['exit_code'] and close['active_key'] is None
          and end['active_key'] is None and end['inflight']==0, 'CLEAN_OWNER')
    for r in end['ranks']:
        check(r['ok'] and r['value']['owner'] is None and r['value']['report']['idle'] and
              r['value']['report']['pins']==0, 'IDLE')
    for r in close['ranks']:
        check(r['ok'] and r['restored'] and r['bytes_verified'] and r['idle_audit'] and
              r['report']['idle'] and not r['report']['pins'] and r['synchronized'] and
              all(r[k]==0 for k in ('active_readers','pending_outputs','pending_streams',
                                    'leases','bindings','owners','hooks')), 'WORKER_RESOURCES')
        snapshots=r['final'].get('physical_recovery',[])
        local_persistent=persistent
        if r['final'].get('role')=='projection_output':
            if __package__ == 'replay':
                from service_trial21 import output_checks
            else:
                from ..service_trial21 import output_checks
            profile=end['identity'][0]['profile']
            check(profile in ('q4-tp2','v41-tp2-ep2') and
                  all(x['profile']==profile for x in end['identity']),'OUTPUT_RECOVERY_SCOPE')
            output_checks().recovery(r['final'],r['rank'],profile=='v41-tp2-ep2')
        if r['final'].get('role') in ('residual_destination','attention_key_mass'):
            if __package__ == 'replay':
                from service_trial21 import attention_checks
            else:
                from ..service_trial21 import attention_checks
            profile=end['identity'][0]['profile']
            check(not persistent and not vocabulary and profile in BLUE and group=={0,1} and
                  all(x['profile']==profile for x in end['identity']),'DESTINATION_RECOVERY_SCOPE')
            attention_checks(r['final']['role']).totals(r['final'],profile=='v41-tp2-ep2')
        if r['final'].get('role')=='matmul_inputs':
            if __package__ == 'replay':
                from service_trial21 import range_checks
            else:
                from ..service_trial21 import range_checks
            profile=end['identity'][0]['profile']
            check(not persistent and not vocabulary and group=={0,1} and profile in BLUE and
                  all(x['profile']==profile for x in end['identity']),'RANGE_RECOVERY_SCOPE')
            micro=profile=='v41-tp2-ep2'
            range_checks(micro).recovery(r['final'],r['rank'],micro)
        if r['final'].get('role')=='head_reduction':
            if __package__ == 'replay':
                from service_trial21 import reduction_checks
            else:
                from ..service_trial21 import reduction_checks
            profile=end['identity'][0]['profile']
            check(not persistent and not vocabulary and profile in BLUE and group=={0,1} and
                  all(x['profile']==profile for x in end['identity']),'ORDER_RECOVERY_SCOPE')
            reduction_checks().recovery(r['final'],r['rank'],profile=='v41-tp2-ep2')
        if vocabulary:
            if __package__ == 'replay':
                from vocabulary_trial75 import recovery
            else:
                from ..vocabulary_trial75 import recovery
            profile=end['identity'][0]['profile']
            check(persistent and profile in BLUE and group=={0,1} and
                  all(x['profile']==profile for x in end['identity'])
                  and r['final']['role']=='vocabulary','VOCAB_RECOVERY_SCOPE')
            recovery(r['final'],r['rank'],profile=='v41-tp2-ep2')
            local_persistent=r['rank']==0
        check(bool(snapshots)==local_persistent and all(x['bytes']>0 and
              re.fullmatch('[0-9a-f]{64}',x['before_sha256']) and x['before_sha256']==x['restored_sha256'] for x in snapshots),'PHYSICAL_RESTORE')
        if local_persistent:
            check(len(snapshots)==len(r['final']['persistent_sha256']) and
                  all(re.fullmatch('[0-9a-f]{64}',h) and h!=x['before_sha256']
                      for h,x in zip(r['final']['persistent_sha256'],snapshots)) and
                  r['final']['persistent_writes']==1,'DERIVED_COPIES')
    applied=close['evidence']['applied']
    check(applied['proof']['resume_allowed'],'RESUME')
    if any(x['prefix'] for x in end['identity']):
        state=applied['engine']['prefix_reset']
        check(applied['proof']['prefix_reset_verified'] and state['success'] and not any(
            state[k] for k in ('active_sequences','batch_queue','requests','has_work','duplicates',
                              'aliases','live_old_readers','reusable_old_blocks')), 'OLD_CACHE')


def check_output(base, restored, identity, image, *, development=False):
    check(base['prompts']==restored['prompts'] and
          len(base['tokens'])==len(restored['tokens'])==len(restored['prompts'])==len(restored['text'])>0
          and all(len(a)==len(b)>0 and all(type(t) is int and t>=0 for t in b)
                  for a,b in zip(base['tokens'],restored['tokens'])), 'RESPONSE')
    profile=identity[0]['profile']
    laboratory=(development and profile in BLUE and BLUE[profile]==image and all(x['profile']==profile and
                x['hardware']=='Ascend910B4' for x in identity))
    check(all((s is not None or profile=='v41-tp2-ep2') and
              not re.search(r'�|\b(?:nan|infinity|inf)\b',str(s),re.I) for s in restored['text']),
          'ABNORMAL_RESPONSE')
    changed=base['tokens']!=restored['tokens']
    check(laboratory or not changed, 'STRICT_RECOVERY_DIFFERENCE')
    return dict(off_token_difference=changed, off_text_difference=base['text']!=restored['text'],
                recovery_method='clean', recovery_result='state_verified' if laboratory else 'exact_tokens',
                reset_result='not_used')


def checked_band(report,*,role='rotary'):
    facts=report['swa_band']
    counts=report['attempts']
    check(role in ('rotary','alias','main_cache') and report['role']==role and report['reader']=='npu_sparse_flash_mla'
          and facts['window']==128 and facts['checked']==counts['attempts']==counts['consumed']>0
          and counts['failed']==0 and not report['first_failure'],'SWA_NATIVE_READER')
    n=facts['expired_aliases']
    s=facts['sample']
    check(type(n) is int and n>=0 and (s is None)==(n==0),'SWA_ALIAS_SAMPLE')
    if s is not None:
        check(s['page']>0 and s['end_exclusive']==(s['block']+1)*128
              and 0<s['end_exclusive']<=s['first_read']==max(0,s['first_query']-facts['window']+1)
              and s['writer']!=[s['reader'],s['block']],'SWA_EXPIRED_RANGE')
    return facts


def counters(delta):
    rows=delta['read_tail']
    check(delta['restored_tail']==rows==delta['changed'] and 0<rows<=delta['writers'] and
          rows<=delta['changed_features'] and
          ('current_visible' not in delta or rows<=delta['current_visible']),'TAIL_RESTORED_COUNT')


def validate_wave(rpt, prior, requested, shared):
    old, new = prior.get('attempts', {}), rpt['attempts']
    diff = {k: n - old.get(k, 0) for k, n in new.items()}
    hist = {k: n - prior.get('batches', {}).get(k, 0) for k, n in rpt['batches'].items()}
    check(all(n >= 0 for n in (*diff.values(), *hist.values())) and
          not any(rpt[k] for k in ('first_failure','missing','rejected')) and
          diff['consumed'] == diff['attempts'] == diff['hits'] + diff['skips'] == sum(hist.values()) > 0
          and not diff['failed'], 'CONSUMPTION')
    maximum = max(int(k.split('-')[0]) for k, n in hist.items() if n)
    check(0 < maximum <= requested, 'NON_ISOLATED')
    expected = diff['hits'] > 0
    if requested == 1 and shared:
        expected = diff['hits'] == 0 and (rpt['skipped'].get('NOT_CO_SCHEDULED', 0) -
                    prior.get('skipped', {}).get('NOT_CO_SCHEDULED', 0) == diff['attempts'])
    return dict(requests=requested, observed_max=maximum, histogram={k:n for k,n in hist.items() if n},
                **diff, membership=rpt['membership_sha256'], matched=expected and (requested == 1 or maximum > 1))
