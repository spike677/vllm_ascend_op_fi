"""Verify AllGather readers and the per-expert ownership join from original replies."""
from q4_preflight19 import check
from service_trial21 import hex_id,moe_wave,moe_domain


def group_wave(rows,prior,role,micro,*,membership=None):
    reports={r['rank']:r['value']['report'] for r in rows}
    check(len(rows)==len(reports)==len(prior) and role in ('expert_routing','expert_capacity'),'MOE_MEMBERS')
    joined=moe_wave(reports,prior,micro=micro,capacity=role=='expert_capacity',membership=membership)
    return joined,reports


def domain_counts(views,role,micro,*,membership=None):
    """Deduplicate TP rank observations within each verified dispatch interval.

    With split EP ownership an overflow target has just one owner. In a replicated
    domain aggregate hit counts alone cannot identify which steps overlapped.
    Preserve a range unless the interval proves a single value.
    """
    check(len(views)==4,'MOE_FOUR_WAVES')
    domain=moe_domain(micro,membership)
    before={r:{} for r in domain}
    waves=[]
    for rows in views:
        result,before=group_wave(rows,before,role,micro,membership=membership)
        a=result['by_rank'][next(iter(domain))]
        calls=a['calls']
        eligible=sum(a['eligible'].values()) if role=='expert_capacity' else calls
        local=[result['by_rank'][r]['changed'] for r in domain]
        split=any(start>0 for start,_ in domain.values()) and role=='expert_capacity'
        total=sum(local)
        low=total if split else max(local)
        high=total if split else min(eligible,total)
        check(0<=low<=high<=eligible<=calls,'MOE_GROUP_INTERVAL')
        waves.append(dict(calls=calls,eligible=eligible,by_rank=local,
                          **(dict(members=list(domain)) if membership is not None else {}),
                          changed_min=low,changed_max=high,
                          membership=a['digest'],eligible_by_expert=a['eligible']))
    lo,hi=(sum(w[k] for w in waves) for k in ('changed_min','changed_max'))
    return dict(accounting='single_ep_owner' if split else 'replicated',
                calls=sum(w['calls'] for w in waves),
                rank_writes=sum(sum(w['by_rank']) for w in waves),
                changed_min=lo,changed_max=hi,exact=lo==hi,waves=waves)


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


def samples(recipe,records):
    capacity=recipe['role']=='expert_capacity'
    check((recipe['role'],recipe['mode'],recipe['gain'],recipe['semantic_version']) in (
        ('expert_capacity','expert_overflow',1,'1.0.0'),
        ('expert_routing','router_round',3,'1.0.0')) and
          recipe['consumer']=='npu_moe_token_unpermute','MOE_RECIPE')
    check(bool(records),'MOE_EMPTY_SAMPLES')
    result={}
    for key,example in records.items():
        detail=example['detail']
        m=detail['metrics']
        check(detail['code']==('CHANGED' if m['changed'] else 'NO_OPERAND_CHANGE')
              and m['reader']==recipe['consumer'] and m['dispatch']=='TokenDispatcherWithAllGather'
              and m['producer'] in ('_apply_router_linear','_compute_router_logits','gate.weight:F.linear')
              and len(example['per_request_output'])==int(key.split('-')[0])
              and all(map(hex_id,[example['source'],example['output'],*example['per_request_output']]))
              and all(hex_id(m[k]) for k in ('before_scores','selector_input','logical','logical_sets',
                  'physical_sha256','permutation','dispatch_ids','selected_weights','group_list','sorted_input',
                  'expert_result','abs_indices','before_weights','probs','combined','finalized')),
              'MOE_READ_CHAIN')
        ids,physical=m['first_ids'],m['first_physical']
        requests,kind=key.split('-')
        check(requests.isdigit() and 0<int(requests)<=8 and
              kind==('single' if m['valid_rows']==int(requests) else 'multi'),
              'MOE_BATCH_KEY')
        count=len(ids)
        experts={8:256,6:384}.get(count)
        check(experts and len(set(ids))==len(physical)==count and m['shared']==0 and
              len(set(physical))==count and all(type(x) is int and 0<=x<experts for x in ids+physical)
              and m['local'] in ([[0,256]] if count==8 else [[0,192],[192,384]]) and
              0<=m['changed']==m['changed_rows']<=m['valid_rows'] and m['valid_rows']>=int(key.split('-')[0]),
              'MOE_EFFECTIVE_ROWS')
        if capacity:
            over=max(m['assigned']-m['capacity'],0)
            check(type(m['owned']) is bool and type(m['physical']) is int and
                  type(m['expert']) is int,'MOE_IDENTITY')
            a,b=m['local']
            check(m['before_scores']==m['selector_input'] and example['source']==m['before_weights']
                  and m['capacity']==(m['valid_rows']*count+experts-1)//experts
                  and 0<=m['expert']<experts and 0<=m['physical']<experts
                  and 1<=m['assigned']<=m['valid_rows'] and m['over_capacity']==over
                  and m['changed']<=over and m['owned']==(a<=m['physical']<b)
                  and (m['before_weights']!=m['probs'])==bool(m['changed']),'MOE_EXCESS')
            if m['changed']:
                check(m['owned'] and m['last_kept']!=m['first_omitted'] and
                      all(0<=x[1]<count and x[0]>=0 for x in (m['last_kept'],m['first_omitted'])),
                      'MOE_OMITTED_OWNER')
            else:
                check(m['reason']==('NONLOCAL' if not m['owned'] else
                      'ALREADY_ZERO' if over else 'WITHIN_CAPACITY'),'MOE_SKIP')
        else:
            check(m['levels']==recipe['gain'] and m['before_weights']==m['probs'] and
                  example['source']==m['before_scores'] and
                  (m['before_scores']!=m['selector_input'])==bool(m['changed']),'MOE_SCORE_RELATION')
        result[key]=m
    return result

def compare_first(roles):
    """Use pre-merge selection as an unmodified *selector* control, never as an OFF output."""
    a=roles['moe.expert_overflow']
    b=roles['moe.router_round']
    check(a['inputs']==b['inputs'] and a['recipe']['scope']==b['recipe']['scope']
          and set(a['dispatch'])==set(b['dispatch'])=={'0','1'},'MOE_CONTROL_IDENTITY')
    observations={}
    for rank in ('0','1'):
        x,y=a['dispatch'][rank],b['dispatch'][rank]
        check(all(x[k]==y[k] for k in ('replica','ownership','dispatch','site','method')),'MOE_CONTROL_BINDING')
        def initial(run):
            samples=run['measurement']['routing'][rank]['first']
            trial=[(k,v) for k,v in samples.items() if v['step']==1 and k.startswith('1-')]
            if not trial:
                return None,None
            check(len(trial)==1,'MOE_CONTROL_AMBIGUOUS')
            key,m=trial[0]
            check(m['valid']>0 and all(hex_id(m[k]) for k in ('membership','before_scores','selector_input',
                  'logical','logical_sets','dispatch_ids')),'MOE_CONTROL_SAMPLE')
            return key,m
        key,c=initial(a)
        other,m=initial(b)
        if not (c and m and key==other and c['valid']==m['valid'] and
                c['selector_input']==c['before_scores']==m['before_scores']):
            observations[rank]=dict(matched=False,reason='NO_IDENTICAL_FIRST_SCORE_OPERAND')
            continue
        changed=c['logical_sets']!=m['logical_sets']
        reordered=not changed and c['logical']!=m['logical']
        remapped=c['logical']==m['logical'] and c['dispatch_ids']!=m['dispatch_ids']
        observations[rank]=dict(matched=True,first_key=key,valid=m['valid'],source=m['before_scores'],
            scores_changed=m['before_scores']!=m['selector_input'],sets_changed=changed,
            order_only=reordered,physical_only=remapped,
            first_row_replacements=len(set(c['first_ids'])-set(m['first_ids'])))
    return dict(by_rank=observations,reference='expert_overflow.pre_merge.first_single_request',
                comparable=all(v['matched'] for v in observations.values()),
                evidence_for_off_output=False)
