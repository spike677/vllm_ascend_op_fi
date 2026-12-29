"""Bind per-row human review to immutable route and restoration evidence."""
from decimal import Decimal
if __package__ == 'replay':
    from service_trial21 import RANGE_WHEEL
else:
    from ..service_trial21 import RANGE_WHEEL
from .receipts import ROOT, check, pack, read, sha


def binding(review,proof):
    check(set(proof['routes'])>={'dcat','cfe'} and all(
        r['audit'] and r['recovery']=='state_verified'
        for r in [*proof['routes'].values(),proof['measurement']]),'ROUTE_PROOF')
    recipe=proof['recipe']
    check(int(review['row'])==recipe['row'] and review['version']==recipe['semantic_version']
          and Decimal(review['gain'])==Decimal(str(recipe['gain'])) and review['reader']==recipe['consumer'],
          'REVIEW_CONTRACT')
    check(review['grade'] in ('原机理一致','部分机理一致','效果代理','证据不足') and
          review['finding'] and review['counterexample'],'MANUAL_DECISION')
    if recipe['role']=='sampler' and recipe['mode']=='repeat_counter':
        check(review['grade']!='原机理一致','CDF_NOT_EXPONENTIAL_DIVISION')
    if recipe['role']=='attention_key_mass':
        check(review['grade']!='原机理一致','KEY_MASS_LOGICAL_GROUP_ONLY')
        for route in [*proof['routes'].values(),proof['measurement']]:
            replay=route['key_mass']
            check(replay['verified'] and not replay['kernel_modified'] and
                  not replay['cache_written'],'KEY_MASS_READER_PROOF')
    if recipe['role']=='residual_destination':
        check(review['grade']!='原机理一致','DESTINATION_OPERAND_ONLY')
        for route in [*proof['routes'].values(),proof['measurement']]:
            evidence=route['destination']
            check(evidence['verified'] and not evidence['producer_pointer_changed'] and
                  not evidence['original_written'],'DESTINATION_READER_PROOF')
    if recipe['role']=='matmul_inputs':
        check(review['grade']!='原机理一致','UNOBSERVED_ACCUMULATOR')
        for route in [*proof['routes'].values(),proof['measurement']]:
            receipt=route['cancellation']
            check(receipt['verified'] and not receipt['accumulator_proven']
                  and not receipt['output_replaced'] and all(r['operand_reads']>0
                  for r in receipt['by_rank'].values()),'RANGE_OPERAND_PROOF')
    if recipe['role']=='projection_output':
        check(review['grade']=='效果代理','OUTPUT_PROXY_CLAIM')
    if recipe['role']=='head_reduction' and review['grade']=='原机理一致':
        for route in [*proof['routes'].values(),proof['measurement']]:
            result=route['reduction']['comparison']
            check(result['order_deltas']>0 and result['order_sensitive'],'ORDER_UNPROVEN')
            check(result['output_deltas']>0 and result['reverse_received']
                  and result['output_affected'],'ORDER_OUTPUT_UNPROVEN')
    return dict(**review,role=recipe['role'],site=recipe['scope'],adapter=recipe['adapter_version'],
                writes_and_consumption=True,routes=proof['routes'],
                measurement=proof['measurement'],comparison=proof.get('comparison'),
                **({'selection_control':proof['selection_control']} if recipe['role']=='expert_routing' else {}),
                historical_reproduction=False,
                field_validated=False,qualification_granted=False)


def range_recovery(controls, window, measurement, joined, pressure, refs):
    """Scope a human state review to this one original, including isolated drift."""
    if not any(x['off_token_difference'] for run in (window,measurement)
               for x in run['validated']):
        return
    # A matching idle baseline alone says nothing about the post-clean result.
    controls['verified']=False
    controls['post_clean']='pending_review'
    tag=joined['formal']
    if not pressure or not (ROOT/(tag+'-state-review.json')).exists():
        return
    from .comparison import compare_windows
    if __package__ == 'replay':
        import range_off as tool
    else:
        from .. import range_off as tool
    check(joined['artifact']==RANGE_WHEEL and tag=='qx35' and joined['measured']=='qxe35',
          'RANGE_OFF_SCOPE')
    original=compare_windows(tag,'qxe35',RANGE_WHEEL,persistent=False)
    review=read(ROOT/'qx35-state-review.json')
    plain=tool.compare_control()
    logits=tool.probe()
    check(read(ROOT/'qx35-off-contrast.json')==original
          and read(ROOT/'qx35-off-plain.json')==plain
          and read(ROOT/'qxe35-off-candidates.json')==logits
          and review['formal_archive']==joined['formal_archive']
          and review['measurement_archive']==joined['measurement_archive']
          and review['pressure_archive']==pressure['archive']
          and review['control_archive']==plain['archive']
          and review['control_sha256']==sha(pack(plain))
          and review['contrast_sha256']==sha(pack(original))
          and review['candidates_sha256']==sha(pack(logits))
          and review['basis']=='PLAN v1.8 §5.2' and review['finding']
          and review['decision']=='state_verified' and review['qualification_granted'] is False
          and review['exact_tokens'] is original['exact'] is False
          and review['proven_cause'] is False and controls['idle_within_control']
          and not any(controls['repeat_after_clean'].values()) and all(controls['exact'].values())
          and not any(x['off_token_drift'] for x in pressure['evidence'])
          and [(x['tag'],x['mode'],x['changed']) for x in original['cases']]
          ==[('qx35','dcat',[1]),('qx35','cfe',[]),('qxe35','dcat',[])],
          'RANGE_OFF_APPLICABILITY')
    controls.update(post_clean='state_verified',exact_recovery=False,state_review=review['finding'])
    refs.extend(['qx35-state-review.json','qx35-off-contrast.json','qx35-off-plain.json',
                 'qxe35-off-candidates.json','qxplain35-review.json'])
