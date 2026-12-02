"""Read-only request-owned KV write/consumer evidence for EFFECT-RAW.

Snapshots belong to the existing v2 page-release protocol, not to this tool.
"""
from tools.product_effect_probe import COUNTERS,require


class KVHitReader:
    def __init__(self,worker,mechanism):
        require(mechanism.startswith(('external.row14_','external.row40_')),'KV_EFFECT_VARIANT_NOT_ADAPTED')
        self.worker=worker;self.mechanism=mechanism;self.events=None;self.offset=0;self.serial=0
    def provider(self):
        runtime=getattr(self.worker,'_demoncat_worker_fault_runtime',None)
        return getattr(getattr(runtime,'_leases',{}).get(self.mechanism),'provider',None)
    def begin(self):
        self.events=getattr(self.provider(),'call_events',None)
        self.offset=len(self.events) if isinstance(self.events,list) else 0;self.serial=0
    def read(self,identities):
        p=self.provider()
        if p is None:return dict(status='NO_ACTIVE_MECHANISM_LEASE',hits=[])
        events=p.call_events
        if events is not self.events:self.events=events;self.offset=0
        require(self.offset<=len(events),'KV_EFFECT_EVENTS_RESET')
        current={i['request_id']:i for i in identities};hits=[];excluded=[]
        for e in events[self.offset:]:
            self.serial+=1;rid=e.get('request_id')
            require(rid in current and e.get('site'),'KV_EFFECT_ACTUAL_REQUEST_UNPROVEN')
            i=current[rid];join=[dict(logical_request=i['logical_request'],generation_position=i['position'])]
            if not e.get('eligible'):
                require(self.mechanism.startswith('external.row40_') and e.get('inapplicable')=='ROW40_NO_PREVIOUS_OWNED_UNLEASED_SLOT'
                    and e.get('regions')==[] and all(e.get(k)==0 for k in COUNTERS if k!='observed')
                    and e.get('source_slot') in e.get('slot_mapping',[]),'KV_EFFECT_INELIGIBLE_CALL_UNPROVEN')
                excluded.append(dict(site=e['site'],call_serial=self.serial,applied=False,failed=False,
                    reason=e['inapplicable'],requests=join));continue
            require(e.get('eligible')==e.get('applied')==1
                and e.get('failed')==0 and e.get('regions') and e.get('non_target_exact') is True,
                'KV_EFFECT_ACTUAL_WRITER_UNPROVEN')
            hits.append(dict(site=e['site'],call_serial=self.serial,applied=True,
                event_kind='ACTUAL_REQUEST_OWNED_KV_WRITE',
                requests=join))
        self.offset=len(events)
        return dict(status='ACTUAL_SITE_EVENTS',execution_scope='REQUEST_OWNED_KV_WRITE',hits=hits,ineligible_calls=excluded)


def row_evidence(state,rank,owner):
    from experiments.blue_rows14_40_38_20261201.review_kv import non_target_proven
    events=state.get('events',[]);regions=state.get('region_events',[]);readers=state.get('readers',[])
    require(state.get('failure') is None and events and regions and len(state.get('selected_sites',[]))==16,
        'KV_EFFECT_FULL_ATTENTION_SITES_UNPROVEN')
    row40=any(e.get('mode') in ('in_block_offset','cross_block') for e in events)
    applied=[e for e in events if e.get('eligible')];skipped=[e for e in events if not e.get('eligible')]
    require(applied and (not skipped or (row40 and all(e.get('inapplicable')=='ROW40_NO_PREVIOUS_OWNED_UNLEASED_SLOT'
        and e.get('regions')==[] and all(e.get(k)==0 for k in COUNTERS if k!='observed') for e in skipped))),
        'KV_EFFECT_INELIGIBLE_CALL_UNPROVEN')
    require(all(e.get('eligible')==e.get('applied')==e.get('consumed')==e.get('restored')==1
        and e.get('failed')==0 and e.get('request_id') and e.get('non_target_exact') is True
        and non_target_proven(e,row40) for e in applied),'KV_EFFECT_ACTUAL_CALL_OR_NON_TARGET_UNPROVEN')
    counts={k:sum(e[k] for e in events) for k in COUNTERS}
    require(state.get('coverage')==counts,'KV_EFFECT_COUNT_SUM_MISMATCH')
    require(all(e.get('consumed')==e.get('restored')==1 and e.get('failed')==0
        and len(e.get('before_sha256',''))==64 and e['before_sha256']==e.get('restored_sha256')
        and ((e.get('byte_exact') is True and e.get('after_sha256')==e.get('expected_sha256')) if row40 else (
            e.get('reference_exact') is True and e.get('after_sha256')==e.get('reference_sha256')
            and (e.get('non_saturation_error_within_step') if e.get('saturation_allowed') else e.get('error_within_element_step'))))
        for e in regions),'KV_EFFECT_REFERENCE_OR_BYTES_UNPROVEN')
    if row40:
        require(len(regions)==4*len(applied) and all(e.get('source_slot') in e.get('slot_mapping',[])
            and e['source_slot']!=e.get('destination_slot') and
            ((e['source_slot']//128==e['destination_slot']//128) if e['mode']=='in_block_offset' else
             (e['source_slot']//128!=e['destination_slot']//128)) for e in applied),'KV_EFFECT_MISDIRECT_SLOT_RELATION')
    require(len(readers)==len(regions) and all(r.get('device_read_completed') is True
        and 'fused_infer_attention_score' in r.get('operator','') and r.get('request_id')
        and r['block_table_position']*128+r['end']<=r['seq_len'] for r in readers),
        'KV_EFFECT_REAL_FIA_RANGE_UNPROVEN')
    require(state.get('recovery')==dict(bytes_restored=True,resources_zero=True),'KV_EFFECT_RESOURCES_REMAIN')
    return dict(rank=rank,owner=owner,provider_owner=state['owner'],counts=counts,
        changed_elements=sum(e['changed_elements'] for e in events),consumer=True,bytes_restored=True,
        resources_zero=True,canary_exact=True,request_ids=sorted({e['request_id'] for e in events}),
        reader_observations=len(readers),count_basis='ACTUAL_KV_WRITER_CALLS; regions separately audited',
        evidence_paths=['disabled.cleanup.unregister.*.response.provider_state','disabled.canary'])
