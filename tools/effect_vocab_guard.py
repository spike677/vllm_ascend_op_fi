"""Read-only effect evidence for the existing vocabulary-sharded row12 provider.

This does not grant execution authority. Real shard bounds are recorded at the
head consumer and independently checked across ranks by the scalar reviewer.
"""
from tools.product_effect_probe import COUNTERS,require

MECHANISM='external.row12_lm_head_weight'
REASON='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'


def row_evidence(state,rank,owner):
    require(state.get('derived_copy')=='SOURCE_AUDITED_NO_DERIVED_COPIES'
        and state.get('failure') is None and state.get('target_token_ids')==[10,11,12]
        and state.get('named_variant')=='token_rows_10_11_12_half','LM_HEAD_EFFECT_IDENTITY_UNPROVEN')
    readers=state.get('readers',[]);samplers=state.get('sampler_readers',[]);events=state.get('events',[])
    require(readers and len(readers)==len(samplers)
        and [r.get('request_id') for r in readers]==[r.get('request_id') for r in samplers]
        and all(r.get('request_id') and r.get('consumer')=='aten::linear' for r in readers)
        and all(r.get('consumed') is True and r.get('failed') is False for r in samplers),
        'LM_HEAD_REAL_HEAD_AND_SAMPLER_JOIN_UNPROVEN')
    guard=state.get('local_rows')==[]
    if guard:
        require(state.get('guard_reason')==REASON and not events and state.get('reader_observations')==0
            and all(r.get('guard') is True and not r.get('consumed') for r in readers),'LM_HEAD_NONOWNER_GUARD_UNPROVEN')
        counts=dict.fromkeys(COUNTERS,0);counts['observed']=len(readers);elements=0
    else:
        require(state.get('guard_reason') is None and len(state.get('local_rows',[]))==3
            and len(events)==1 and state.get('reader_observations')==len(readers)
            and all(r.get('guard') is False and r.get('consumed') is True
                and r.get('target_token_ids')==[10,11,12] and len(r.get('weight_sha256',''))==64 for r in readers),
            'LM_HEAD_OWNER_READ_UNPROVEN')
        require(all(e.get('restore_kind')=='BYTE_EXACT_SAME_ALLOCATION_GENERATION'
            and e.get('consumed')==e.get('restored')==1 and e.get('failed')==0 for e in events),
            'LM_HEAD_REGION_RESTORE_UNPROVEN')
        counts={k:sum(e[k] for e in events) for k in COUNTERS};elements=sum(e['changed_elements'] for e in events)
    require(state.get('recovery')==dict(bytes_restored=True,resources_zero=True),'LM_HEAD_RESOURCES_REMAIN')
    return dict(rank=rank,owner=owner,provider_owner=state['owner'],counts=counts,changed_elements=elements,
        guard_reason=REASON if guard else None,target_token_ids=[10,11,12],
        reader_observations=len(readers),sampler_observations=len(samplers),
        count_basis='PERSISTENT_REGION_WRITES; nonowner observed actual head reads without writes',
        request_ids=sorted({r['request_id'] for r in readers}),consumer=True,bytes_restored=True,
        resources_zero=True,canary_exact=True,evidence_paths=['disabled.cleanup.unregister.*.response.provider_state',
            'EFFECT-RAW.workers.fault.hit_observations.vocab_ownership'])


def validate_guard(mechanism,counts,proof):
    require(mechanism==MECHANISM and counts['observed']>0 and
        all(counts[k]==0 for k in COUNTERS if k!='observed') and
        proof.get('guard_reason')==REASON and proof.get('target_token_ids')==[10,11,12],
        'VOCAB_GUARD_COUNT_OR_IDENTITY_UNPROVEN')


class LMHeadHitReader:
    def __init__(self,worker,mechanism):
        require(mechanism==MECHANISM,'LM_HEAD_EFFECT_MECHANISM_REQUIRED')
        self.worker=worker;self.events=None;self.offset=0;self.serial=0

    def provider(self):
        runtime=getattr(self.worker,'_demoncat_worker_fault_runtime',None)
        return getattr(getattr(runtime,'_leases',{}).get(MECHANISM),'provider',None)

    def begin(self):
        self.events=getattr(self.provider(),'requests',None)
        self.offset=len(self.events) if isinstance(self.events,list) else 0;self.serial=0

    def read(self,identities):
        p=self.provider()
        if p is None:return dict(status='NO_ACTIVE_MECHANISM_LEASE',hits=[])
        events=p.requests
        if events is not self.events:self.events=events;self.offset=0
        require(self.offset<=len(events),'LM_HEAD_EVENT_OFFSET_CHANGED')
        shard=p.module.shard_indices;start=shard.org_vocab_start_index;end=shard.org_vocab_end_index
        require(type(start) is int and type(end) is int and 0<=start<end,'LM_HEAD_SHARD_BOUNDS_UNPROVEN')
        targets=[x for x in (10,11,12) if start<=x<end];guard=not targets
        require(targets in ([],[10,11,12]) and bool(p.local_rows)==bool(targets),'LM_HEAD_SPLIT_OR_DRIFTED_OWNERSHIP')
        current={i['request_id']:i for i in identities};hits=[];guards=[]
        for event in events[self.offset:]:
            self.serial+=1;rid=event.get('request_id')
            require(rid in current and event.get('consumer')=='aten::linear' and event.get('guard') is guard,
                'LM_HEAD_REAL_REQUEST_CONSUMER_UNPROVEN')
            i=current[rid];item=dict(site=p.label,call_serial=self.serial,applied=not guard,
                requests=[dict(logical_request=i['logical_request'],generation_position=i['position'])])
            if guard:
                require(not event.get('consumed'),'LM_HEAD_NONOWNER_FALSE_WRITE')
                item.update(reason=REASON,failed=False);guards.append(item)
            else:
                require(event.get('consumed') is True and event.get('target_token_ids')==[10,11,12]
                    and len(event.get('weight_sha256',''))==64,'LM_HEAD_OWNER_VALUE_CONSUMER_UNPROVEN')
                hits.append(item)
        self.offset=len(events)
        return dict(status='ACTUAL_SITE_EVENTS',execution_scope='VOCABULARY_SHARDED_WEIGHT',hits=hits,
            ineligible_calls=guards,vocab_ownership=dict(start=start,end=end,target_token_ids=[10,11,12],guard=guard))
