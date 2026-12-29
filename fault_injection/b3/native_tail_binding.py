import copy
from .environment import fingerprint
from .foundation_binding import current,require,ZERO
from .entry_contract_catalog import REGISTRY
from .native_tail_join import review
from .kv_head_contract import all_rank_heads

CONTRACTS=('C17','C18','C26','C27','C31')

def bind(runtime):
    p=runtime.native_tail_contracts;store=runtime.contract_store;reason=None;proof=None;records={}
    try:
        require(runtime.owner is None and not runtime.in_step,'KV_BIND_IDLE');current(runtime);p.check_current(bound=False)
        require(store.foundation()['status']=='PASS' and store.bindings['C20']['status']=='PASS','KV_BIND_FOUNDATION_AND_RELEASE_REQUIRED')
        require(p.last_report and p.last_report['phase']=='baseline','KV_BIND_BASELINE_REQUIRED')
        release=runtime.kv_release_contracts.last_report;proof=review(p.last_report,release)
        require(tuple(p.last_report['members'])==runtime.group.members and p.last_report['rank']==runtime.rank,'KV_BIND_GROUP_CHANGED')
        expected=set(p.layouts)
        for name,recipe in REGISTRY['recipes'].items():
            if 'C31' in recipe['required_contract_ids']:
                pairs=runtime.target_cache.get(name,[])
                require({s for s,_ in pairs}==expected and all(runtime.modules[s] is obj for s,obj in pairs),
                    'KV_BIND_RECIPE_TARGETS_DIVERGED')
        audit=runtime.audit();require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'KV_BIND_AUDIT_NONZERO')
        evidence=dict(inputs=[fingerprint(p.role_sites),fingerprint(p.layouts)],outputs=[p.last_report['sha256']],
            consumer=[proof['sha256']],recovery_boundary=[fingerprint(audit),store.bindings['C20']['binding_sha256']],
            invalidation=[fingerprint(p.sources),fingerprint(p.table_sources),fingerprint(p.route_sources)])
        for cid in CONTRACTS:
            records[cid]=dict(status='PASS',layer=REGISTRY['contracts'][cid]['fixed_layer'],deployment_sha256=store.identity,
                boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],source_identity_sha256=fingerprint(p.sources),
                proofs=copy.deepcopy(evidence),sites=[dict(site_id=s,evidence_sha256=[proof['sha256']]) for s in p.layouts],
                qualification_granted=False,mutation_recovery_tested=False)
            copy.deepcopy(store).record(cid,records[cid])
    except Exception as error:reason=str(error) or type(error).__name__
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        sites=sorted(p.layouts),sources=fingerprint(p.sources),heads=None if proof is None else proof['heads'],
        engine=None if proof is None else proof['io']['engine_proof_sha256'],
        steps=None if proof is None else fingerprint([dict(site=c['site'],step=c['step']) for c in proof['io']['calls']])))
    require(len(rows)==len(runtime.group.members) and {r['rank'] for r in rows}==set(runtime.group.members)
        and all(r['reason'] is None and r['members']==list(runtime.group.members) for r in rows)
        and all(len({fingerprint(r[k]) for r in rows})==1 for k in ('sites','sources','engine','steps')),
        'KV_ALL_RANK_BINDING_REFUSED:'+str([{k:v for k,v in r.items() if k!='heads'} for r in rows]))
    all_heads={site:all_rank_heads(runtime.group.members,[r['heads'][site] for r in rows]) for site in p.layouts}
    for cid,record in records.items():
        record['proofs']['inputs'].append(fingerprint(all_heads));store.record(cid,record)
    store.record_role('attention.new_key_all_layers',sites=list(p.layouts),proof_sha256=[proof['sha256']])
    p.bound_refs=list(p.refs);p.bound_sources=copy.deepcopy(p.sources);p.bound_layouts=copy.deepcopy(p.layouts)
    p.bound_head_sources=copy.deepcopy(p.head_sources);p.bound_route_sources=copy.deepcopy(p.route_sources)
    p.bound_fact_objects=list(p.fact_objects);p.bound_table_objects=list(p.table_objects);p.bound_table_sources=copy.deepcopy(p.table_sources)
    p.bound_cache_objects=list(p.cache_objects)
    q=runtime.kv_backend_contracts
    for field in ('refs','sources','layouts','head_sources','route_sources','fact_objects','table_objects','table_sources','cache_objects'):
        setattr(q,'bound_'+field,getattr(p,'bound_'+field))
    return dict(rank=runtime.rank,contracts=list(CONTRACTS),heads=all_heads,qualification_granted=False)


def check_bound(runtime):
    if runtime.contract_store.bindings['C31']['status']=='PASS':
        try:runtime.native_tail_contracts.check_current()
        except Exception as error:
            for cid in CONTRACTS:runtime.contract_store.observe_failure(cid,str(error))
            runtime.contract_store.roles.pop('attention.new_key_all_layers',None)
            raise
