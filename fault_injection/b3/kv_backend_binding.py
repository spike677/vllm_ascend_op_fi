"""C16/C17/C18 admission from this process's reviewed real writer/reader chain."""
import copy
from .environment import fingerprint
from .foundation_binding import current,require,ZERO
from .entry_contract_catalog import REGISTRY
from .kv_backend_join import review_io
from .kv_head_contract import local_heads,all_rank_heads
from .kv_route_contract import reader_routes

CONTRACTS=('C16','C17','C18')
BACKEND_SHA='4ba903ee8afb23012e78870034b1280039ccf81edb41b8e16f00e6e5bbc4c076'
TABLE_SHA='6c17cb4ce9a461c0b8f30bfa6bf3a91ad0eaf44d1bf08b780af59d2ae52071b7'


def review(report,release):
    proof=review_io(report,release);sites=set(report['roles']['attention.full_attention_backend'])
    require(sites==set(report['head_sources'])==set(report['route_sources']),'KV_BIND_SITE_FACTS')
    for site in sites:
        for name in ('reshape_and_cache','forward_impl'):
            rows=[r for r in report['sources'][site] if r['name']==name]
            require(rows and all(row['source_sha256']==BACKEND_SHA for row in rows)
                and len({row['source_path'] for row in rows})==1,'KV_BIND_BACKEND_SOURCE_UNREVIEWED')
        reader_routes(report['route_sources'][site])
    require(report['block_table_sources'] and all(row['functions'] and all(
        fn['source_sha256']==TABLE_SHA for fn in row['functions']) for row in report['block_table_sources']),
        'KV_BIND_BLOCK_TABLE_SOURCE_UNREVIEWED')
    heads={}
    for site in sites:
        shapes={tuple(c['mapping']['cache_shape']) for c in proof['calls'] if c['site']==site}
        require(len(shapes)==1,'KV_BIND_CACHE_LAYOUT_CHANGED')
        shape=list(next(iter(shapes)));head=report['head_sources'][site]
        local_heads(report['rank'],tuple(report['members']),head,shape)
        heads[site]=dict(rank=report['rank'],head=head,cache_shape=shape)
    if report['phase']=='fault':
        require(report['recipe_name'] in REGISTRY['recipes'] and 'C16' in REGISTRY['recipes'][report['recipe_name']]['required_contract_ids']
            and set(report['active_sites'])==sites and set(report['counts'])==sites
            and all(c[0]>0 and c[1]>0 and c[2]==0 for c in report['counts'].values()),'KV_BIND_FAULT_CONSUMPTION')
    return dict(io=proof,heads=heads,sha256=fingerprint(dict(io=proof,heads=heads)),binding_granted=False)


def bind(runtime):
    p=runtime.kv_backend_contracts;store=runtime.contract_store;reason=None;proof=None;records={}
    try:
        require(runtime.owner is None and not runtime.in_step,'KV_BIND_IDLE');current(runtime);p.check_current(bound=False)
        require(store.foundation()['status']=='PASS' and store.bindings['C20']['status']=='PASS','KV_BIND_FOUNDATION_AND_RELEASE_REQUIRED')
        require(p.last_report and p.last_report['phase']=='baseline','KV_BIND_BASELINE_REQUIRED')
        release=runtime.kv_release_contracts.last_report;proof=review(p.last_report,release)
        require(tuple(p.last_report['members'])==runtime.group.members and p.last_report['rank']==runtime.rank,'KV_BIND_GROUP_CHANGED')
        expected=set(p.layouts)
        for name,recipe in REGISTRY['recipes'].items():
            if 'C16' in recipe['required_contract_ids']:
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
    for name,recipe in REGISTRY['recipes'].items():
        if 'C16' in recipe['required_contract_ids']:
            store.select_branch(name,'all_observed_reader_routes',['C18'],[fingerprint(p.route_sources)])
    p.bound_refs=list(p.refs);p.bound_sources=copy.deepcopy(p.sources);p.bound_layouts=copy.deepcopy(p.layouts)
    p.bound_head_sources=copy.deepcopy(p.head_sources);p.bound_route_sources=copy.deepcopy(p.route_sources)
    p.bound_fact_objects=list(p.fact_objects);p.bound_table_objects=list(p.table_objects);p.bound_table_sources=copy.deepcopy(p.table_sources)
    p.bound_cache_objects=list(p.cache_objects)
    return dict(rank=runtime.rank,contracts=list(CONTRACTS),heads=all_heads,qualification_granted=False)


def check_bound(runtime):
    if any(runtime.contract_store.bindings[c]['status']=='PASS' for c in CONTRACTS):
        try:runtime.kv_backend_contracts.check_current()
        except Exception as error:
            for cid in CONTRACTS:runtime.contract_store.observe_failure(cid,str(error))
            runtime.contract_store.roles.pop('attention.new_key_all_layers',None)
            raise
