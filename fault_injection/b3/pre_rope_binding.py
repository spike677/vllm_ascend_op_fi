"""C15 eligibility from a private reference joined to live KV boundaries."""
import copy
from .environment import fingerprint
from .foundation_binding import current,require,ZERO
from .kv_backend_binding import review as backend_review
from .pre_rope_join import review
from .pre_rope_sources import collect,check_objects

DEPENDENCIES=('C16','C17','C18','C20')


def same_refs(left,right):
    return len(left)==len(right) and all(a is x and n==m and f is g and s is t
        for (a,n,f,s),(x,m,g,t) in zip(left,right))


def bind(runtime):
    p=runtime.kv_backend_contracts;store=runtime.contract_store;reason=None;record=None;proof=None
    refs=[];sources=[];layouts={};caches={}
    try:
        current(runtime);require(runtime.owner is None and not runtime.in_step,'PRE_ROPE_BIND_IDLE')
        require(store.foundation()['status']=='PASS' and all(store.bindings[c]['status']=='PASS' for c in DEPENDENCIES),
            'PRE_ROPE_SHARED_DEPENDENCIES')
        p.check_current();require(p.last_report and p.last_report['phase']=='baseline','PRE_ROPE_BASELINE_REQUIRED')
        refs,sources,layouts,caches=collect(runtime,p.pre_rope_parents)
        require(sources==p.last_report['pre_rope_sources'] and same_refs(refs,p.pre_rope_refs),
            'PRE_ROPE_SOURCE_CHANGED')
        check_objects(p.pre_rope_parents,p.pre_rope_layouts,p.pre_rope_caches)
        io=backend_review(p.last_report,runtime.kv_release_contracts.last_report)['io'];proof=review(p.last_report,io)
        audit=runtime.audit();require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'PRE_ROPE_AUDIT_NONZERO')
        evidence=dict(inputs=[proof['sha256']],outputs=[p.last_report['sha256']],consumer=[io['sha256']],
            recovery_boundary=[store.bindings['C20']['binding_sha256'],fingerprint(audit)],
            invalidation=[fingerprint(sources),fingerprint(layouts)])
        record=dict(status='PASS',layer='dispatch',deployment_sha256=store.identity,boot_id=runtime.boot_id,
            inventory_sha256=store.inventory['sha256'],source_identity_sha256=fingerprint(sources),proofs=evidence,
            sites=[dict(site_id=s,evidence_sha256=[proof['sha256']]) for s in sorted(p.layouts)],
            mutation_recovery_tested=False,qualification_granted=False)
        copy.deepcopy(store).record('C15',record)
    except Exception as error:reason=str(error) or type(error).__name__
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        sources=fingerprint(sources),semantics=None if proof is None else fingerprint([
            dict(site=x['site'],frame=x['frame'],step=x['step']) for x in proof['proofs']])))
    require(len(rows)==len(runtime.group.members) and {r['rank'] for r in rows}==set(runtime.group.members)
        and all(r['members']==list(runtime.group.members) and r['reason'] is None for r in rows)
        and all(len({r[k] for r in rows})==1 for k in ('sources','semantics')),'PRE_ROPE_ALL_RANK_BINDING_REFUSED:'+str(rows))
    store.record('C15',record);p.bound_pre_rope_refs=refs;p.bound_pre_rope_sources=copy.deepcopy(sources)
    p.bound_pre_rope_parents=dict(p.pre_rope_parents);p.bound_pre_rope_layouts=copy.deepcopy(layouts);p.bound_pre_rope_caches=dict(caches)
    return dict(rank=runtime.rank,binding=store.bindings['C15'],qualification_granted=False)


def check_bound(runtime):
    if runtime.contract_store.bindings['C15']['status']!='PASS':return
    try:
        p=runtime.kv_backend_contracts
        require(all(runtime.contract_store.bindings[c]['status']=='PASS' for c in DEPENDENCIES),'PRE_ROPE_DEPENDENCY_REVOKED')
        refs,sources,_,_=collect(runtime,p.bound_pre_rope_parents)
        require(sources==p.bound_pre_rope_sources and same_refs(refs,p.bound_pre_rope_refs),'PRE_ROPE_SOURCE_CHANGED')
        check_objects(p.bound_pre_rope_parents,p.bound_pre_rope_layouts,p.bound_pre_rope_caches)
    except Exception as error:runtime.contract_store.observe_failure('C15',str(error));raise
