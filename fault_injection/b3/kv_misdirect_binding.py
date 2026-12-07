"""C21 eligibility from real owned slots and the unchanged writer/ledger."""
import copy
from .environment import fingerprint
from .foundation_binding import current,require,ZERO
from .kv_backend_binding import review as backend_review
from .kv_misdirect_join import review
from .kv_misdirect_sources import collect

DEPENDENCIES=('C16','C17','C18','C20')


def bind(runtime):
    p=runtime.kv_backend_contracts;store=runtime.contract_store;reason=None;record=None;proof=None
    refs=[];sources=[]
    try:
        current(runtime);require(runtime.owner is None and not runtime.in_step,'KV_MISDIRECT_BIND_IDLE')
        require(store.foundation()['status']=='PASS' and all(store.bindings[c]['status']=='PASS' for c in DEPENDENCIES),
            'KV_MISDIRECT_SHARED_DEPENDENCIES')
        p.check_current();require(p.last_report and p.last_report['phase']=='baseline','KV_MISDIRECT_BASELINE_REQUIRED')
        refs,sources=collect();require(sources==p.last_report['misdirect_sources'],'KV_MISDIRECT_SOURCE_CHANGED')
        require(len(refs)==len(p.misdirect_refs) and all(a is x and n==m and f is g
            for (a,n,f,_),(x,m,g,_) in zip(refs,p.misdirect_refs)),'KV_MISDIRECT_FUNCTION_CHANGED')
        io=backend_review(p.last_report,runtime.kv_release_contracts.last_report)['io'];proof=review(p.last_report,io)
        audit=runtime.audit();require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'KV_MISDIRECT_AUDIT_NONZERO')
        evidence=dict(inputs=[proof['sha256']],outputs=[p.last_report['sha256']],consumer=[io['sha256']],
            recovery_boundary=[store.bindings['C20']['binding_sha256'],fingerprint(audit)],invalidation=[fingerprint(sources)])
        record=dict(status='PASS',layer='module',deployment_sha256=store.identity,boot_id=runtime.boot_id,
            inventory_sha256=store.inventory['sha256'],source_identity_sha256=fingerprint(sources),proofs=evidence,
            sites=[dict(site_id=s,evidence_sha256=[proof['sha256']]) for s in sorted(p.layouts)],
            mutation_recovery_tested=False,qualification_granted=False)
        copy.deepcopy(store).record('C21',record)
    except Exception as error:reason=str(error) or type(error).__name__
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        sources=fingerprint(sources),semantics=None if proof is None else fingerprint([
            dict(site=x['site'],frame=x['frame'],relation=x['relation']) for x in proof['proofs']])))
    require(len(rows)==len(runtime.group.members) and {r['rank'] for r in rows}==set(runtime.group.members)
        and all(r['members']==list(runtime.group.members) and r['reason'] is None for r in rows)
        and all(len({r[k] for r in rows})==1 for k in ('sources','semantics')),'KV_MISDIRECT_ALL_RANK_BINDING_REFUSED:'+str(rows))
    store.record('C21',record);p.bound_misdirect_refs=refs;p.bound_misdirect_sources=copy.deepcopy(sources)
    return dict(rank=runtime.rank,binding=store.bindings['C21'],qualification_granted=False)


def check_bound(runtime):
    if runtime.contract_store.bindings['C21']['status']!='PASS':return
    try:
        p=runtime.kv_backend_contracts
        require(all(runtime.contract_store.bindings[c]['status']=='PASS' for c in DEPENDENCIES),'KV_MISDIRECT_DEPENDENCY_REVOKED')
        refs,sources=collect();require(sources==p.bound_misdirect_sources,'KV_MISDIRECT_SOURCE_CHANGED')
        require(len(refs)==len(p.bound_misdirect_refs) and all(a is x and n==m and f is g
            for (a,n,f,_),(x,m,g,_) in zip(refs,p.bound_misdirect_refs)),'KV_MISDIRECT_FUNCTION_CHANGED')
    except Exception as error:runtime.contract_store.observe_failure('C21',str(error));raise
