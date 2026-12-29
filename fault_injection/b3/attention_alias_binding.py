"""All-rank C11 binding from actual natural allocation, writer and numeric reader."""
import copy
from .attention_alias_contracts import NAME
from .attention_alias_join import review
from .attention_output_path import numeric_output_join
from .contract_dataflow import capture_events
from .entry_contract_catalog import REGISTRY
from .environment import fingerprint
from .foundation_binding import current,require,ZERO


def bind(runtime):
    p=runtime.alias_contracts;store=runtime.contract_store;reason=None;record=None;proof=None
    try:
        require(runtime.owner is None and not runtime.in_step,'ALIAS_BIND_IDLE');current(runtime);p.check_current(bound=False)
        require(store.foundation()['status']=='PASS' and store.bindings['C02']['status']=='PASS','ALIAS_C02_FOUNDATION_REQUIRED')
        require(p.last_report and p.last_report['phase']=='baseline','ALIAS_BASELINE_REQUIRED')
        proof=review(p.last_report);audit=runtime.audit()
        require(not audit['recovery_required'] and all(audit[k]==0 for k in ZERO),'ALIAS_AUDIT_NONZERO')
        evidence=dict(inputs=[fingerprint(p.role_sites),fingerprint(p.layouts)],outputs=[p.last_report['sha256']],
            consumer=[proof['sha256']],recovery_boundary=[fingerprint(audit),store.bindings['C38']['binding_sha256']],
            invalidation=[fingerprint(p.sources)])
        record=dict(status='PASS',layer=REGISTRY['contracts']['C11']['fixed_layer'],deployment_sha256=store.identity,
            boot_id=runtime.boot_id,inventory_sha256=store.inventory['sha256'],source_identity_sha256=fingerprint(p.sources),
            proofs=evidence,sites=[dict(site_id=s,evidence_sha256=[proof['sha256']]) for s in p.layouts],
            qualification_granted=False,mutation_recovery_tested=False)
        trial=copy.deepcopy(store);trial.record('C11',record)
    except Exception as error:reason=str(error) or type(error).__name__
    rows=runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        roles=fingerprint(p.role_sites),sources=fingerprint(p.sources),
        frames=None if proof is None else fingerprint([{k:v for k,v in c.items() if k not in ('base','write','consumer','witness')} for c in proof['calls']])))
    require(len(rows)==len(runtime.group.members) and {r['rank'] for r in rows}==set(runtime.group.members)
        and all(r['reason'] is None and r['members']==list(runtime.group.members) for r in rows)
        and all(len({r[k] for r in rows})==1 for k in ('roles','sources','frames')),'ALIAS_ALL_RANK_BINDING_REFUSED:'+str(rows))
    store.record('C11',record);store.record_role('attention.full_attention_backend',sites=list(p.layouts),proof_sha256=[proof['sha256']])
    p.bound_refs=list(p.refs);p.bound_sources=copy.deepcopy(p.sources);p.bound_layouts=copy.deepcopy(p.layouts)
    return dict(rank=runtime.rank,binding=store.bindings['C11'],qualification_granted=False)


def check_bound(runtime):
    store=runtime.contract_store
    if store.bindings['C11']['status']=='PASS':
        try:runtime.alias_contracts.check_current()
        except Exception as error:store.observe_failure('C11',str(error));raise
