"""Acceptance protocol for the TP2 service. Never handles an activation in the client."""
import json
from pathlib import Path


def run(trial, name):
    from fault_injection.b3.service_catalogue import SCALE_PREDECESSOR
    from fault_injection.b3.service_quant_roles import verify_scale_edge
    from dcat_qsa_observer import MARK
    require=trial.require
    public=trial.PUBLIC[name]
    require(name==SCALE_PREDECESSOR and public=='quant.previous_token_scale'
            and trial.TP2 and not trial.V41 and not trial.DP_QUERIES and
            trial.EXERCISES==[name] and not MARK.exists(),'PREDECESSOR_TASK')
    snapshots,=json.loads((trial.OUT/'startup.json').read_bytes())
    identities=snapshots['identity']
    rows=[w['sites'][name] for w in snapshots['sites']]
    trial.verify_group(rows,[0,1])
    dispatch=rows[0]['dispatch']
    require(dispatch['scale_edge']['selector']=='eligible_pairs' and
            all(s['rank']==rank and s['tp']==[0,1] and s['runtime']['dp']==1
                for rank,s in enumerate(identities)),'PREDECESSOR_PLAN')
    trial.command('scale-show',['dcat','show',public])
    def run_stage(tag):
        with MARK.open('x') as fp:
            print(tag,file=fp)
        try:
            return trial.infer('scale-'+tag,[0],variant=name)
        finally:
            MARK.unlink()

    baseline=run_stage('baseline')
    trial.idle('scale-before')
    start=trial.command('scale-enable',['dcat','inject',public])
    try:
        initial=trial.command('scale-ready',['dcat','query',public])
        require(initial['active_key']==start['active_key'],'PREDECESSOR_START')
        armed=run_stage('active')
        query=trial.command('scale-query',['dcat','query',public])
        require(query['active_key']==start['active_key'],'PREDECESSOR_ACTIVE')
    finally:
        if not (trial.ROOT/'isolated').exists():
            clean=trial.command('scale-clean',['dcat','clean',public])
    trial.idle('scale-idle')
    idle=trial.command('scale-disabled',['dcat','query'])
    require(idle['active_key'] is None and clean['recovery_proven'] and
            len(clean['ranks'])==2 and all(r['idle_audit'] and r['bytes_verified'] for r in clean['ranks']),
            'PREDECESSOR_RECOVERY')
    restored=run_stage('restored')
    trial.idle('scale-final')
    require(baseline[0]['input_sha256']==armed[0]['input_sha256']==restored[0]['input_sha256'],
            'PREDECESSOR_PROMPT')
    receipts=clean['evidence']['applied']
    require(len(receipts)==2 and [x['rank'] for x in query['ranks']]==[0,1],'PREDECESSOR_ROSTER')
    for r,member in enumerate(query['ranks']):
        report=member['value']['report']
        counts=verify_scale_edge(report,dispatch['readers'])
        require(member['ok'] and report['ticket']==rows[r]['ticket'] and
                counts['changed_scale']>0 and counts['cross_changed']>0 and
                receipts[r]['scale_history_released'] and receipts[r]['final']==report,
                'PREDECESSOR_EVIDENCE')
    return dict(name=name,public=public,entry='dcat',partial_scope=bool(
                dispatch.get('excluded_pairs') or dispatch['scale_edge']['unshared']),
                layers=dispatch['geometry']['layers'],evidence='raw_validation_pending',
                served=[b[0]['tokens'] for b in (baseline,armed,restored)],qualification_granted=False)
