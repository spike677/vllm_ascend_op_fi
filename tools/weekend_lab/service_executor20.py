"""Restartable blue validation driver. The window controller owns the service process."""
import json
from pathlib import Path
import sys

import service_probe20 as trial
from service_recovery20 import check_clean, check_output
from service_probe20 import check, command, infer, save, status, V41, SAMPLE, B8
from service_window_controller import EVIDENCE, idle, receipt_id, sha, activate


def step(name, payload):
    write = EVIDENCE/'last-state.json'
    temp = write.with_suffix('.next')
    temp.write_text(json.dumps(dict(stage=name, **payload), sort_keys=True))
    temp.replace(write)


def revoke_target():
    if trial.ROLES:
        chosen=json.loads((EVIDENCE/'scoped-trial.json').read_bytes())['targets']
        PUBLIC=trial.installed_public()
        # The final eligible target tests cleanup after removing the actual trial permit.
        order=['norm.output_gain','norm.variance_over','norm.variance_under',
               'rope.position_row_swap','rope.position_clip','attention.alias_write_loss',
               'kv.key_quant.int4.token_post','kv.misdirect.in_block']
        # Preserve the historical order, then include every new installed role.
        order.extend(k for k in PUBLIC if k not in order)
        eligible = [k for k in order if k in PUBLIC and PUBLIC[k]['internal_name'] in chosen]
        check(eligible and {PUBLIC[k]['internal_name'] for k in eligible} == set(chosen),
              'NO_REVOCATION_TARGET')
        return eligible[-1]
    if trial.INDEX_TRACE:
        from index_run52 import only_shared
        if only_shared(json.loads(Path('/trial/index-protocol.json').read_bytes())):
            return B8
    from service_trial21 import QSA_WHEEL
    build=json.loads(Path('/trial/build.json').read_bytes())
    return 'projection.input_buffer_swap' if build['sha256']==QSA_WHEEL else 'weight.requant_bias'


def run(public, route, selected, deployment, phase):
    use_multi = not V41 or trial.MULTI
    cfe = phase == 'cfe'
    PUBLIC=trial.installed_public()
    from fault_injection.b3.service_catalogue import CONTRACTS, describe
    internal = PUBLIC[public]['internal_name']
    spec = CONTRACTS[internal]
    random_trial=trial.RANDOM_TRIAL
    if random_trial:
        from fault_injection.b3.service_catalogue import model_contract
        check(spec.role.key=='sampler','RANDOM_SITE')
        spec=model_contract(spec,'v41' if V41 else 'q4')
    check(selected[internal].get('site'), 'SITE')
    tokens = 1 if V41 and not trial.MULTI else 4
    normal = [list(range(30,94))] if V41 else SAMPLE['prompt'][:1]
    waves = [normal, normal]
    if use_multi:
        waves += [SAMPLE['prompt'][:2], SAMPLE['prompt'][:3]]
        if trial.MULTI and public==B8:
            waves += [SAMPLE['prompt']]
    elif public == B8:
        waves = [SAMPLE['prompt'], SAMPLE['prompt']]
    if trial.ROLES and spec.mode=='position_clip':
        from service_trial21 import text_waves
        waves=text_waves()
    label = dict(public=public, deployment=deployment, folder=trial.OUT.relative_to(EVIDENCE).as_posix())
    step('idle',label)
    before = command('show','show '+public)
    check(before['sites'][internal]==selected[internal] and
          all(r['value']['supported'] for r in before['ranks']), 'SHOW')
    if trial.INDEX_TRACE:
        from index_run52 import series
        series(trial,internal,'off',deployment)
    if trial.SEPARATE_OFF_SCORES:
        idle(status(),deployment)
        infer('score-base',waves[-1],tokens)
    if random_trial:
        infer('greedy-control',waves[-1],tokens)
        for repetition in range(2):
            infer('random-control-'+str(repetition),waves[-1],tokens,sampling=True)
    base = infer('base',waves[-1],tokens,sampling=random_trial)
    idle(status(),deployment)
    # Write intent before launching any mutating subprocess. No retry on a lost return.
    step('opening',label)
    opened = command('open',route['enable'] if cfe else 'inject '+public)
    key = opened['active_key']
    check(key['name']==internal and key['owner']==key['key'][1] and key['key'][0]==before['service'],'OWNER')
    step('active',dict(label,key=key))
    views=[]
    try:
        for i, batch in enumerate(waves):
            infer(f'work-{i}',batch,tokens,sampling=random_trial)
            view = command(f'query-{i}',route['status'] if cfe else 'query '+public)
            check(view['active_key']==key and receipt_id(view)==deployment,'ACTIVE_IDENTITY')
            views.append(view)
        if trial.INDEX_TRACE:
            series(trial,internal,'on',deployment,key)
        if trial.SCOPED and (cfe or trial.MEASURE) and revoke_target()==public:
            from service_trial21 import revoke
            permit=selected[internal]['permit']
            revoke(permit)
            save('revoked-before-clean',dict(permit=permit,owner=key['owner'],generation=key['key'][2]))
    finally:
        state = status()
        check(receipt_id(state)==deployment and not state['inflight'] and state['active_key']==key and
              all(r['value']['owner']==key['owner'] for r in state['ranks']), 'CLEAN_OWNER')
        step('closing',dict(label,key=key))
        closed = command('close',route['disable'] if cfe else 'clean '+public)
    check(closed['recovery_proven'] and closed['evidence']['stamp']['owner']==key['owner']
          and closed['evidence']['stamp']['generation']==key['key'][2],'CLEAN_PROOF')
    restored = infer('restored',waves[-1],tokens,sampling=random_trial)
    if trial.SEPARATE_OFF_SCORES:
        idle(status(),deployment)
        infer('score-restored',waves[-1],tokens)
    end = command('idle','query')
    idle(end,deployment)
    check_clean(closed,end,spec.persistent,vocabulary=public=='lm_head.vocabulary_collapse')
    if trial.INDEX_TRACE:
        series(trial,internal,'restored',deployment)
    ranks = {x['rank'] for x in end['identity']}
    expected=(describe(internal, 'v41' if V41 else 'q4',selected[internal]['site'])
              if hasattr(spec,'role') else describe(internal))
    facts=[]
    for rank in sorted(ranks):
        prior = dict(hits=0,attempts=0,consumed=0)
        batches = {}
        per_rank = []
        for batch, view in zip(waves,views):
            item, = [r['value'] for r in view['ranks'] if r['rank']==rank]
            rpt=item['report']
            check(item['recipe']==expected and not rpt['first_failure'] and
                  not rpt['missing'] and not rpt['rejected'] and not rpt['attempts']['failed'],'CONSUMER_ERROR')
            if trial.ROLES:
                check(rpt['reader']==expected['consumer'] and rpt['role']==expected['role']
                      and not rpt.get('fused_steps'), 'TEXT_DISPATCH')
            counts=rpt['attempts']
            check(counts['consumed']==counts['attempts']>prior['attempts'], 'CONTINUOUS_CONSUMPTION')
            if spec.persistent:
                owner=expected.get('role')!='vocabulary' or rank==0
                check(rpt['persistent_writes']==int(owner),'PERSISTENT_INSTALL_COUNT')
            delta={k:v-batches.get(k,0) for k,v in rpt['batches'].items()}
            multi=any(v>0 and not k.startswith('1-') for k,v in delta.items())
            per_rank.append(dict(requests=len(batch),calls=counts['consumed']-prior['consumed'],
                                 hits=counts['hits']-prior['hits'],membership=rpt['membership_sha256'],
                                 batches=delta,actual_multiple=multi))
            prior,batches=counts,rpt['batches']
        if trial.INDEX_TRACE:
            check(item['trace'] and item['trace']['failed'] is None,'INDEX_TRACE')
        elif trial.ROLES and trial.MEASURE and not V41:
            trace=item['trace']
            check(trace and trace['calls'] and not trace['dropped'] and not trace['failed'],'TEXT_LOGITS')
        else:
            check(not item['trace'],'UNEXPECTED_TRACE')
        check(bool(rpt['examples'])==trial.MEASURE and
              all(r['plugin'] and r['measure']==trial.MEASURE for r in end['identity']), 'MEASUREMENT_MODE')
        facts.append(dict(rank=rank,waves=per_rank))
    for i in range(len(waves)):
        check(len({r['waves'][i]['membership'] for r in facts})==1,'GROUP_JOIN')
    # A single sequence must skip the shared-scale fault. Two HTTP requests
    # are not proof that a device actually co-scheduled them.
    grouped=expected.get('role') in ('expert_capacity','expert_routing','shared_gate','vocabulary','head_reduction','projection_output','matmul_inputs','residual_destination','attention_key_mass')
    ok = all((grouped or (w['hits']==0 if w['requests']==1 and public==B8 else w['hits']>0))
             and (w['requests']==1 or w['actual_multiple']) for r in facts for w in r['waves'])
    if grouped:
        from service_trial21 import gate_wave, moe_wave
        previous={r:{} for r in ranks}
        for i,view in enumerate(views):
            reports={x['rank']:x['value']['report'] for x in view['ranks']}
            if expected['role'] in ('residual_destination','attention_key_mass'):
                from service_trial21 import attention_checks
                reviewer=attention_checks(expected['role'])
                check(reviewer.recipe_check(expected)==V41,'ATTENTION_MODEL')
                joined=reviewer.wave(reports,previous,micro=V41)
            elif expected['role']=='matmul_inputs':
                from service_trial21 import range_checks
                reviewer=range_checks(V41)
                reviewer.recipe_check(expected)
                joined=reviewer.wave(reports,previous,micro=V41)
            elif expected['role']=='projection_output':
                from service_trial21 import output_checks
                reviewer=output_checks()
                if reviewer.recipe_check(expected)!=V41:
                    raise ValueError('OUTPUT_READER_MODEL')
                joined=reviewer.wave(reports,previous,micro=V41)
            elif expected['role']=='head_reduction':
                from service_trial21 import reduction_checks
                reviewer=reduction_checks()
                reviewer.recipe_check(expected)
                joined=reviewer.wave(reports,previous,micro=V41)
            elif expected['role']=='vocabulary':
                from vocabulary_trial75 import wave as vocab_wave,recipe_check
                recipe_check(expected)
                joined=vocab_wave(reports,previous,micro=V41)
            elif expected['role']=='shared_gate':
                joined=gate_wave(reports,previous,micro=V41)
            else:
                joined=moe_wave(reports,previous,micro=V41,capacity=expected['role']=='expert_capacity')
            for r in facts:
                r['waves'][i]['dispatch']=joined['by_rank'][r['rank']]
            ok=ok and joined['verified']
            previous=reports
    recovery=check_output(base,restored,end['identity'],json.loads((EVIDENCE/'begin.json').read_bytes())['image'],
                          development=True)
    step('restored',dict(label,proof={k:sha(trial.OUT/(k+'.json')) for k in
        ('open','base','close','restored','idle')}))
    result=dict(public=public,semantic=expected['semantic_version'],ranks=facts,restored=True,audit=True,
                injection_result='verified' if ok else 'review',**recovery,
                state='passed' if ok else 'needs_review',mode=phase,
                real_elf=False,native_serve=True,measure=trial.MEASURE,qualification_granted=False)
    save('result',result)
    return result


def main():
    session=json.loads((EVIDENCE/'identity.json').read_bytes())
    deployment=session['id']
    idle(status(),deployment)
    parent=Path(sys.argv[1])
    trial.OUT=parent
    routes=trial.cfe_catalogue()
    listing=command('catalogue','list fault')
    check(receipt_id(listing)==deployment and listing['sites']==session['sites'],'RECONNECT')
    PUBLIC=trial.installed_public()
    from fault_injection.b3.service_catalogue import CONTRACTS
    results={}
    priority=['quant.scale_overestimate','weight.scale_corruption','quant.scale_transfer_corruption',
              'quant.rounding_bias','quant.batch_scale_crowding']
    order=list(dict.fromkeys(([B8] if trial.MULTI else [])+priority+list(routes)))
    if trial.ROLES:
        first=['norm.output_gain','norm.variance_over','norm.variance_under',
               'rope.position_row_swap','rope.position_clip']
        order=list(dict.fromkeys(first+order))
    if trial.SCOPED:
        last=revoke_target()
        order.remove(last)
        order.append(last)
    for public in order:
        route=routes[public]
        internal=PUBLIC[public]['internal_name']
        site=listing['sites'][internal]
        if 'reason' in site:
            results[public]=dict(state='outside_trial_or_blocked' if trial.ROLES else 'not_applicable',
                                 reason=site['reason'])
            continue
        phases=['dcat'] if trial.MEASURE else ['dcat','cfe']
        if (public=='quant.scale_overestimate' or trial.ROLES and public=='norm.output_gain') and not trial.MEASURE:
            phases.append('reopen')
        for phase in phases:
            contract=CONTRACTS[internal]
            if trial.RANDOM_TRIAL:
                from fault_injection.b3.service_catalogue import model_contract
                contract=model_contract(contract,'v41' if V41 else 'q4')
            label=contract.mode+'-'+phase
            checkpoint=EVIDENCE/('checkpoint-'+label+'.json')
            if checkpoint.exists():
                proof=json.loads(checkpoint.read_bytes())
                check(proof['deployment']==deployment and proof['public']==public,'CHECKPOINT')
                for path,h in proof['files'].items():
                    check(sha(EVIDENCE/path)==h,'CHECKPOINT_DRIFT')
                results[label]=proof['result']
                continue
            root=parent/label
            root.mkdir()
            trial.OUT=root
            item=run(public,route,session['sites'],deployment,phase)
            files={p.relative_to(EVIDENCE).as_posix():sha(p) for p in sorted(root.glob('*')) if p.is_file()}
            activate(checkpoint,dict(deployment=deployment,public=public,files=files,result=item))
            results[label]=item
    trial.OUT=parent
    idle(status(),deployment)
    if trial.SCOPED:
        from service_trial21 import PERMIT,catalogue,SHARED
        check(not PERMIT.exists(),'REVOKE_MISSING')
        after=command('after-revoke','list fault')
        build=json.loads(Path('/trial/build.json').read_bytes())
        if trial.ROLES or trial.INDEX_TRACE:
            initial=json.loads((EVIDENCE/'read-only.json').read_bytes())
            check(receipt_id(after)==deployment and after['sites']==initial['sites']
                  and all('permit' not in s and 'reason' in s for s in after['sites'].values()),
                  'TEXT_ORIGINAL_DISCOVERY')
        else:
            check(receipt_id(after)==deployment and set(after['sites'])==catalogue(build) and
              all(all(('SERVICE_SINGLE_SEQUENCE' if V41 and not trial.MULTI and name==SHARED else 'SERVICE_READ_ONLY')
                      in fact.get('reason','') for fact in item['discovery'].values())
                  for name,item in after['sites'].items()),'DEFAULT_READ_ONLY')
    activate(EVIDENCE/'completed.json',dict(items=results,qualification_granted=False,real_elf=False))


if __name__=='__main__':
    main()
