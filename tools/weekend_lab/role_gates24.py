"""Correlate dev1508 roles on one deployment. Never grants qualification."""
from collections import Counter
from pathlib import Path

from gates_admission21 import installed_evidence
from q4_compare19 import pack
from q4_preflight19 import check, read, sha
from review_admission21 import replay
from role_export24 import reviewed_groups
from role_join24 import join
from service_accept20 import ROOT, GATES, ROWS, deployed, documented_command, linux_checks, receipt
from service_plain_review20 import compare
from service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_BUILDS, ROLE_WHEEL, SWA_WHEEL, ALIAS_WHEEL, CACHE_WHEEL, JOINT_WHEEL, KEY_WHEEL, MLP_WHEEL, MOE_WHEEL, TAIL_WHEEL, REPLAY_WHEEL, GATE_WHEEL, VOCAB_WHEEL, ORDER_WHEEL, OUTPUT_WHEEL, SAMPLING_WHEEL, RANGE_WHEEL, RANGE_V41_WHEEL, RANGE_BUILDS, DESTINATION_WHEEL, MASS_WHEEL, load_targets


def verify_install(wheel=ROLE_WHEEL,*,pending=None):
    images=('q2','q3','v2','v3')
    version,folder={ROLE_WHEEL:('dev8','wheel24-a'),SWA_WHEEL:('dev9','wheel28-a'),
                    ALIAS_WHEEL:('dev11','wheel31-a'), CACHE_WHEEL:('dev12','wheel33-a'),
                    JOINT_WHEEL:('dev13','wheel36-a'), KEY_WHEEL:('dev15','wheel39-a'),
                    MLP_WHEEL:('dev18','wheel46-a'),MOE_WHEEL:('dev21','wheel50-a'),
                    TAIL_WHEEL:('dev23','wheel63-a'), REPLAY_WHEEL:('dev24','wheel65-a'),
                    REPLAY_OUTPUT_WHEEL:('dev31','artifact-dev31'), SAMPLING_WHEEL:('dev32','artifact-dev32'),
                    RANGE_WHEEL:('dev35','artifact-dev35'), RANGE_V41_WHEEL:('dev36','artifact-dev36'),
                    DESTINATION_WHEEL:('dev37','artifact-dev37'),
                    MASS_WHEEL:('dev38','artifact-dev38'),
                    OUTPUT_WHEEL:('dev29','artifact-dev29'),
                    ORDER_WHEEL:('dev28','artifact-dev28'),
                    VOCAB_WHEEL:('dev27','artifact-dev27'),
                    GATE_WHEEL:('dev25','wheel70-a')}[wheel]
    # A partial review can record evidence while the PC recovers the last
    # image. Never ignore an existing but invalid receipt or mark gate 2 green.
    if (pending is not None and wheel in (MLP_WHEEL,MOE_WHEEL)
            and not (ROOT/f'tp8-v3-{version}.json').exists()):
        pending.append(f'tp8-v3-{version}.json')
        images=images[:-1]
    names,usage=installed_evidence(wheel,version,Path('.codex-tmp')/folder,
                                   ROWS+Counter([6,18,22,30,30]+([15,14,40,7,7,13,41,3,12,19,23,24,39,26]+([28] if wheel==MASS_WHEEL else []) if wheel in (DESTINATION_WHEEL,MASS_WHEEL) else [15,14,40,7,7,13,41,3,12,19,23,24,39] if wheel in RANGE_BUILDS else [15,14,40,7,7,13,41,3,12,19,23,24] if wheel in (REPLAY_OUTPUT_WHEEL,SAMPLING_WHEEL) else [15,14,40,7,7,13,41,3,12,19,23] if wheel in OUTPUT_BUILDS else [15,14,40,7,7,13,41,3,12,19] if wheel==ORDER_WHEEL else [15,14,40,7,7,13,41,3,12] if wheel==VOCAB_WHEEL else [15,14,40,7,7,13,41,3] if wheel==GATE_WHEEL else [15,14,40,7,7,13,41] if wheel in (TAIL_WHEEL,REPLAY_WHEEL) else [15,14,40,7,7,13] if wheel==MOE_WHEEL else [15,14,40,7] if wheel==MLP_WHEEL else [15] if wheel==ALIAS_WHEEL else [15,14,40] if wheel in (CACHE_WHEEL,JOINT_WHEEL,KEY_WHEEL) else [])),images)
    for target in images:
        roles=read(ROOT/f'tp8-{target}-{version}.json')['roles']
        check(roles['public']=={k:v['source'] for k,v in names.items()} and not roles['bound']
              and roles['files'] and all(v['matched'] and len(v['sha256'])==64
                                         for v in roles['files'].values()),'STATIC_SCOPE')
    return names,usage


def expected_argv(usage,model,long_run):
    args=documented_command(usage,model,8)
    if long_run:
        check(model=='v41' and '各从 2048 改为 8192' in usage,'LONG_PROFILE')
        for key in ('--max-model-len','--max-num-batched-tokens'):
            pos=args.index(key)+1
            check(args[pos]=='2048','LONG_BASE')
            args[pos]='8192'
    return args


def matched_routes(model,run,names,proof):
    expected=Counter((p,k) for p in proof for k in ('dcat','cfe'))
    if 'norm.output_gain' in proof:
        expected[('norm.output_gain','reopen')]+=1
    check(Counter((x['public'],x['mode']) for x in run['validated'])==expected,'ROUTE_SET')
    for item in run['validated']:
        contract=names[item['public']]
        role=contract['profiles'][model]
        recipe=proof[item['public']]['recipe']
        check(item['passed'] and item['injection_result']=='verified' and item['native_serve'] and
              item['audit'] and item['recovered'] and not item['measured_native'] and not item['real_elf']
              and item['site']==recipe['scope'] and item['consumer']==role['role_reader']==recipe['consumer']
              and item['adapter']==role['version']==recipe['adapter_version']
              and item['semantic']==recipe['semantic_version'] and item['primitive']==recipe['mode']
              and contract['source']==recipe['name'] and item['row']==recipe['row']
              and item['command_and_result_sha256'] and not any(len(h)!=64 for h in
                    item['command_and_result_sha256'].values()),'EXECUTION')
        check(sorted(x['rank'] for x in item['ranks'])==sorted(x['rank'] for x in run['profiles'])
              and all(x['idle_audit'] and len(x['waves'])>=2 and all(
                w['matched'] and not w['failed'] and w['attempts']==w['consumed']>0
                for w in x['waves']) for x in item['ranks']),'CONSUMPTION')
    return len(expected)


def match_scope(tag,model,mode,names,usage,*,wheel=ROLE_WHEEL):
    run=receipt(tag)
    deployed(run,wheel)
    scope=replay(tag,model,artifact=wheel)
    check(scope==read(ROOT/(tag+'-scope.json')) and scope['profile']==dict(model=model,operation=mode)
          and not scope['unavailable'] and scope['reverted_to_read_only']
          and scope['route_count']==scope['verified_routes']>0 and not scope['measures_enabled']
          and set(scope['targets'])<={item['source'] for item in names.values()},'PERMIT_SCOPE')
    check(expected_argv(usage,model,mode in ('roles-long','roles-long-load'))==run['native_preflight']['launch'],'COMMAND_LINE')
    return run,scope


def load_checks(tag,model,names,usage,deployment,long_run=False,*,wheel=ROLE_WHEEL):
    mode='roles-long-load' if long_run else 'roles-load'
    run,scope=match_scope(tag,model,mode,names,usage,wheel=wheel)
    check(scope['group']['deployment_sha256']==deployment and
          set(scope['targets'])==set(load_targets(wheel,model)),'LOAD_DEPLOYMENT')
    out=[]
    for case in run['representatives']:
        check(case['passed'] and case['audit'] and case['duplicate']=='SERVICE_ALREADY_ACTIVE'
              and all(case['conditions'].values()) and len(case['restored'])==3 and all(
                  x['recovery_result']=='state_verified' for x in case['restored']),'LOAD_TEST')
        groups={}
        for count in (1,2,8):
            obs=case['workloads']['batch-'+str(count)]
            check(obs['concurrent'] and all(x['consumed']>0 and x['matched'] for x in obs['ranks']),
                  'PARALLEL_REQUESTS')
            groups[count]=[x['observed_max'] for x in obs['ranks']]
        out.append(dict(public=case['public'],peak_observed_per_rank=groups,cache=case['cache_proof'],
                        off_token_drift=sum(x['off_token_difference'] for x in case['restored'])))
    return dict(window=tag,archive=run['archive'],evidence=out)


def sampler_controls(tag,comparison):
    from service_review20 import read_archive
    from service_trial21 import sampling_checks
    import importlib.util
    source=Path(__file__).resolve().parents[1]/'service_validation'/'sampling_report.py'
    spec=importlib.util.spec_from_file_location('sampling_report',source)
    tool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    raw,hashes,proof=read_archive(Path('.codex-tmp/dcat-blue-1215-service-'+tag),keep_sampling=True)
    return tool.report(tag,raw,hashes,proof,receipt(tag),comparison,sampling_checks())


def baseline(tag,plain,model):
    facts=compare(plain,tag)
    check(facts==read(ROOT/(tag+'-control.json')) and facts['same_chat'] is not False
          and all(facts[k] for k in ('same_stream_text','same_stream_token_ids','cancelled',
                  'control_absent_before_install','socket_removed')),'BASELINE_CONTROL')
    equal={k:facts[k]['same_text'] and facts[k]['same_tokens']
           for k in ('warm','idle','mixed_long') if k in facts}
    base=dict(plain=plain,archive=facts['original'],exact=equal,verified=all(equal.values()))
    if receipt(tag)['build']['sha256']==SAMPLING_WHEEL:
        outputs=sampler_controls(tag,facts)
        check(outputs==read(ROOT/(tag+'-outputs.json')),'SAMPLING_CONTROL')
        base.update(outputs_sha256=sha(pack(outputs)),random_controls=outputs['random_controls'])
        base['verified']=base['verified'] and all(not r['outside'] for r in outputs['random_controls'])
        return base
    if model=='q4':
        from role_controls24 import review
        outputs=review(tag,plain)
        check(outputs==read(ROOT/(tag+'-outputs.json')) and outputs['comparison']==facts,'PAIR_REVIEW')
        alias=outputs['artifact']==ALIAS_WHEEL
        cache=outputs['artifact'] in (CACHE_WHEEL,KEY_WHEEL)
        mass=outputs['artifact']==MASS_WHEEL
        destination=outputs['artifact']==DESTINATION_WHEEL
        mlp=outputs['artifact']==MLP_WHEEL
        moe=outputs['artifact'] in (MOE_WHEEL,REPLAY_WHEEL)
        tail=outputs['artifact']==TAIL_WHEEL
        proxy=outputs['artifact'] in OUTPUT_BUILDS
        cancellation=outputs['artifact']==RANGE_WHEEL
        order=outputs['artifact']==ORDER_WHEEL
        vocab=outputs['artifact']==VOCAB_WHEEL
        gate=outputs['artifact']==GATE_WHEEL
        cohorts=('short',) if mass or destination or cancellation or proxy or order or vocab or gate or tail or alias or cache or mlp or moe else ('short','mixed')
        entry='first_key_mass' if mass else 'attention_residual' if destination else 'full_k_cancellation' if cancellation else 'output_inf' if proxy else 'reverse_bf16' if order else 'vocabulary_int8' if vocab else 'gate_precision' if gate else 'tail_column' if tail else 'expert_overflow' if moe else 'mlp_rows' if mlp else 'alias_lost_update' if alias else 'key_post_int4' if cache else 'norm_output'
        first,=[r['base'] for r in outputs['short']['queries']
                if r['base']['name'].endswith('/'+entry+'-dcat/base')]
        base['idle_within_control']=not first['outside']
        base['isolated_after_clean']={k:[r['restored']['name'] for r in outputs[k]['queries']
            if r['restored']['outside']] for k in cohorts}
        base['repeat_after_clean']={k:outputs[k]['repeated_unseen_after_clean'] for k in cohorts}
        base['outputs_sha256']=sha(pack(outputs))
    return base


def verify_tables(model,tag):
    results={}
    for key in ('q4','v41'):
        matrix=read(ROOT/(key+'-41.json'))
        groups=list(reviewed_groups(key))
        check([g for g,_ in groups]==matrix['roles24'] and
              [r['row'] for r in matrix['rows']]==list(range(1,42)),'MATRIX_DEPLOYMENT')
        for row in matrix['rows']:
            linked=[dict(r,deployment=g['deployment'],source=g['source']) for g,items in groups
                    for r in items if int(r['row'])==row['row']]
            check(linked==row['roles24'] and row['active_rule'] and row['work']
                  and not row['qualification_granted'],'MATRIX_BINDINGS')
        results[key]=sha((ROOT/(key+'-41.json')).read_bytes())
        if model==key:
            check(sum(g['formal']==tag for g,_ in groups)==1,'MISSING_REVIEW')
    return results


def reviewed_recovery(controls,pressure,joined):
    review=read(ROOT/'qt8-state-review.json')
    change=read(ROOT/'qt8-outputs.json')
    unusual=[r['restored']['raw_sha256'] for r in change['short']['queries'] if r['restored']['outside']]
    check(review['service']==joined['formal']=='qt8' and review['decision']=='state_verified'
          and not review['exact_tokens'] and not review['qualification_granted']
          and review['outputs_sha256']==controls['outputs_sha256']
          and review['pressure_archive']==pressure['archive']
          and review['measurement_archive']==joined['measurement_archive']
          and review['basis']=='PLAN v1.8 §5.2' and controls['idle_within_control']
          and controls['exact']['warm'] and not any(controls['repeat_after_clean'].values())
          and not controls['isolated_after_clean']['mixed'] and unusual==[review['isolated_response_sha256']]
          and all(not r['off_token_difference'] for r in receipt(joined['measured'])['validated'])
          and all(0 not in positions for key in ('observed','control')
                  for positions in change['mixed'][key]['changed_by_pair']),'STATE_DECISION')
    return review['basis']


def range_recovery(controls, window, measurement, joined, pressure, refs):
    """Scope a human state review to this one original, including isolated drift."""
    from service_trial21 import RANGE_WHEEL
    if not any(x['off_token_difference'] for run in (window,measurement)
               for x in run['validated']):
        return
    # A matching idle baseline alone says nothing about the post-clean result.
    controls['verified']=False
    controls['post_clean']='pending_review'
    tag=joined['formal']
    if not pressure or not (ROOT/(tag+'-state-review.json')).exists():
        return
    from moe_state63 import compare_windows
    import importlib.util
    src=Path(__file__).resolve().parents[1]/'service_validation'/'range_off.py'
    spec=importlib.util.spec_from_file_location('range_off',src)
    tool=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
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


def attention_sources(checker,wheel):
    table,version={DESTINATION_WHEEL:('destination-source37.json','dev37'),
                   MASS_WHEEL:('key-mass-source38.json','dev38')}[wheel]
    manifest=read(ROOT/table)
    check(manifest['build']==wheel and manifest['qualification_granted'] is False
          and set(manifest['stacks'])=={'q2','q3','v2','v3'},'DESTINATION_SOURCE_SCOPE')
    refs=[table]
    for key,stack in manifest['stacks'].items():
        name='tp8-'+key+'-'+version+'.json'
        pre=read(ROOT/name)
        check(stack['preflight']==name and stack['preflight_sha256']==sha((ROOT/name).read_bytes())
              and pre['wheel']==wheel and pre['image']==stack['image']
              and not any(pre[k] for k in ('devices_used','qualified','trial','loaded_model'))
              and not stack['actual_dispatch_proven'] and not stack['model_loaded'],'DESTINATION_STATIC')
        files=pre['roles']['files']
        pinned=dict(checker.Q_SOURCES if key.startswith('q') else checker.V_SOURCES)
        if key.startswith('q'):
            name_qsa='vllm_ascend.models.qwen4_exp.qsa'
            pinned[name_qsa]=files[name_qsa]['sha256']
        check(set(stack['dependencies'])==set(pinned),'DESTINATION_DEPENDENCIES')
        for source,digest in pinned.items():
            dep=stack['dependencies'][source]
            check(dep['sha256']==digest and dep['extracted'] is True and dep['matched_in_precheck']==(source in files),
                  'DESTINATION_SOURCE_HASH')
            if source in files:
                check(files[source]['matched'] and files[source]['sha256']==digest,'DESTINATION_PREFLIGHT_HASH')
            else:
                archive_only={DESTINATION_WHEEL:'vllm_ascend.ops.triton.qwen4_exp.hc',
                              MASS_WHEEL:'vllm_ascend.models.qwen4_exp.gbsa_union'}[wheel]
                check(source==archive_only and dep['extracted'],'ATTENTION_ARCHIVE_ONLY')
        refs.append(name)
    return refs


def summarize(model,tag,measure,plain,stress=None,long_run=False):
    wheel=read(ROOT/(tag+'-scope.json'))['artifact']
    version={ROLE_WHEEL:'dev8',SWA_WHEEL:'dev9',ALIAS_WHEEL:'dev11',CACHE_WHEEL:'dev12',JOINT_WHEEL:'dev13',KEY_WHEEL:'dev15',MLP_WHEEL:'dev18',MOE_WHEEL:'dev21',TAIL_WHEEL:'dev23',REPLAY_WHEEL:'dev24',GATE_WHEEL:'dev25',VOCAB_WHEEL:'dev27',ORDER_WHEEL:'dev28',OUTPUT_WHEEL:'dev29',SAMPLING_WHEEL:'dev32',REPLAY_OUTPUT_WHEEL:'dev31',RANGE_WHEEL:'dev35',RANGE_V41_WHEEL:'dev36',DESTINATION_WHEEL:'dev37',MASS_WHEEL:'dev38'}[wheel]
    pending=[]
    names,usage=verify_install(wheel,pending=pending)
    window,scope=match_scope(tag,model,'roles-long' if long_run else 'roles',names,usage,wheel=wheel)
    group=scope['group']['deployment_sha256']
    joined=join(tag,measure)
    check(joined==read(ROOT/(tag+'-join.json')) and joined['formal_archive']==window['archive']
          and joined['artifact']==wheel,'JOIN')
    variants=joined['variants']
    check({names[p]['source'] for p in variants}==set(scope['targets']),'CHECKPOINTS')
    expected=Counter([6] if long_run else [18,30,30,22]+([6] if model=='q4' else []))
    if wheel==SWA_WHEEL:
        check(model=='v41','SWA_MODEL')
        expected=Counter([6 if long_run else 22])
    if wheel==ALIAS_WHEEL:
        check(model=='q4' and not long_run,'ALIAS_MODEL')
        expected=Counter([15])
    if wheel==CACHE_WHEEL or (wheel==KEY_WHEEL and model=='q4'):
        check(model=='q4' and not long_run,'CACHE_MODEL')
        expected=Counter([14,40])
    if wheel==JOINT_WHEEL or (wheel==KEY_WHEEL and model=='v41'):
        check(model=='v41' and not long_run,'JOINT_MODEL')
        expected=Counter([14,15,40])
    if wheel==SAMPLING_WHEEL:
        check(not long_run and set(variants)=={'sampling.noise_bias'},'SAMPLING_SCOPE')
        expected=Counter([24])
    if wheel in OUTPUT_BUILDS:
        check(not long_run and set(variants)=={'projection.nonfinite'},'OUTPUT_SCOPE')
        expected=Counter([23])
    if wheel==MASS_WHEEL:
        check(not long_run and set(variants)=={'attention.denominator_proxy'},'KEY_MASS_SCOPE')
        expected=Counter([28])
    if wheel==DESTINATION_WHEEL:
        check(not long_run and set(variants)=={'attention.destination_misdirect'},'DESTINATION_SCOPE')
        expected=Counter([26])
    if wheel in RANGE_BUILDS:
        check(model==('v41' if wheel==RANGE_V41_WHEEL else 'q4') and not long_run and set(variants)=={'matmul.accumulation_range'},'RANGE_SCOPE')
        expected=Counter([39])
    if wheel==ORDER_WHEEL:
        check(not long_run and set(variants)=={'lm_head.accumulation_precision'},'ORDER_SCOPE')
        expected=Counter([19])
    if wheel==VOCAB_WHEEL:
        check(not long_run and set(variants)=={'lm_head.vocabulary_collapse'},'VOCAB_SCOPE')
        expected=Counter([12])
    if wheel==GATE_WHEEL:
        check(not long_run and set(variants)=={'activation.swiglu_precision'},'GATE_SCOPE')
        expected=Counter([3])
    if wheel==TAIL_WHEEL:
        check(not long_run and set(variants)=={'kv.tail_corruption'},'TAIL_SCOPE')
        expected=Counter([41])
    if wheel in (MOE_WHEEL,REPLAY_WHEEL):
        check(wheel!=REPLAY_WHEEL or model=='v41','REPLAY_SCOPE')
        check(not long_run and set(variants)=={'moe.expert_overflow','moe.router_round'},'MOE_SCOPE')
        expected=Counter([7,13])
    if wheel==MLP_WHEEL:
        check(not long_run,'MLP_MODEL')
        expected=Counter([7])
    check(Counter(v['recipe']['row'] for v in variants.values())==expected,'PLANNED_ROWS')
    count=matched_routes(model,window,names,variants)
    linux=linux_checks(tag,window)
    tables=verify_tables(model,tag)
    controls=baseline(tag,plain,model)
    pressure=load_checks(stress,model,names,usage,group,long_run,wheel=wheel) if stress else None
    refs=[tag+'-scope.json',tag+'-review.json',tag+'-join.json',measure+'-review.json',
          measure+'-scope.json',tag+'-control.json',plain+'-review.json',
          'install-dev8.json','build-dev8.json','catalogue-dev8.json','native-dev8.md',
          'cpu-dev8.json','cpu-dev8-groups.json','role-decisions24.tsv','active-criteria24.tsv']
    refs.extend('tp8-'+k+'-dev8.json' for k in ('q2','q3','v2','v3'))
    refs=[f.replace('-dev8.',f'-{version}.').replace('-dev8-groups.',f'-{version}-groups.') for f in refs]
    if stress:
        refs.extend([stress+'-scope.json',stress+'-review.json'])
    if model=='v41':
        if wheel==ROLE_WHEEL:
            refs.append('swa-pool24.json')
        elif any('comparison' in r for r in variants.values()):
            refs.append(tag+'-pool.json' if wheel==TAIL_WHEEL else 'swa-pool43.json' if wheel==KEY_WHEEL else 'swa-pool28.json')
    if model=='q4':
        refs.extend([tag+'-outputs.json',tag+'-logits.json'])
    status=dict.fromkeys(GATES,'verified')
    status[GATES[-1]]='pending_control_review'
    if pending:
        status[GATES[1]]='pending_v41_a3_install'
        check(all(f in refs for f in pending),'INSTALLATION_PENDING')
        refs=[f for f in refs if f not in pending]
        controls['pending_installation']=pending
    if wheel in (MLP_WHEEL,MOE_WHEEL,REPLAY_WHEEL,GATE_WHEEL,VOCAB_WHEEL,ORDER_WHEEL,OUTPUT_WHEEL,SAMPLING_WHEEL,REPLAY_OUTPUT_WHEEL,DESTINATION_WHEEL,MASS_WHEEL,*RANGE_BUILDS):
        if wheel==REPLAY_WHEEL:
            refs.extend(['moe-replay64.json','moe-replay65.tsv','health-check65.json'])
        if wheel==SAMPLING_WHEEL:
            sample=variants['sampling.noise_bias']
            routes=[*sample['routes'].values(),sample['measurement']]
            check(len(routes)==3 and all(v['sampling']['verified'] and v['sampling']['changed']>0
                  and v['sampling']['eligible']==28 and not v['sampling']['greedy'] for v in routes),
                  'SAMPLER_SELECTIONS')
            from score_archive62 import report as score_report
            scores = score_report(measure)
            check(scores==read(ROOT/(measure+'-scores.json')) and
                  scores['archive']==joined['measurement_archive'] and
                  scores['wheel']==wheel and len(scores['results'])==1 and
                  scores['results'][0]['public']=='sampling.noise_bias' and
                  not scores['qualification_granted'], 'SAMPLER_SCORE_LINK')
            refs.extend(['sampling-decisions.tsv',measure+'-scores.json'])
            if model=='v41':
                refs.append(tag+'-outputs.json')
        elif wheel in OUTPUT_BUILDS:
            from service_trial21 import output_checks
            import importlib.util
            spec=importlib.util.spec_from_file_location('output_report', Path(__file__).resolve().parents[1]/'service_validation'/'output_report.py')
            validator=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(validator)
            validator.review(joined,output_checks())
            refs.append('nonfinite-decisions.tsv')
            if wheel == REPLAY_OUTPUT_WHEEL:
                check(model == 'v41' and not long_run, 'OUTPUT_REPLAY_DEPLOYMENT')
                file = Path(__file__).resolve().parents[1]/'service_validation'/'replay_projection.py'
                spec = importlib.util.spec_from_file_location('projection_replay', file)
                replay = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(replay)
                cases = [(tag, 'roles'), (measure, 'roles-measure')]
                if pressure:
                    cases.append((stress, 'roles-load'))
                for run, mode in cases:
                    archive = Path('.codex-tmp/dcat-blue-1215-service-'+run)/'evidence.tar.gz'
                    source = run+'-origins.json'
                    report = replay.verify(archive,receipt(run),mode)
                    check(report['wheel']==wheel and report==read(ROOT/source),'OUTPUT_REPLAY_CHAIN')
                    refs.append(source)
        elif wheel==MASS_WHEEL:
            from service_trial21 import mass_checks
            checker=mass_checks()
            sample=variants[checker.PUBLIC]
            checker.cross_samples(sample['samples'])
            for run in [*sample['routes'].values(),sample['measurement']]:
                replay=run['key_mass']
                check(replay['verified'] and not replay['kernel_modified'] and not replay['cache_written']
                      and set(replay['by_rank'])=={'0','1'}
                      and all(0<r['hits']==r['consumed'] for r in replay['by_rank'].values()),
                      'KEY_MASS_CLOSURE')
            refs.extend(attention_sources(checker,wheel))
            refs.append('key-mass-decisions.tsv')
        elif wheel==DESTINATION_WHEEL:
            from service_trial21 import destination_checks
            checker=destination_checks()
            sample=variants[checker.PUBLIC]
            checker.cross_samples(sample['samples'])
            for run in [*sample['routes'].values(),sample['measurement']]:
                destination=run['destination']
                check(destination['verified'] and not destination['original_written'] and
                      not destination['producer_pointer_changed'] and set(destination['by_rank'])=={'0','1'}
                      and all(0<r['hits']<=r['consumed'] for r in destination['by_rank'].values()),
                      'DESTINATION_CLOSURE')
            refs.extend(attention_sources(checker,wheel))
            refs.append('destination-decisions.tsv')
        elif wheel in RANGE_BUILDS:
            from service_trial21 import range_checks
            check(range_checks(wheel==RANGE_V41_WHEEL).report(joined)==read(ROOT/(tag+'-range.json')),'RANGE_REPLAY')
            refs.extend(['range-decisions.tsv',tag+'-range.json'])
        elif wheel==ORDER_WHEEL:
            from service_trial21 import reduction_checks
            checker=reduction_checks()
            contrast=checker.report(joined)
            check(contrast==read(ROOT/(tag+'-reduction.json')) and
                  (ROOT/(tag+'-reduction.md')).read_bytes()==checker.markdown(contrast).encode(),
                  'ORDER_COMPARISON_REPLAY')
            refs.extend(['reduction-decisions.tsv',tag+'-reduction.json',tag+'-reduction.md'])
        elif wheel==VOCAB_WHEEL:
            refs.extend(['vocabulary-source75.json','vocabulary-decisions75.tsv'])
        elif wheel==GATE_WHEEL:
            refs.append('gate-decisions69.tsv')
        else:
            refs.append('mlp-decisions56.tsv' if wheel==MLP_WHEEL else 'moe-decisions57.tsv')
        for name in (tag,measure,stress):
            if not name:
                continue
            f=name+'-decode-mapped.json'
            mapped=read(ROOT/f)
            check(mapped['image']==scope['group']['deployment']['image'] and
                  mapped['wheel']==wheel and mapped['level']=='S2' and
                  not mapped['qualification_granted'] and not mapped['actual_operator_execution'] and
                  sorted(m['rank'] for m in mapped['ranks'])==scope['group']['ranks'] and
                  all(m['libraries'] and all(path==mapped['libraries'][path]['path'] and
                      len(mapped['libraries'][path]['sha256'])==64 for path in m['libraries'])
                      for m in mapped['ranks']),'MAPPED_LIBRARY_IDENTITY')
            refs.append(f)
        if model=='q4':
            from role_logits24 import report
            check(report(tag)==read(ROOT/(tag+'-logits.json')),'LOGIT_IDENTITY')
            if tag=='qs32' and pressure and (ROOT/(tag+'-state-review.json')).exists():
                import importlib.util
                src=Path(__file__).resolve().parents[1]/'service_validation'/'seeded_review.py'
                spec=importlib.util.spec_from_file_location('seeded_review',src)
                compare_seed=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(compare_seed)
                contrast=compare_seed.compare('.codex-tmp',ROOT,'qsplain32',tag,measure)
                review=read(ROOT/(tag+'-state-review.json'))
                check(contrast==read(ROOT/(tag+'-seed-contrast.json'))
                      and review['contrast_sha256']==sha(pack(contrast))
                      and review['service']==tag and review['basis']=='PLAN v1.8 §5.2'
                      and review['outputs_sha256']==controls['outputs_sha256']
                      and review['decision']=='state_verified' and review['finding']
                      and review['archives']==contrast['archives']
                      and review['support']==compare_seed.corroborate(contrast)
                      and not review['qualification_granted'] and not review['exact_tokens']
                      and all(controls['exact'].values()) and not report(tag)['nonfinite_tensors']
                      and review['pressure_archive']==pressure['archive']
                      and not any(r['off_token_drift'] for r in pressure['evidence'])
                      and {r['entry']:r['outside'] for r in controls['random_controls']}==
                          {'dcat':[],'cfe':[0]},'SAMPLER_STATE_REVIEW')
                refs.extend([tag+'-seed-contrast.json',tag+'-state-review.json','qsplain32-review.json'])
                controls['state_review']=review['finding']
            if wheel in (GATE_WHEEL,VOCAB_WHEEL,ORDER_WHEEL,OUTPUT_WHEEL,REPLAY_OUTPUT_WHEEL) and pressure and (ROOT/(tag+'-state-review.json')).exists():
                from moe_state63 import compare_windows
                contrast=read(ROOT/(tag+'-off-contrast.json'))
                review=read(ROOT/(tag+'-state-review.json'))
                check(contrast==compare_windows(tag,measure,wheel,persistent=wheel==VOCAB_WHEEL,
                                                vocabulary=wheel==VOCAB_WHEEL)
                      and review['contrast']==sha(pack(contrast))
                      and review['service']==tag and review['basis']=='PLAN v1.8 §5.2'
                      and review['decision']=='state_verified' and review['finding']
                      and review['exact_tokens']==contrast['exact'] and not review['qualification_granted']
                      and review['outputs_sha256']==controls['outputs_sha256']
                      and review['pressure_archive']==pressure['archive']
                      and review['formal_archive']==joined['formal_archive']
                      and review['measurement_archive']==joined['measurement_archive']
                      and controls['idle_within_control'] and controls['exact']['warm']
                      and not any(controls['repeat_after_clean'].values())
                      and not any(controls['isolated_after_clean'].values())
                      and all(i['restored_control_count'] for c in contrast['cases'] for i in c['observations'])
                      and not any(p['off_token_drift'] for p in pressure['evidence']),
                      'GATE_STATE_REVIEW')
                refs.extend([tag+'-off-contrast.json',tag+'-state-review.json'])
                controls['state_review']=review['finding']
            if tag=='qr21b' and pressure:
                from moe_state63 import analyze
                contrast=read(ROOT/'qr21b-off-contrast.json')
                review=read(ROOT/'qr21b-state-review.json')
                check(controls['idle_within_control'] and controls['exact']['warm']
                      and not any(controls['repeat_after_clean'].values())
                      and not any(controls['isolated_after_clean'].values())
                      and contrast==analyze() and review['contrast']==sha(pack(contrast))
                      and review['outputs_sha256']==controls['outputs_sha256']
                      and review['service']==tag and review['basis']=='PLAN v1.8 §5.2'
                      and review['decision']=='state_verified' and not review['exact_tokens']
                      and not review['qualification_granted'] and review['remaining']
                      and review['pressure_archive']==pressure['archive']
                      and review['formal_archive']==joined['formal_archive']
                      and review['measurement_archive']==joined['measurement_archive']
                      and all(not x['changed'] for x in contrast['cases'] if x['tag']==measure)
                      and not any(p['off_token_drift'] for p in pressure['evidence']),
                      'ROUTING_STATE_REVIEW')
                refs.extend(['qr21b-off-contrast.json','qr21b-state-review.json'])
                controls['state_review']=review['finding']
            if tag=='qm18' and pressure:
                check(controls['idle_within_control'] and controls['exact']['warm']
                      and not any(controls['repeat_after_clean'].values())
                      and not any(controls['isolated_after_clean'].values())
                      and not any(r['off_token_difference'] for r in receipt(measure)['validated'])
                      and {r['mode']:r['off_token_difference'] for r in window['validated']}=={'dcat':True,'cfe':False},
                      'QM18_OFF_CONTROLS')
                controls['state_review']='PLAN v1.8 §5.2 qm18，首次恢复与首条不等，两次清理均在相同输入无插件对照范围内。'
    if wheel==ALIAS_WHEEL:
        from alias_review29 import verify_decoded
        from role_logits24 import report
        from service_review20 import read_archive
        import json
        raw,_,proof=read_archive(Path('.codex-tmp/dcat-blue-1215-service-'+tag))
        identity=json.loads(raw['device/initial.json'])['identity']
        trace=report(tag)
        check(proof['archive']==joined['formal_archive'] and trace==read(ROOT/(tag+'-logits.json'))
              and controls['idle_within_control'] and not any(controls['repeat_after_clean'].values())
              and not any(controls['isolated_after_clean'].values()),'ALIAS_CONTROL')
        mapped=tag+'-decode-mapped.json'
        controls['alias']=verify_decoded(joined,identity,read(ROOT/mapped),trace)
        refs.extend([mapped,'alias-decisions29.tsv'])
    if wheel in (KEY_WHEEL,TAIL_WHEEL):
        from service_review20 import read_archive
        import json
        identities=[]
        maps=[]
        for rev,archive in [(tag,joined['formal_archive']),(measure,joined['measurement_archive'])]:
            raw,_,proof=read_archive(Path('.codex-tmp/dcat-blue-1215-service-'+rev))
            check(proof['archive']==archive and proof['build']['sha256']==wheel,'CACHE_ARCHIVE')
            identities.append(json.loads(raw['device/initial.json'])['identity'])
            del raw
            mapped=rev+'-decode-mapped.json'
            refs.append(mapped)
            maps.append(read(ROOT/mapped))
        if wheel==TAIL_WHEEL:
            refs.extend(['tail-decisions63.tsv','tail-identity63.md'])
        else:
            refs.extend(['cache-decisions39.tsv','cache-identity39.md'])
        if model=='q4':
            from cache_review34 import verify_decoded
            from role_logits24 import report
            trace=report(tag)
            check(trace==read(ROOT/(tag+'-logits.json')),'CACHE_TRACE')
            controls['cache']=verify_decoded(joined,identities,maps,trace)
        else:
            from joint_review36 import verify_decoded
            controls['cache']=verify_decoded(joined,identities,maps)
    if tag=='qk15' and pressure and (ROOT/'qk15-state-review.json').exists():
        from cache_state40 import reviewed_state
        controls['state_review']=reviewed_state(controls,pressure,joined)
        refs.extend(['qk15-state-review.json','qk15-prewarm.json',stress+'-decode-mapped.json'])
    if tag=='qt8' and pressure:
        controls['state_review']=reviewed_recovery(controls,pressure,joined)
        refs.append(tag+'-state-review.json')
    if wheel==MASS_WHEEL and any(x['off_token_difference'] for run in (window,receipt(measure))
                                 for x in run['validated']):
        controls.update(verified=False,post_clean='pending_review',exact_recovery=False)
    if wheel==DESTINATION_WHEEL and any(x['off_token_difference'] for run in (window,receipt(measure))
                                        for x in run['validated']):
        controls.update(verified=False,post_clean='pending_review',exact_recovery=False)
        if (model,tag,measure)==('q4','qd37','qde37') and pressure and (ROOT/'qd37-state-review.json').exists():
            contrast=checker.off_control(tag,measure,wheel)
            check(contrast==read(ROOT/'qd37-off-contrast.json'),'DESTINATION_STATE_MISMATCH')
            controls['state_review']=checker.review_control(contrast,read(ROOT/'qd37-state-review.json'),
                                                             pressure,joined,controls,sha(pack(contrast)))
            controls['post_clean']='state_verified'
            refs.extend(['qd37-off-contrast.json','qd37-state-review.json','plainq4-review.json','qtplain8-review.json'])
    if wheel in RANGE_BUILDS:
        range_recovery(controls,window,receipt(measure),joined,pressure,refs)
    if (controls['verified'] or controls.get('state_review')) and pressure and not any(
            r['off_token_drift'] for r in pressure['evidence']):
        status[GATES[-1]]='verified'
    return dict(model=model,artifact=wheel,formal=tag,measured=measure,formal_archive=window['archive'],
                measured_archive=joined['measurement_archive'],installation=joined['install'],deployment=group,
                profiles=window['profiles'],native_linux=linux,tables=tables,
                variants=sorted(variants),rows=sorted(expected),checkpoints=count,
                off_token_differences=sum(x['off_token_difference'] for x in window['validated']),
                control=controls,load=pressure,gates=status,passed=sum(v=='verified' for v in status.values()),
                sources={k:sha((ROOT/k).read_bytes()) for k in refs},scope={ROLE_WHEEL:'blue_dev1508_isolated_tp2',
                SWA_WHEEL:'blue_dev1509_rotary_tp2',ALIAS_WHEEL:'blue_dev1511_gdn_tp2',
    CACHE_WHEEL:'blue_dev1601_qsa_cache_tp2',JOINT_WHEEL:'blue_dev1602_swa_cache_tp2_ep2',
    TAIL_WHEEL:('blue_dev1612_q4_tail_tp2' if model=='q4' else 'blue_dev1612_v41_joint_tail_tp2_ep2'),
    SAMPLING_WHEEL:('blue_dev1703_q4_counter_tp2' if model=='q4' else 'blue_dev1703_v41_noise_tp2_ep2'),
    MASS_WHEEL:('blue_dev1709_q4_key_mass_tp2' if model=='q4' else 'blue_dev1709_v41_key_mass_tp2_ep2'),
    DESTINATION_WHEEL:('blue_dev1708_q4_residual_tp2' if model=='q4' else 'blue_dev1708_v41_residual_tp2_ep2'),
    RANGE_WHEEL:'blue_dev1706_q4_range_tp2',
    RANGE_V41_WHEEL:'blue_dev1707_v41_range_tp2_ep2',
    REPLAY_OUTPUT_WHEEL:'blue_dev1702_v41_output_tp2_ep2',
    OUTPUT_WHEEL:('blue_dev1618_q4_output_tp2' if model=='q4' else 'blue_dev1618_v41_output_tp2_ep2'),
    ORDER_WHEEL:('blue_dev1617_q4_order_tp2' if model=='q4' else 'blue_dev1617_v41_order_tp2_ep2'),
    VOCAB_WHEEL:('blue_dev1616_q4_vocab_tp2' if model=='q4' else 'blue_dev1616_v41_vocab_tp2_ep2'),
    GATE_WHEEL:('blue_dev1614_q4_gate_tp2' if model=='q4' else 'blue_dev1614_v41_gate_tp2_ep2'),
    REPLAY_WHEEL:'blue_dev1613_v41_moe_replay_tp2_ep2',
    MOE_WHEEL:('blue_dev1610_q4_moe_tp2' if model=='q4' else 'blue_dev1610_v41_moe_tp2_ep2'),
    MLP_WHEEL:('blue_dev1607_q4_mlp_tp2' if model=='q4' else 'blue_dev1607_v41_mlp_tp2_ep2'),
    KEY_WHEEL:('blue_dev1604_qsa_cache_tp2' if model=='q4' else 'blue_dev1604_swa_cache_tp2_ep2')}[wheel],
                qualification_granted=False,field_validated=False,real_elf=False,release_authorized=False)

def reports():
    """Refresh only adjudicated pairs. Unfinished load trials remain pending."""
    items=[]
    for model,formal,measure,plain,pressure,long_run in [
            ('q4','qt8','qte8','qtplain8','qtl8',False),
            ('v41','vt8','vte8','plainvm7','vtl8',False),
            ('v41','vl8','vle8','plainvl8','vlt8',True),
            ('v41','vt9','vte9','plainvm7','vtl9',False),
            ('v41','vl9','vle9','plainvl8','vlt9',True),
            ('q4','qg11b','qge11b','qtplain8','qgl11b',False),
            ('q4','qk15','qke15','qtplain8','qkl15',False),
            ('v41','vk15','vke15','plainvm7','vkl15',False),
            ('q4','qm18','qme18','qtplain8','qml18',False),
            ('v41','vm18','vme18','plainvm7','vml18',False),
            ('q4','qr21b','qre21d','qtplain8','qrl21',False),
            ('v41','vr21','vre21','plainvm7','vrl21',False),
            ('v41','vr24','vre24','plainvm7','vrl24',False),
            ('q4','qt41','qte41','qtplain8','qtl41',False),
            ('v41','vt41','vte41','plainvm7','vtl41',False),
            ('q4','qs25','qse25','qtplain8','qsl25',False),
            ('v41','vs25','vse25','plainvm7','vsl25',False),
            ('q4','qh27','qhe27','qtplain8','qhl27',False),
            ('v41','vh27','vhe27','plainvm7','vhl27',False),
            ('q4','qo28','qoe28','qtplain8','qol28',False),
            ('v41','vo28','voe28','plainvm7','vol28',False),
            ('q4','qn29b','qne29b','qtplain8','qnl29b',False),
            ('v41','vn29','vne29c','plainvm7','vnl29b',False),
            ('v41','vn31','vne31','plainvm7','vnl31',False),
            ('q4','qs32','qse32','qtplain8','qsl32',False),
            ('v41','vs32','vse32','plainvm7','vsl32',False),
            ('q4','qx35','qxe35','qtplain8','qxl35',False),
            ('v41','vx36','vxe36','plainvm7','vxl36',False),
            ('q4','qd37','qde37','qtplain8','qdl37',False),
            ('v41','vd37','vde37','plainvm7','vdl37',False),
            ('q4','qb38','qbe38','qtplain8','qbl38',False),
            ('v41','vb38','vbe38','plainvm7','vbl38',False)]:
        if not (ROOT/(formal+'-join.json')).exists():
            continue
        controlled=(ROOT/(pressure+'-scope.json')).exists()
        row=summarize(model,formal,measure,plain,pressure if controlled else None,long_run)
        name=formal+'-gates.json'
        payload=pack(row)
        (ROOT/name).write_bytes(payload)
        items.append(dict(model=model,formal=formal,deployment=row['deployment'],artifact=row['artifact'],
                          rows=row['rows'],variants=row['variants'],checkpoints=row['checkpoints'],
                          source=name,sha256=sha(payload),gates=row['gates'],passed=row['passed'],
                          qualification_granted=False,real_elf=False))
        print(formal,row['passed'],row['checkpoints'])
    return items
