"""Verify load increments and the boundary of the first historical failure."""
from .recovery import check, check_clean, check_output, validate_wave


def boundary(op, action, *, prefix=True):
    facts=op['evidence']
    check(facts['stamp']['action']==action and facts['applied']['proof']['resume_allowed']
          and facts['applied']['proof']['prefix_reset_verified'] is prefix,'TRANSITION')
    if not prefix:
        check(facts['applied']['engine'].get('prefix_reset') is None,'UNEXPECTED_RESET')
    for stage in ('drained','applied'):
        x=facts[stage]['engine']
        check(x['mode']=='wait' and all(x[k] for k in ('paused','admission_closed','exclusive_control',
                'pause_acquired','wait_complete')) and not any(x[k] for k in ('requests','has_work',
                'active_sequences','async_results','batch_queue')),'DRAIN')
    return dict(inflight=facts['started_inflight'],wait=facts['ingress_wait'],duration=op['elapsed_seconds'])


def cache_proof(runs,previous):
    """The first idle cycle is cold. Later cases may inherit precisely that clean idle workload."""
    def cold(items):
        return items[0]['cached']==items[2]['cached']==0 and (items[1]['cached'] or 0)>0
    check(len(runs)==3 and all(len(stage)==3 and all(type(x['cached']) is int and x['cached']>=0
          for x in stage) for stage in runs),'PREFIX_COUNTERS')
    base,active,restored=runs
    own=cold(base)
    inherited=[]
    if not own and previous:
        before=previous['restored']
        check(cold(before) and before[-1]['ended']<=base[0]['started'],'CLEAN_SEQUENCE')
        for i,(prev,now) in enumerate(zip(before,base)):
            check(prev['prompts']==now['prompts'] and prev['tokens']==now['tokens']
                  and prev['text']==now['text'],'CLEAN_PREFIX_REFERENCE')
            if i in (0,2) and now['cached']:
                check(now['cached']==before[1]['cached'],'WARM_PREFIX_COUNT')
                inherited.append(i)
    return dict(cold_baseline=own,previous_clean=previous['name'] if inherited else None,
                warm_idle_indices=inherited,active_reset=cold(active),restored_reset=cold(restored),
                baseline_checked=own or (bool(inherited) and (base[1]['cached'] or 0)>0))


def verify_disabled(runs, identity):
    # Never accept absent cache counters as proof of a successful invalidation.
    check(len(identity)==2 and {w['rank'] for w in identity}=={0,1} and
          all(w['profile']=='v41-tp2-ep2' and w['capacity']==8 and w['tp']==w['ep']==[0,1]
              and w['async_scheduling'] is False and w['prefix'] is False for w in identity),'MICRO_CONFIG')
    check(len(runs)==3 and all(len(sequence)==3 and
          all(s['cached'] is None or type(s['cached']) is int and s['cached']==0 for s in sequence)
          for sequence in runs),'UNEXPECTED_PREFIX_HIT')
    return dict(enabled=False, hit_tested=False, invalidation_tested=False, mode='disabled_control')


def check_role_reader(recipe, report, name, micro):
    # dev1508 QSA reports fused_steps. DSA and SWA have separate reader contracts.
    expected = ({'norm':'dsa_v41_forward','rotary':'npu_sparse_flash_mla'} if micro else
                {'norm':'rotary_emb.forward','rotary':'_forward_prepared'})
    role = recipe['role']
    if role in ('expert_capacity','expert_routing'):
        expected[role]='npu_moe_token_unpermute'
        check((role,recipe['mode'],recipe['gain']) in (
            ('expert_capacity','expert_overflow',1),('expert_routing','router_round',3)),
            'LOAD_EXPERT_ROLE')
    if role=='sampler':
        if __package__ == 'replay':
            from service_trial21 import sampling_checks
        else:
            from ..service_trial21 import sampling_checks
        checker=sampling_checks()
        check(checker.recipe_check(recipe)==micro and name==recipe['name'],'LOAD_SAMPLER_ROUTE')
        checker.report(report,micro)
        return
    if role=='projection_output':
        if __package__ == 'replay':
            from service_trial21 import output_checks
        else:
            from ..service_trial21 import output_checks
        reviewer=output_checks()
        check(reviewer.recipe_check(recipe)==micro,'OUTPUT_MODEL')
        expected[role]=reviewer.SHARED if micro else reviewer.HEAD
    if role=='matmul_inputs':
        if __package__ == 'replay':
            from service_trial21 import range_checks
        else:
            from ..service_trial21 import range_checks
        reviewer=range_checks(micro)
        reviewer.recipe_check(recipe)
        expected[role]=reviewer.READER
    if role=='head_reduction':
        if __package__ == 'replay':
            from service_trial21 import reduction_checks
        else:
            from ..service_trial21 import reduction_checks
        reviewer=reduction_checks()
        reviewer.recipe_check(recipe)
        expected[role]=reviewer.READER
    if role=='vocabulary':
        if __package__ == 'replay':
            from vocabulary_trial75 import recipe_check, READER
        else:
            from ..vocabulary_trial75 import recipe_check, READER
        recipe_check(recipe)
        expected[role]=READER
    if role=='shared_gate':
        expected[role]='npu_dequant_swiglu_quant' if micro else 'npu_swiglu'
        check(recipe['mode']=='gate_precision' and recipe['gain']==1,'LOAD_GATE_CONTRACT')
        check(recipe['name']==name and report['role']==role
              and report['reader']==recipe['consumer']==expected[role]
              and report['readers']==report['gate']['parts']
              and 'fused_steps' not in report, 'LOAD_GATE_READER')
        return
    if role in ('residual_destination','attention_key_mass'):
        if __package__ == 'replay':
            from service_trial21 import attention_checks
        else:
            from ..service_trial21 import attention_checks
        reviewer=attention_checks(role)
        check(reviewer.recipe_check(recipe)==micro, 'DESTINATION_MODEL')
        reviewer.totals(report,micro)
        expected[role]=reviewer.V_READER if micro else reviewer.Q_READER
    if role == 'mlp_output':
        expected[role] = 'npu_hc_post' if micro else 'attn_hyper_connection'
        check(recipe['mode']=='mlp_rows' and recipe['gain']==2,'LOAD_MLP_CONTRACT')
    check(role in expected and recipe['name']==name and role==report['role']
          and recipe['consumer']==report['reader']==expected[role]
          and report['readers']==sum(int(k.split('-')[0])*n for k,n in report['batches'].items())>0,
          'LOAD_ROLE_READER')
    if micro or role in ('projection_output','head_reduction','matmul_inputs','vocabulary','residual_destination','attention_key_mass','mlp_output','expert_capacity','expert_routing'):
        check('fused_steps' not in report, 'LOAD_UNEXPECTED_FUSION_FIELD')
    else:
        check(type(report.get('fused_steps')) is int and report['fused_steps']==0, 'LOAD_QSA_DISPATCH')


def terminal_band(closed, prior):
    """Account for the in-flight generation after the final query, up to detach."""
    from .recovery import checked_band
    check(sorted(r['rank'] for r in closed)==sorted(prior),'SWA_FINAL_GROUP')
    proof={}
    for row in closed:
        rank=row['rank']
        before=checked_band(prior[rank])
        after=checked_band(row['final'])
        check(after['checked']>before['checked'] and
              after['expired_aliases']>=before['expired_aliases'] and
              (before['sample'] is None or before['sample']==after['sample']),
              'SWA_FINAL_SEQUENCE')
        proof[str(rank)]=after
    return proof


def load_family(members):
    families={'q4-tp2':'q4','v41-tp2-ep2':'v41'}
    profiles={r['profile'] for r in members}
    check(len(profiles)==1 and profiles<=families.keys(),'LOAD_PROFILE')
    return families[profiles.pop()]


def review_load(read,hashes,info,*,completed_case=None):
    """Retain independently checked cases for diagnosis without certifying a failed window."""
    session=read('identity')['id']
    image=info['device']['image']
    summaries=[]
    previous=None
    if __package__ == 'replay':
        from service_trial21 import load_targets, ROLE_BUILDS, SWA_WHEEL, ALIAS_WHEEL, CACHE_WHEEL, JOINT_WHEEL, KEY_WHEEL, TAIL_WHEEL
    else:
        from ..service_trial21 import load_targets, ROLE_BUILDS, SWA_WHEEL, ALIAS_WHEEL, CACHE_WHEEL, JOINT_WHEEL, KEY_WHEEL, TAIL_WHEEL
    artifact=info.get('build',{}).get('sha256')
    role_load=artifact in ROLE_BUILDS
    family=None
    if role_load:
        family=load_family(read('initial')['identity'])
    ROLE_STRESS=load_targets(artifact,family)
    cache_case=artifact==CACHE_WHEEL or (artifact in (KEY_WHEEL,TAIL_WHEEL) and family=='q4')
    joint_case=artifact==JOINT_WHEEL or (artifact in (KEY_WHEEL,TAIL_WHEEL) and family=='v41')
    cases=len(ROLE_STRESS) if role_load else 3
    if role_load:
        check({p for p in hashes if p.startswith('device/load-') and p.endswith('.json') and p.count('/')==1}
              =={f'device/load-{i}.json' for i in range(cases)},'LOAD_ROLE_RECEIPTS')
    for i in range(cases):
        rec=read('load-'+str(i))
        check(session==rec['deployment'] and all(hashes['device/'+p]==h for p,h in rec['files'].items()),'LOAD_FILES')
        root,={v.rsplit('/',1)[0]+'/' for v in rec['files']}
        def get(name):
            check(root+name+'.json' in rec['files'],'UNTRACKED')
            return read(root+name)
        name=rec['public']
        vocab=name=='lm_head.vocabulary_collapse'
        persistent=vocab or name=='weight.scale_corruption'
        def writes_on(rank):
            return int(persistent and (not vocab or rank==0))
        shared=name=='quant.batch_scale_crowding'
        def command(k,verb,rc=0):
            check(get(k+'-command')==dict(argv=['dcat',verb],exit=rc) and get(k)['exit_code']==rc,'COMMAND:'+k)
            return get(k)
        show=command('show','show '+name)
        opened=command('open','inject '+name)
        key=opened['active_key']
        duplicate=command('duplicate','inject '+name,4)
        closed=command('close','clean '+name)
        end=command('idle','query')
        check(key['key'][0]==end['service']==show['service'] and
              show['identity']==end['identity'] and closed['evidence']['stamp']['owner']==key['owner']
              and closed['evidence']['stamp']['generation']==key['key'][2],'OWNER')
        check(duplicate.get('code')=='SERVICE_ALREADY_ACTIVE','DUPLICATE')
        check_clean(closed,end,persistent,vocabulary=vocab)
        micro=all(p['profile']=='v41-tp2-ep2' for p in end['identity'])
        check(end['identity'] and all(p['prefix'] is (not micro) for p in end['identity']),'LOAD_CACHE')
        if joint_case or cache_case:
            from .waves import cache_boundary
            for change in (opened,closed):
                cache_boundary(change,not micro,[r['rank'] for r in end['identity']])
        switches=[boundary(opened,'enable',prefix=not micro),boundary(closed,'disable',prefix=not micro)]
        cache=[]
        runs=[[],[],[]]
        after=[]
        for j in range(3):
            samples=[get(phase+'-'+str(j)) for phase in ('base','active','restored')]
            check(samples[0]['prompts']==samples[1]['prompts']==samples[2]['prompts'],'PREFIX_SAMPLE')
            cache.append([x['cached'] for x in samples])
            for items,x in zip(runs,samples):
                items.append(x)
            after.append(check_output(samples[0],samples[2],end['identity'],image,development=True))
        proof=verify_disabled(runs,end['identity']) if micro else cache_proof(runs,previous)
        previous=dict(name=name,restored=runs[2])
        for action,expected in (('open',None),('close',key)):
            observed=get(action+'-inflight')
            request=get(action+'-request')
            check(observed['identity']==end['identity'] and observed['service']==end['service'] and
                  observed['active_key']==expected and observed['inflight']>0 and
                  len(request['tokens'])==1 and len(request['tokens'][0])==128,'LOAD_REQUEST')
        counts=[('one',1),('pair',2),('eight',8),('batch-1',1),('batch-2',2),('batch-8',8),('last',2)]
        members=[v['rank'] for v in end['identity']]
        stats={}
        prior={rank:{} for rank in members}
        for label,n in counts:
            view=command(label,'query '+name)
            check(key==view['active_key'] and view['identity']==end['identity'] and
                  members==[x['rank'] for x in view['ranks']], 'GROUP')
            ranks=[]
            before=dict(prior)
            for x in view['ranks']:
                report=x['value']['report']
                check(x['value']['owner']==key['owner'] and not report['examples'] and
                      report['persistent_writes']==writes_on(x['rank']),'READER')
                alias=role_load and info['build']['sha256']==ALIAS_WHEEL
                if joint_case:
                    recipe=x['value']['recipe']
                    check(micro and recipe['name']==ROLE_STRESS[i] and recipe['consumer']=='npu_sparse_flash_mla'
                          and report['role']==recipe['role'] and not report.get('fused_steps'),'JOINT_LOAD')
                elif cache_case:
                    check(x['value']['recipe']['name']==ROLE_STRESS[i] and not micro,'CACHE_LOAD')
                elif alias:
                    check(x['value']['recipe']['name']==ROLE_STRESS[i] and not micro,'ALIAS_LOAD')
                elif role_load:
                    check_role_reader(x['value']['recipe'],report,ROLE_STRESS[i],micro)
                wave=validate_wave(report,prior[x['rank']],n,shared)
                if joint_case:
                    from .waves import joint_wave
                    wave['swa']=joint_wave(report,prior[x['rank']])
                if cache_case:
                    from .waves import cache_wave as q4_wave
                    wave['main_cache']=q4_wave(report,prior[x['rank']])
                if alias:
                    from .waves import alias_wave as q4_wave
                    wave['readback']=q4_wave(report,prior[x['rank']])
                if role_load and info['build']['sha256']==SWA_WHEEL and report['role']=='rotary':
                    from .recovery import checked_band
                    wave['band']=checked_band(report)
                ranks.append(dict(rank=x['rank'],**wave))
                prior[x['rank']]=report
            check(len({x['membership'] for x in ranks})==1,'MEMBERSHIP')
            role=view['ranks'][0]['value']['recipe'].get('role') if role_load else None
            if role=='sampler':
                if __package__ == 'replay':
                    from service_trial21 import sampling_checks
                else:
                    from ..service_trial21 import sampling_checks
                sampler=sampling_checks()
                if label.startswith('batch-'):
                    inputs=[get(f'parallel-{n}-{k}') for k in range(n)]
                else:
                    inputs=runs[1] if label=='one' else [get({'pair':'array-2','eight':'array-8','last':'mixed'}[label])]
                greedy=random=0
                for k,record in enumerate(inputs):
                    if label=='batch-8' and k%2:
                        greedy+=sampler.request(record,greedy=True)
                    else:
                        random+=sampler.request(record)
                step=sampler.wave(prior,before,micro=micro,random=random,greedy=greedy)
                for x in ranks:
                    x['sampling']=step
            if role in ('residual_destination','attention_key_mass'):
                if __package__ == 'replay':
                    from service_trial21 import attention_checks
                else:
                    from ..service_trial21 import attention_checks
                checker=attention_checks(role)
                result=checker.wave(prior,before,micro=micro)
                for x in ranks:
                    x['destination' if role=='residual_destination' else 'key_mass']=result['by_rank'][x['rank']]
            if role=='matmul_inputs':
                if __package__ == 'replay':
                    from service_trial21 import range_checks
                else:
                    from ..service_trial21 import range_checks
                checker=range_checks(micro)
                reader_proof=checker.wave(prior,before,micro=micro)
                for x in ranks:
                    x['cancellation']=reader_proof['by_rank'][x['rank']]
            if role in ('head_reduction','projection_output'):
                if __package__ == 'replay':
                    from service_trial21 import reduction_checks, output_checks
                else:
                    from ..service_trial21 import reduction_checks, output_checks
                checker=output_checks() if role=='projection_output' else reduction_checks()
                reader_proof=checker.wave(prior,before,micro=micro)
                for x in ranks:
                    x['nonfinite' if role=='projection_output' else 'reduction']=reader_proof['by_rank'][x['rank']]
            if vocab:
                if __package__ == 'replay':
                    from vocabulary_trial75 import wave as vocab_wave
                else:
                    from ..vocabulary_trial75 import wave as vocab_wave
                joined=vocab_wave(prior,before,micro=micro)
                for x in ranks:
                    x['vocabulary']=joined['by_rank'][x['rank']]
                    if x['rank']==1:
                        x['matched']=joined['verified'] and (n==1 or x['observed_max']>1)
            if role=='shared_gate':
                from .waves import check_gate_wave
                check_gate_wave(view['ranks'],before,ranks,micro)
            if role in ('expert_capacity','expert_routing'):
                from .waves import group_wave, cross_check
                joined,_=group_wave(view['ranks'],before,role,micro)
                cross_check(ranks,joined)
            intervals=[]
            if label.startswith('batch-'):
                for k in range(n):
                    a=get('parallel-%d-%d'%(n,k))
                    check(len(a['prompts'])==1 and len(a['tokens'][0])==8,'HTTP_REQUEST')
                    intervals.append([a['started'],a['ended']])
            stats[label]=dict(ranks=ranks,concurrent=(max(a for a,_ in intervals) < min(b for _,b in intervals))
                              if intervals else None)
        check(all(r['final']['attempts']['consumed']>prior[r['rank']]['attempts']['consumed']
                  and r['final']['persistent_writes']==writes_on(r['rank']) and
                  not r['final']['first_failure'] and not r['final']['attempts']['failed']
                  for r in closed['ranks']),'CLOSE_REQUEST')
        if joint_case:
            from .waves import joint_wave
            for r in closed['ranks']:
                joint_wave(r['final'],prior[r['rank']])
        if cache_case:
            from .waves import cache_wave as q4_wave
            for r in closed['ranks']:
                q4_wave(r['final'],prior[r['rank']])
        if role_load and info['build']['sha256']==ALIAS_WHEEL:
            from .waves import alias_wave as q4_wave
            for r in closed['ranks']:
                q4_wave(r['final'],prior[r['rank']])
        if role=='sampler':
            for row in (*runs[0],*runs[2],get('open-request')):
                sampler.request(row)
            greedy=get('greedy-only')
            neg=command('greedy-check','query '+name)
            check(neg['active_key']==key and neg['identity']==end['identity']
                  and members==[x['rank'] for x in neg['ranks']]
                  and all(x['value']['owner']==key['owner'] for x in neg['ranks']),'SAMPLER_NEGATIVE_OWNER')
            post={x['rank']:x['value']['report'] for x in neg['ranks']}
            negative=sampler.wave(post,prior,micro=micro,random=0,greedy=sampler.request(greedy,greedy=True))
            for k,x in post.items():
                check(x['attempts']['hits']==prior[k]['attempts']['hits'] and
                      x['attempts']['skips']>prior[k]['attempts']['skips'] and
                      not x['attempts']['failed'],'SAMPLER_GREEDY_SKIPPED')
            final={r['rank']:r['final'] for r in closed['ranks']}
            terminal=sampler.wave(final,post,micro=micro,random=sampler.request(get('close-request')))
        if role in ('head_reduction','projection_output','matmul_inputs','residual_destination','attention_key_mass'):
            final={r['rank']:r['final'] for r in closed['ranks']}
            terminal=checker.wave(final,prior,micro=micro)
        if vocab:
            final={r['rank']:r['final'] for r in closed['ranks']}
            terminal=vocab_wave(final,prior,micro=micro)
        if role=='shared_gate':
            if __package__ == 'replay':
                from service_trial21 import gate_wave
            else:
                from ..service_trial21 import gate_wave
            final={r['rank']:r['final'] for r in closed['ranks']}
            terminal=gate_wave(final,prior,micro=micro)
        if role in ('expert_capacity','expert_routing'):
            if __package__ == 'replay':
                from service_trial21 import moe_wave
            else:
                from ..service_trial21 import moe_wave
            final={r['rank']:r['final'] for r in closed['ranks']}
            terminal=moe_wave(final,prior,micro=micro,capacity=role=='expert_capacity')
        conditions=dict(under_load=all(i['inflight'] and i['wait']>0 for i in switches),
                        intervals=all(v['concurrent'] is not False for v in stats.values()),
                        consumer=all(x['matched'] for v in stats.values() for x in v['ranks']))
        if role in ('expert_capacity','expert_routing','shared_gate','vocabulary','head_reduction','projection_output','matmul_inputs','residual_destination','attention_key_mass'):
            conditions['last_computation']=terminal['verified']
        if role=='sampler':
            conditions.update(greedy=negative['verified'],last_computation=terminal['verified'],
                              mixed_random_greedy=stats['batch-8']['ranks'][0]['sampling']['mixed']>0)
        if micro:
            conditions['cache_disabled']=proof['mode']=='disabled_control'
        else:
            conditions['cache']=all(proof[k] for k in ('baseline_checked','active_reset','restored_reset'))
        summaries.append(dict(public=name,workloads=stats,switches=switches,conditions=conditions,
                              cache=cache,cache_proof=proof,restored=after,duplicate=duplicate.get('code'),audit=True,
                              passed=all(conditions.values())))
        if role_load and info['build']['sha256']==SWA_WHEEL and any(x['role']=='rotary' for x in prior.values()):
            summaries[-1]['terminal_band']=terminal_band(closed['ranks'],prior)
        if completed_case is not None:
            from copy import deepcopy
            completed_case(i,deepcopy(summaries[-1]))
    info['representatives']=summaries
