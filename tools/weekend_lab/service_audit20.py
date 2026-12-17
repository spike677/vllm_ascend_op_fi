"""Read-only acceptance of installed service evidence. Do not import the tested wheel."""
import configparser
import json

from q4_preflight19 import check

from service_recovery20 import check_clean, check_output


def metric(sample):
    m = sample['metrics']
    if 'per_request' not in m:
        return m
    rows = m['per_request']
    check(len(rows) == m['n_requests'] and not m['transfer_only'], 'SCALE_OR_TRANSFER')
    offset = 0
    for i, r in enumerate(rows):
        check(r['ordinal'] == i and r['start'] == offset and r['stop'] - r['start'] == r['tokens'] > 0,
              'BATCH_INTERVAL')
        offset = r['stop']
    check(offset == m['n_tokens'], 'PADDING')
    return dict(requests=len(rows), mode=m['mode'], gain=m['gain'],
                intervals=[[r['start'], r['stop']] for r in rows],
                one_scale=len({r['scale_used'][edge] for r in rows for edge in ('min', 'max')}) == 1,
                scale_increased=sum(r['scale_used']['max'] > r['scale_before']['max'] for r in rows),
                squeezed=sum(r['scale_changes'] > 0 and r['normal_code_changes'] > 0 and
                             r['merged_normal_pairs'] > 0 for r in rows),
                changed=sum(r['code_changes'] for r in rows),
                merged=sum(r['merged_normal_pairs'] for r in rows),
                zeros_delta=sum(r['zeros_used'] - r['zeros_before'] for r in rows))


def measured(recipe, records, snapshots):
    """Evidence for this specific computation, independent of output wording."""
    mode = recipe['mode']
    if recipe.get('role') in ('main_cache','alias') and recipe['consumer']=='npu_sparse_flash_mla':
        from joint_review36 import samples
        return samples(recipe,records)
    if recipe.get('role')=='main_cache':
        from cache_review34 import q4_samples
        return q4_samples(recipe,records)
    if recipe.get('role')=='alias':
        from alias_review29 import q4_samples
        return q4_samples(recipe,records)
    if recipe.get('role') in ('expert_capacity','expert_routing'):
        from moe_review50 import samples
        return samples(recipe,records)
    if recipe.get('role')=='mlp_output':
        from mlp_review44 import samples
        return samples(recipe,records)
    if recipe.get('role') in ('norm','rotary'):
        from role_review24 import role_metrics
        return role_metrics(recipe,records)
    examples = {k: metric(v['detail']) for k, v in records.items() if v['detail']['code'] == 'CHANGED'}
    for m in examples.values():
        if mode in ('weight', 'weight_scale'):
            if (m['writes'] == 1 and all(n > 0 for n in m['changed']) and
                    len(m['before']) == len(m['during']) == len(snapshots) > 0 and
                    sorted(m['before']) == sorted(x['before_sha256'] for x in snapshots) and
                    all(a != b for a, b in zip(m['before'], m['during']))):
                return examples
        elif mode in ('shared_int8','requant_scale'):
            if (m['mode'] == mode and m['gain'] == recipe['gain'] and m['scale_increased'] and m['squeezed']
                    and (mode == 'requant_scale' or m['requests'] >= 2 and m['one_scale'])):
                return examples
        elif mode == 'transfer':
            if not m['changed'] and m['changed_scales'] > 0:
                return examples
        elif m['changed'] > 0 and m['changed_rows'] > 0:
            if mode in ('requant', 'saturation') and m['saturated'] > m['saturated_before'] and (
                    (mode == 'saturation') == (m['changed_scales'] > 0)):
                return examples
            if mode == 'previous' and m['adjacent_pairs'] and not m['changed_scales']:
                return examples
            if mode == 'floor_fixed' and m['negative_trunc_difference'] and not m['changed_scales']:
                return examples
    return {}


def members(receipt, group):
    actual = {x['rank']: x for x in receipt['ranks']}
    check(len(receipt['ranks']) == len(actual) and set(actual) == group and
          all(v['ok'] for v in actual.values()), 'PARTIAL_GROUP')
    return actual


def validate_wave(rpt, prior, requested, shared):
    old, new = prior.get('attempts', {}), rpt['attempts']
    diff = {k: n - old.get(k, 0) for k, n in new.items()}
    hist = {k: n - prior.get('batches', {}).get(k, 0) for k, n in rpt['batches'].items()}
    check(all(n >= 0 for n in (*diff.values(), *hist.values())) and
          not any(rpt[k] for k in ('first_failure','missing','rejected')) and
          diff['consumed'] == diff['attempts'] == diff['hits'] + diff['skips'] == sum(hist.values()) > 0
          and not diff['failed'], 'CONSUMPTION')
    maximum = max(int(k.split('-')[0]) for k, n in hist.items() if n)
    check(0 < maximum <= requested, 'NON_ISOLATED')
    expected = diff['hits'] > 0
    if requested == 1 and shared:
        expected = diff['hits'] == 0 and (rpt['skipped'].get('NOT_CO_SCHEDULED', 0) -
                    prior.get('skipped', {}).get('NOT_CO_SCHEDULED', 0) == diff['attempts'])
    return dict(requests=requested, observed_max=maximum, histogram={k:n for k,n in hist.items() if n},
                **diff, membership=rpt['membership_sha256'], matched=expected and (requested == 1 or maximum > 1))


def route(data, root, public):
    cfe = configparser.ConfigParser(interpolation=None, strict=True)
    cfe.read_string(data['device/'+root+'candidate.cfe'].decode('utf-8'))
    entries = [cfe[k] for k in cfe.sections() if cfe[k]['mechanism'] == public]
    check(len(entries) == 1, 'CFE_NAME')
    for k, verb in (('+','enable'), ('?','status'), ('-','disable')):
        check(entries[0][k].split() == ['dcatpfi-registry', verb, '#mechanism#'], 'CFE_ROUTE')


def reader_metrics(recipe, records, snapshots, *, native_measure, rank=None):
    # The normal product path has no sample collector. Keep its empty result
    # distinct from missing or invalid samples in an isolated measurement.
    if recipe.get('role') in ('attention_key_mass','residual_destination','mlp_output','expert_capacity','expert_routing','shared_gate','vocabulary','head_reduction','projection_output','sampler','matmul_inputs'):
        if native_measure is False:
            check(records=={},'UNEXPECTED_PRODUCT_SAMPLE')
            return {}
        check(bool(records),'MISSING_READER_SAMPLE')
    if recipe.get('role') in ('residual_destination','attention_key_mass'):
        from service_trial21 import attention_checks
        return attention_checks(recipe['role']).samples(recipe,records)
    if recipe.get('role')=='sampler':
        from service_trial21 import sampling_checks
        return sampling_checks().samples(recipe,records,snapshots,rank)
    if recipe.get('role')=='projection_output':
        from service_trial21 import output_checks
        return output_checks().samples(recipe,records,snapshots,rank)
    if recipe.get('role')=='matmul_inputs':
        from service_trial21 import range_checks
        return range_checks(recipe['consumer']=='wo_b.all_reduce').samples(recipe,records,snapshots,rank)
    if recipe.get('role')=='head_reduction':
        from service_trial21 import reduction_checks
        return reduction_checks().samples(recipe,records,snapshots,rank)
    if recipe.get('role')=='vocabulary':
        from vocabulary_trial75 import samples
        return samples(recipe,records,snapshots,rank)
    if recipe.get('role')=='shared_gate':
        from gate_review69 import samples
        return samples(recipe,records,rank)
    return measured(recipe,records,snapshots)


def audit(public, item, read, data, hashes, installed, prefix, modern, *, recheck=False, metric_errors=None):
    phase = item.get('mode', 'dcat')
    cfe = phase == 'cfe'
    root = prefix.split('/')[0]+'/' if modern else ''
    if cfe:
        route(data,root,public)
    evidence = {}
    def fetch(k):
        evidence[k] = hashes['device/'+k+'.json']
        return read(k)

    def cmd(k, verb, via=False, named=True):
        path = root+'catalogue' if verb=='list fault' else prefix+k
        argv = ['dcatpfi-registry',verb,public] if via else ['dcat',verb+(' '+public if named else '')]
        check(fetch(path+'-command') == {'argv':argv, 'exit':0}, 'CLI:'+path)
        result = fetch(path)
        check(result['exit_code']==0 and (not named or result['public_name']==public), 'RETURN:'+path)
        return result

    listing = cmd('', 'list fault', named=False)
    identity = listing['identity']
    group = {x['rank'] for x in identity}
    check(group and len(group)==len(identity) and all(set(x['tp'])==group and
          x['software']['sha256']==installed for x in identity),'WORKERS')
    show = cmd('show','show')
    base, restored = [fetch(prefix+k) for k in ('base','restored')]
    opened = cmd('open','enable' if cfe else 'inject',cfe)
    key = opened['active_key']
    service, owner, generation, name = key['key']
    check(service==listing['service'] and owner==key['owner'] and key['name']==name
          and show['sites'][name]==listing['sites'][name] and key['site']==show['sites'][name]['site'],
          'KEY_OR_SITE')
    check(all(x['value']['supported'] for x in members(show, group).values()), 'SHOW')
    check(all(x['armed'] and x['binding_verified'] for x in members(opened,group).values()),'INSTALL')
    nwaves = 4 if recheck else len(item['ranks'][0]['waves']) if modern else 2
    work = ['work-'+str(i) for i in range(nwaves)] if modern else ['first','later']
    queries = ['query-'+str(i) for i in range(len(work))] if modern else ['a','b']
    calls = [fetch(prefix+k) for k in work]
    views = [cmd(k,'status' if cfe else 'query',cfe) for k in queries]
    readbacks = views if modern else views + [cmd('registry-query','status',True)]
    check(len(calls)>=2 and all(x['active_key']==key for x in readbacks),'CONTINUITY')
    close = cmd('close','disable' if cfe else 'clean',cfe)
    idle = cmd('idle','query',named=False)
    check(all(x['identity']==identity and x['service']==service and x['inflight']==0
              for x in [show, *readbacks, idle]),'RECONNECT')
    check(close['recovery_proven'] and close['active_key'] is None and
          close['evidence']['stamp']==dict(service=service,owner=owner,generation=generation,action='disable')
          and idle['active_key'] is None,'RECOVERY_OWNER')
    for switch in (opened,close):
        proof = switch['evidence']['applied']['proof']
        check(proof['resume_allowed'] and (not identity[0]['prefix'] or proof['prefix_reset_verified']), 'RESUME')
        if identity[0]['prefix']:
            state=switch['evidence']['applied']['engine']['prefix_reset']
            check(state['success'] and not any(state[k] for k in ('active_sequences','batch_queue','requests',
                'has_work','duplicates','aliases','live_old_readers','reusable_old_blocks')), 'OLD_CACHE')
    check(all(r['value']['owner'] is None and r['value']['report']['idle'] and
              r['value']['report']['pins']==0 for r in members(idle,group).values()), 'FINAL_AUDIT')
    check(base['prompts']==calls[-1]['prompts']==restored['prompts'] and
          all(len(x['prompts'])==len(x['tokens']) and all(x['tokens']) for x in [base,*calls,restored]),
          'RECOVERY_TOKENS')
    closed = members(close,group)
    ranks = []
    recipe = next(iter(members(views[0],group).values()))['value']['recipe']
    check(recipe['name']==name and (recheck or recipe['semantic_version']==item['semantic']),'SEMANTICS')
    if recipe.get('role')=='main_cache' or (recipe.get('role')=='alias' and
                                            recipe['consumer']=='npu_sparse_flash_mla'):
        from cache_review34 import cache_boundary
        for change in (opened,close):
            cache_boundary(change,identity[0]['prefix'],group)
    sampling=recipe.get('role')=='sampler'
    if sampling:
        from service_trial21 import sampling_checks
        sampler=sampling_checks()
        micro=identity[0]['profile']=='v41-tp2-ep2'
        check(public==sampler.PUBLIC and sampler.recipe_check(recipe)==micro,'SAMPLER_READER')
        controls=[fetch(prefix+t) for t in ('greedy-control','random-control-0','random-control-1')]
        check(all(r['prompts']==base['prompts'] and r['ended']<=base['started'] for r in controls),
              'SAMPLER_CONTROLS')
        sampler.request(controls[0],greedy=True)
        for record in [*controls[1:],base,restored]:
            sampler.request(record)
    output_proxy=recipe.get('role')=='projection_output'
    if output_proxy:
        from service_trial21 import output_checks
        proxy_checker=output_checks()
        check(public==proxy_checker.PUBLIC and proxy_checker.recipe_check(recipe)==
              (identity[0]['profile']=='v41-tp2-ep2'),'OUTPUT_REVIEW_MODEL')
    cancellation=recipe.get('role')=='matmul_inputs'
    if cancellation:
        from service_trial21 import range_checks
        range_micro=identity[0]['profile']=='v41-tp2-ep2'
        range_checker=range_checks(range_micro)
        range_checker.recipe_check(recipe)
        check(public==range_checker.PUBLIC and identity[0]['profile'] in ('q4-tp2','v41-tp2-ep2'),'RANGE_PUBLIC')
    reduction=recipe.get('role')=='head_reduction'
    if reduction:
        from service_trial21 import reduction_checks
        order_checker=reduction_checks()
        order_checker.recipe_check(recipe)
        check(public==order_checker.PUBLIC,'ORDER_PUBLIC')
    attention=recipe.get('role') in ('residual_destination','attention_key_mass')
    if attention:
        from service_trial21 import attention_checks
        dest=attention_checks(recipe['role'])
        evidence_key='destination' if recipe['role']=='residual_destination' else 'key_mass'
        dest_micro=dest.recipe_check(recipe)
        check(public==dest.PUBLIC and identity[0]['profile']==('v41-tp2-ep2' if dest_micro else 'q4-tp2'),
              'DESTINATION_PUBLIC')
    vocabulary=recipe.get('role')=='vocabulary'
    persistent = recipe['mode'] in ('weight','weight_scale','vocabulary_int8')
    if vocabulary:
        from vocabulary_trial75 import recipe_check, wave as vocab_wave, PUBLIC
        recipe_check(recipe)
        check(public==PUBLIC,'VOCAB_PUBLIC')
    for rank in sorted(group):
        local_persistent=persistent and (not vocabulary or rank==0)
        prior = {}
        waves = []
        for call, reply in zip(calls,views):
            v = members(reply,group)[rank]['value']
            check(v['recipe']==recipe and v['owner']==owner, 'ACTIVE')
            rpt = v['report']
            if recipe.get('role') in ('norm','rotary','alias','main_cache','attention_key_mass','residual_destination','mlp_output','expert_capacity','expert_routing','shared_gate','vocabulary','head_reduction','projection_output','sampler','matmul_inputs'):
                check(recipe['scope']==key['site'] and rpt['role']==recipe['role'] and
                      rpt['reader']==recipe['consumer'] and not rpt.get('fused_steps'),'ROLE_READER')
            check(rpt['persistent_writes']==int(local_persistent), 'PHYSICAL_WRITES')
            waves.append(validate_wave(rpt,prior,len(call['prompts']),recipe['mode']=='shared_int8'))
            if recipe.get('role') in ('main_cache','alias') and recipe['consumer']=='npu_sparse_flash_mla':
                from joint_review36 import wave
                waves[-1]['swa']=wave(rpt,prior)
            elif recipe.get('role')=='main_cache':
                from cache_review34 import q4_wave
                waves[-1]['main_cache']=q4_wave(rpt,prior)
            elif recipe.get('role')=='alias':
                from alias_review29 import q4_wave
                waves[-1]['readback']=q4_wave(rpt,prior)
            prior = rpt
        supplemental = None
        if 'in/index-protocol.json' in data:
            from index_archive52 import terminal
            from service_trial21 import INDEX_WHEEL
            check(json.loads(data['in/build.json'])['sha256']==INDEX_WHEEL and modern and
                  item['measure'] and phase=='dcat','UNEXPECTED_INDEX_REPORT')
            from index_run52 import only_shared
            paired=only_shared(json.loads(data['in/index-protocol.json']))
            prior,supplemental=terminal(fetch,prefix,prior,key,rank,identity,service,paired=paired)
        end = closed[rank]
        check(end['owner']==owner and end['generation']==generation and end['synchronized'] and
              end['restored'] and end['bytes_verified'] and end['idle_audit'] and
              all(end[k]==0 for k in ('active_readers','bindings','hooks','leases','owners',
                                       'pending_outputs','pending_streams')), 'RANK_CLEAN')
        check(end['final']['attempts']==prior['attempts'] and end['report']['idle'] and
              end['report']['pins']==0,'FINAL_COUNTERS')
        snapshots = end['final'].get('physical_recovery', [])
        check(bool(snapshots)==local_persistent and all(x['before_sha256']==x['restored_sha256'] and
              x['bytes']>0 for x in snapshots), 'PHYSICAL_RESTORE')
        try:
            metrics = reader_metrics(recipe,prior['examples'],snapshots,rank=rank,
                                 native_measure=read('listener')['measure'] if 'device/listener.json' in data else None)
        except ValueError as error:
            # A failed numerical witness must never be accepted. For a diagnostic
            # replay only, finish verifying clean on every rank before reporting it.
            if metric_errors is None:
                raise
            metric_errors.append(dict(public=public,rank=rank,reason=str(error)))
            metrics = None
        ranks.append(dict(rank=rank,waves=waves,metrics=metrics,skipped=prior['skipped'],
                          physical_writes=prior['persistent_writes'],physical_recovery=snapshots,
                          idle_audit=True))
        if supplemental is not None:
            ranks[-1]['index_requests']=supplemental
    if 'in/index-protocol.json' in data:
        for i in range(6):
            check(len({r['index_requests'][i]['membership'] for r in ranks})==1,'INDEX_JOIN')
    earlier={r:{} for r in group}
    for index in range(len(work)):
        check(len({r['waves'][index]['membership'] for r in ranks})==1, 'JOIN')
        if sampling:
            current={i:v['value']['report'] for i,v in members(views[index],group).items()}
            proof=sampler.wave(current,earlier,micro=micro,random=sampler.request(calls[index]))
            for r in ranks:
                r['waves'][index]['sampling']=proof
            earlier=current
        elif output_proxy:
            current={i:v['value']['report'] for i,v in members(views[index],group).items()}
            proof=proxy_checker.wave(current,earlier,micro=identity[0]['profile']=='v41-tp2-ep2')
            for r in ranks:
                r['waves'][index]['nonfinite']=proof['by_rank'][r['rank']]
            earlier=current
        elif attention:
            current={i:v['value']['report'] for i,v in members(views[index],group).items()}
            proof=dest.wave(current,earlier,micro=dest_micro)
            for r in ranks:
                r['waves'][index][evidence_key]=proof['by_rank'][r['rank']]
            earlier=current
        elif cancellation:
            current={i:v['value']['report'] for i,v in members(views[index],group).items()}
            proof=range_checker.wave(current,earlier,micro=range_micro)
            for r in ranks:
                r['waves'][index]['cancellation']=proof['by_rank'][r['rank']]
            earlier=current
        elif reduction:
            current={i:v['value']['report'] for i,v in members(views[index],group).items()}
            proof=order_checker.wave(current,earlier,micro=identity[0]['profile']=='v41-tp2-ep2')
            for r in ranks:
                r['waves'][index]['reduction']=proof['by_rank'][r['rank']]
            earlier=current
        if vocabulary:
            current={i:v['value']['report'] for i,v in members(views[index],group).items()}
            proof=vocab_wave(current,earlier,micro=identity[0]['profile']=='v41-tp2-ep2')
            for r in ranks:
                one=r['waves'][index]
                one['vocabulary']=proof['by_rank'][r['rank']]
                if r['rank']==1:
                    one['matched']=proof['verified'] and (one['requests']==1 or one['observed_max']>1)
            earlier=current
        if recipe.get('role')=='shared_gate':
            from gate_review69 import cross_check as gate_verify
            pair=[]
            for r in ranks:
                one=r['waves'][index]
                one['rank']=r['rank']
                pair.append(one)
            earlier=gate_verify(views[index]['ranks'],earlier,pair,identity[0]['profile']=='v41-tp2-ep2')
        if recipe.get('role') in ('expert_capacity','expert_routing'):
            from moe_review50 import group_wave,cross_check
            joined,earlier=group_wave(views[index]['ranks'],earlier,recipe['role'],
                                     identity[0]['profile']=='v41-tp2-ep2')
            pair=[]
            for r in ranks:
                one=r['waves'][index]
                one['rank']=r['rank']
                pair.append(one)
            cross_check(pair,joined)
    for rank,rpt in earlier.items():
        if sampling:
            check(closed[rank]['final']['sampling']==rpt['sampling'],'SAMPLING_DETACH_PROOF')
        elif output_proxy:
            check(closed[rank]['final']['nonfinite']==rpt['nonfinite'],'OUTPUT_DETACH_PROOF')
        elif attention:
            check(closed[rank]['final']['deliveries']==rpt['deliveries'],'DESTINATION_DETACH_PROOF')
        elif cancellation:
            check(closed[rank]['final']['cancellation']==rpt['cancellation'],'RANGE_DETACH_PROOF')
        elif reduction:
            check(closed[rank]['final']['reduction']==rpt['reduction'],'ORDER_DETACH_PROOF')
        elif vocabulary:
            check(closed[rank]['final']['vocabulary']==rpt['vocabulary'],'VOCAB_DETACH_PROOF')
        elif rpt and recipe.get('role')=='shared_gate':
            check(closed[rank]['final']['gate']==rpt['gate'],'GATE_DETACH_PROOF')
        elif rpt:
            check(closed[rank]['final']['routing']==rpt['routing'],'MOE_DETACH_PROOF')
    native = 'device/listener.json' in data
    measured_native = native and read('listener')['measure']
    if native:
        check((recheck or item.get('native_serve') and item['measure']==measured_native) and
              read('listener')['business_status']==404 and read('identity')['entry'][:2]==['vllm','serve'] and
              json.loads(data['check/precheck.json'])['measure']==measured_native and
              all(x['plugin'] and x['measure']==measured_native for x in identity) and
              all(bool(r['value']['report']['examples'])==measured_native for r in views[-1]['ranks']),
              'NATIVE_MODE')
    ok = all(r['metrics'] is not None and (native and not measured_native or r['metrics']) and all(x['matched'] for x in r['waves']) for r in ranks)
    check_clean(close,idle,persistent,vocabulary=vocabulary)
    recovery=check_output(base,restored,identity,read('state')['image'],development=True)
    return dict(public=public,mode=phase,native_serve=native,measured_native=measured_native,passed=ok and (recheck or item['state']=='passed'),
                stage=item['state'],reassessed=recheck,**recovery,
                injection_result='verified' if ok else 'review',
                semantic=recipe['semantic_version'],row=recipe['row'],adapter=recipe['adapter_version'],
                site=key['site'],primitive=recipe['mode'],consumer=recipe['consumer'],ranks=ranks,
                changed_tokens=base['tokens']!=calls[-1]['tokens'],changed_text=base['text']!=calls[-1]['text'],
                recovered=True,audit=True,command_and_result_sha256=evidence,real_elf=False)


def validate_archive(data, read, hashes, info):
    listing = read('initial') if 'device/initial.json' in data else read('catalogue')
    info['profiles'] = [{k:r[k] for k in ('rank','ep','tp','capacity','profile','prefix','async_scheduling',
                         'eager','hardware')} for r in listing['identity']]
    installed = info['installed']['sha256']
    check(all(r['software']['sha256']==installed for r in listing['identity']),'INSTALLATION')
    result = []
    if 'device/assessment.json' in data:
        for public,item in read('assessment').get('items',{}).items():
            result.append(audit(public,item,read,data,hashes,installed,item['prefix'],False))
    for path in sorted(data):
        if not path.startswith('device/checkpoint-') or not path.endswith('.json'):
            continue
        proof = json.loads(data[path])
        check(proof['deployment']==read('identity')['id'] and
              all(hashes['device/'+k]==v for k,v in proof['files'].items()),'CHECKPOINT_HASH')
        prefix, = {k[:-len('result.json')] for k in proof['files'] if k.endswith('/result.json')}
        check(read(prefix+'result')==proof['result'], 'RESULT')
        result.append(audit(proof['public'],proof['result'],read,data,hashes,installed,prefix,True))
    if ('device/last-state.json' in data and
            b'ValueError: OFF_TOKEN_DRIFT' in data.get('device/trial.log',b'')):
        event=read('last-state')
        prefix=event['folder']+'/'
        check(prefix.startswith('attempt-') and not (prefix+'result.json') in data,'DRIFT_PATH')
        phase=prefix.rstrip('/').split('-')[-1]
        check(phase in ('cfe','dcat','reopen'),'DRIFT_PHASE')
        item=dict(mode=phase,state='OFF_TOKEN_DRIFT')
        result.append(audit(event['public'],item,read,data,hashes,installed,prefix,True,recheck=True))
    if result:
        info['validated'] = result
    if 'device/completed.json' in data:
        info['closed'] = {k:v['reason'] for k,v in read('completed').get('items',{}).items()
                          if v.get('state') in ('not_applicable','outside_trial_or_blocked')}
