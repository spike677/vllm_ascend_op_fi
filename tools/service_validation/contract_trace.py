"""Link installed receipts to the two existing 41-row ledgers.

Offline audit only. This is deliberately separate from activation. A historical
grade belongs to the recorded version and cannot grant a later one permission.
"""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def unique(items, key, label):
    result={}
    for value in items:
        k=key(value)
        need(k not in result, 'DUPLICATE_'+label+':'+str(k))
        result[k]=value
    return result


def exact_rows(items, label):
    records=unique(items, lambda c:int(c['row']), label)
    need(set(records)==set(range(1,42)), 'INCOMPLETE_'+label)
    return records


# Pin the reviewed evidence, not the upstream stack or a runtime capability.
OPERATOR_CASES = 'operator-cases.json'
OPERATOR_CASES_SHA = '5cc637ff7109a2f893fe94ff1300388f02e9f884a61ecc3d70e0cac3f445c187'


def operator_cases(data, source_sha):
    """Reviewed native observations are evidence, never runtime descriptors or service cycles."""
    need(data['schema']=='operator-cases.1' and data['source_sha256']==source_sha,
         'OPERATOR_CASE_SOURCE')
    cases=unique(data['cases'],lambda c:c['case_id'],'OPERATOR_CASE_ID')
    need(cases,'EMPTY_OPERATOR_CASES')
    grouped=defaultdict(list)
    for key,c in cases.items():
        row=c['row']
        need(type(row) is int and 1<=row<=41 and key.startswith(f'{row}-')
             and c['primitive_id'] and c['semantic_version'] and c['scope']=='isolated_native_operator'
             and c['operator_reproduced'] is True and c['public'] is None
             and all(c[k] is False for k in ('runtime_injectable','service_reproduced',
                 'service_recovery_proven','field_verified','qualification_granted','historical_cause_proven')),
             'OPERATOR_CASE_SCOPE')
        need(c['principle']['first_error'] and c['semantic_site']['first_reader']
             and c['binding']['operator'] and c['verification']['comparison']
             and len(c['evidence']['sha256'])==64,'OPERATOR_CASE_EVIDENCE')
        grouped[c['related_model'],row].append(c)
    return dict(grouped)


def operator_note(case):
    return (f"{case['case_id']} {case['title']}，{case['binding']['hardware']} 隔离算子已复现，"
            "无运行时注入入口，未获黄区资格。")


def old_join(detail, index, report, row):
    """Use the version recorded by the loaded artifact, never today's display name."""
    name=detail['public']
    need(detail['source']==index['source'] and detail['formal']==index['formal']==report['formal']
         and index['artifact']==report['artifact'] and index['archive']==report['formal_archive']
         and detail['writes_and_consumption'] is True and report['qualification_granted'] is False,
         'HISTORICAL_RUN')
    item=report['variants'][name]
    recipe=item['recipe']
    need(int(detail['row'])==row==recipe['row'] and detail['version']==recipe['semantic_version']
         and detail['reader']==recipe['consumer'] and detail['role']==recipe['role'], 'HISTORICAL_CONTRACT')
    calls=detail['routes']
    need({'dcat','cfe'}<=calls.keys() and all(v['audit'] is True and
         v['recovery']=='state_verified' for v in calls.values()), 'HISTORICAL_CLEAN')
    return dict(version=detail['version'],adapter=detail['adapter'],site=detail['site'],
                mode=recipe['mode'],reader=detail['reader'],recorded_grade=detail['grade'],
                mechanism_basis=detail['finding'],counterexample=detail['counterexample'],
                artifact=report['artifact'],archive=report['formal_archive'],
                routes=sorted(calls),state_restored=True)


def old_projection(detail, report, row):
    matches=[r for r in report['records'] if r['public']==detail['public']
             and r['window']==detail['window'] and int(r['row'])==row]
    need(len(matches)==1 and report['window']==detail['window'], 'PROJECTION_IDENTITY')
    item,=matches
    if detail['limited']:
        need(item['limit'] and item['routes']==detail['routes']==[] and
             detail['recovered'] is False and not item['observations'],'HIDDEN_TRIAL')
        return None
    need(item['mechanism_reference']==detail['reference'] and item['mechanism']==detail['mechanism']
         and detail['recovered'] is True and {'cfe','dcat'}<=set(item['routes'])
         and item['qualification_granted'] is False,'PROJECTION_GRADE')
    for op in ('dcat','cfe'):
        need(any(e['route']==op and e['accepted'] and e['audit'] and e['recovered']
                 for e in item['observations']), 'PROJECTION_EVIDENCE')
    return dict(version=None,site=detail['site'],reader=detail['consumer'],
                recorded_grade=detail['mechanism'],mechanism_basis=detail['reference'],
                artifact=report['build'],archive=report['archive'],routes=item['routes'],
                state_restored=True)


def historical(ledger, read):
    links=unique(ledger['roles24'],lambda r:r['source'],'JOIN')
    for index in links.values():
        read(index['source'], index['sha256'])
    records={}
    for number,row in exact_rows(ledger['rows'],'LEDGER').items():
        actual={}
        for field in ('contract22','roles24'):
            for detail in row[field]:
                source=detail['source']
                data=read(source)
                if field=='roles24':
                    event=old_join(detail,links[source],data,number)
                    window=detail['formal']
                else:
                    event=old_projection(detail,data,number)
                    if event is None:
                        continue
                    window=detail['window']
                k=window,detail['public']
                need(k not in actual,'DUPLICATE_EVENT')
                actual[k]=dict(**event,window=window,public=k[1],source=source)
        closures=unique(row['installed_closures'],lambda c:(c['window'],c['public']),'CLOSURE')
        need(closures.keys()==actual.keys(),'MISSING_CLOSURE')
        for k,e in actual.items():
            need(e['recorded_grade']==closures[k]['mechanism'],'ALTERED_GRADE')
            e['effect']={name:closures[k][name] for name in
                         ('text_available','text_changed','token_changed')}
        records[number]=list(actual.values())
    return records


def address_evidence(event, descriptor):
    addr=event.get('address')
    need(addr and descriptor['mode']=='misdirect_kv'
         and addr['version']==descriptor['semantic_version']
         and addr['reader']==descriptor['consumer'] and addr['sites']
         and addr['kv_bytes_restored'] is False and addr['waves']
         and addr['recovery'] in ('drain_prefix_invalidate','drain_no_prefix'),
         'ADDRESS_CONTRACT')
    ranks=None
    totals=defaultdict(int)
    for wave in addr['waves']:
        current=tuple(r['rank'] for r in wave)
        need(len(current)==len(set(current))==len(event['hits']) and
             (ranks is None or current==ranks), 'ADDRESS_RANKS')
        ranks=current
        for r in wave:
            need(type(r['changed']) is int and type(r['later_reads']) is int
                 and r['changed']==r['later_reads']>0,'ADDRESS_UNREAD')
            totals[r['rank']]+=r['changed']
    return dict(reader=addr['reader'],site=addr['sites'],version=addr['version'],
                recovery=addr['recovery'],kv_bytes_restored=False,
                per_rank=[dict(rank=k,changed_and_read=n) for k,n in totals.items()])


def independent(report, versions, filename):
    """Pairs outside role_export24: retain exact program, wheel, archive and restore boundary."""
    routes=report.get('protocol')=='q4-ep-routes'
    if routes:
        from .installed_receipts import route_cycle
        release=report['release']
        need(report['partial_scope'] is report['dedicated'] is True and release['removed'] is True
             and release['exit']==0 and release['completed']==len(report['cycles'])>0
             and sorted(report['dual_pass'])==sorted({c['variant'] for c in report['cycles']})
             and not report.get('interrupted'), 'ROUTE_RELEASE')
    need(report['qualification_granted'] is False and not report.get('yellow_elf')
         and (routes or report['both_and_persistent']==len(report['cycles'])>0),'PARTIAL_CYCLE')
    events=defaultdict(list)
    for event in report['cycles']:
        if routes:
            route_cycle(event)
        need((routes or event['both']) and event['persistent'] and event['states_restored']
             and event['qualification_granted'] is False and len(event['operation'])==2
             and (routes or len(event['hits'])==2 and min(event['hits'])>0), 'UNVERIFIED_CYCLE')
        events[event['public']].append(event)
    for name,items in events.items():
        pair=unique(items,lambda t:t['program'],'ENTRY')
        need(set(pair)=={'dcat','dcatpfi-registry'} and len({i['variant'] for i in items})==1
             and len({e for c in items for e in c['operation']})==4,'ENTRY_PAIR')
        variant=items[0]['variant']
        need(variant in versions and versions[variant]['public']==name,'BINDING_NAME')
        tags={c.get('address',{}).get('version') for c in items}
        need(len(tags)==1 and (None not in tags or all('address' not in c for c in items)),
             'SEMANTIC_VERSION_DRIFT')
        summary=[]
        for c in items:
            summary.append({k:c[k] for k in ('program','generation','operation','hits','changed',
                          'text_changed','restored_equal','states_restored')})
            if routes:
                summary[-1].update({k:c[k] for k in ('readers','domain_sha256','domain_changes','unit',
                    'branch','layer','owned_pairs','remote_to_idle','selection_change_proven','final_effect_proven')})
            if 'address' in c or versions[variant].get('mode')=='misdirect_kv':
                summary[-1]['address']=address_evidence(c,versions[variant])
        if 'address' in summary[0]:
            first,second=(s['address'] for s in summary)
            need(all(first[k]==second[k] for k in ('site','version','reader','recovery'))
                 and [r['rank'] for r in first['per_rank']]==[r['rank'] for r in second['per_rank']],
                 'ADDRESS_PAIR')
        # Do not infer the historical version or mechanism grade from the latest descriptor.
        yield versions[variant]['row'],dict(public=name,internal=variant,source=filename,
             archive=report['archive'],artifact=report['wheel'],recorded_grade=None,
             scope=report.get('scope'),reviewer=report.get('reviewer'),inputs=report.get('inputs'),
             version=items[0]['address']['version'] if 'address' in items[0] else None,
             cycles=summary,state_restored=True)


def definitions(path, side):
    """Normalize reviewed data once. Never load a side script or introduce a runtime dependency."""
    source=json.loads(path.read_bytes())
    rows=exact_rows(source['contracts'],'LIBRARY')
    need(digest(side)=='e0ed298e656fc6d42695fc28598324a742b5d1d28f8ec586e51d83e847af8b75',
         'UNREVIEWED_SYNTHESIS')
    prior=json.loads(side.read_bytes())
    reasoning=exact_rows(prior['rows'],'REVIEW')
    binding=unique(prior['bindings'],lambda x:(x['model'],int(x['row'])),'BINDINGS')
    need(binding.keys()=={(m,n) for m in ('q4','v41') for n in rows},'DEPLOYMENT_ROWS')
    refs=[]
    for n,item in rows.items():
        p=reasoning[n]
        refs.append(dict(row=n,source={k:item[k] for k in ('reference_fault','reference_status',
             'reference_excerpt','historical_related_rows')},
             principle={k:p[k] for k in ('trigger','prior_normal','prior_rule','fault_edge',
                  'prior_invariants','named_parameters_and_limits','prior_limit')},
             semantic_site={k:p[k] for k in ('producer','first_and_later_consumers','natural_scope',
                  'admission_and_checks','historical_difference')},
             prior_bindings={m:{k:binding[m,n][k] for k in ('source','binding_prior','limits','stack_refs')}
                             for m in ('q4','v41')}))
    return dict(schema=1,source_sha256=digest(path),prior_sha256=digest(side),
                status='historical_inputs_and_review_not_grants',rows=refs)


def product():
    from fault_injection.b3.service_catalogue import CONTRACTS, describe
    from dcatpfi_tools.b3_public_names import service_public_names
    names=unique([dict(public=k,internal=v['internal_name']) for k,v in service_public_names().items()
                  if v['internal_name'] in CONTRACTS],lambda r:r['internal'],'SERVICE_NAME')
    need(names.keys()==CONTRACTS.keys(),'MISSING_SERVICE_NAME')
    return {m:{k:dict(describe(k,m),public=names[k]['public'],consumer_role=c.role.consumer)
               for k,c in CONTRACTS.items()}for m in ('q4','v41')}


def first_wave(entry):
    """Comparable responses are first-wave choices, not cumulative hit counts."""
    hits=entry['first_wave_hits']
    need(hits and all(type(n) is int and n>=0 for n in hits), 'FIRST_WAVE_HITS')
    choices=entry['choices']
    need(choices and len(unique(choices,lambda c:(c['input'],c['index']),'CHOICE'))==len(choices),
         'FIRST_WAVE_CHOICES')
    result=dict(program=entry['program'],hits_by_worker=hits,choices=len(choices))
    for k in ('on_token_changed','off_token_changed','on_text_changed','off_text_changed'):
        flags=[c[k] for c in choices]
        need(all(type(x) is bool or (x is None and 'text' in k) for x in flags),'UNKNOWN_EFFECT')
        result[k]=sum(x is True for x in flags)
        result[k+'_unknown']=flags.count(None)
    return result


def evidence_counts(rows):
    """Only deduplicate library rows within each dimension, never promote a grade."""
    grades=defaultdict(list)
    coverage=defaultdict(set)
    evidence=[]
    ungraded=[]
    first=[]
    for row in rows:
        n=row['row']
        for kind in ('legacy_installed','dedicated','selection_reviews'):
            for r in row[kind]:
                need(r['state_restored'] is True, 'MISSING_RESTORE')
                evidence.append((n,r['archive'],r['public']))
                coverage['state_restored'].add(n)
                grade=r.get('receipt_review',{}).get('grade') or r['recorded_grade']
                if grade:
                    grades[grade].append(n)
                else:
                    ungraded.append(n)
                if kind=='legacy_installed':
                    effect=r['effect']
                    if effect['token_changed'] is True:
                        coverage['changed_token'].add(n)
                    if effect['text_available'] is True and effect['text_changed'] is True:
                        coverage['changed_text'].add(n)
                elif kind=='dedicated':
                    # Comparison flags alone do not prove non-empty strings on both sides.
                    if any(any(c['changed']) for c in r['cycles']):
                        coverage['changed_token'].add(n)
                    if any(any(c['text_changed']) for c in r['cycles']):
                        coverage['changed_text'].add(n)
                    if any(False in c['restored_equal'] for c in r['cycles']):
                        coverage['dedicated_off_token_delta'].add(n)
                else:
                    for wave in r['first_wave']:
                        first.append(wave)
                        if not any(wave['hits_by_worker']):
                            if wave['on_token_changed']:
                                coverage['first_wave_without_hit_delta'].add(n)
                        else:
                            if wave['on_token_changed']:
                                coverage['changed_token'].add(n)
                            if wave['on_text_changed']:
                                coverage['changed_text'].add(n)
                        if wave['off_token_changed']:
                            coverage['projection_off_token_delta'].add(n)
    need(len(evidence)==len(set(evidence)), 'DUPLICATE_ARCHIVE_VARIANT')
    return dict(paired_records=len(evidence),ungraded_records=len(ungraded),ungraded_rows=sorted(set(ungraded)),
        grade_records={k:len(v) for k,v in grades.items()},
        grade_rows={k:sorted(set(v)) for k,v in grades.items()},
        rows={k:sorted(coverage[k]) for k in ('state_restored','changed_token','changed_text',
                'projection_off_token_delta','dedicated_off_token_delta','first_wave_without_hit_delta')},
        first_wave=dict(entries=len(first),without_hit=sum(not any(x['hits_by_worker']) for x in first),
            **{k:sum(x[k] for x in first) for k in ('choices','on_token_changed','off_token_changed',
                 'on_text_changed','on_text_changed_unknown','off_text_changed','off_text_changed_unknown')}))


def reviewed_selection(window, pair, decision):
    """Associate a written decision only with the two receipts that were read."""
    rule = pair['contract']
    entries = pair['entries']
    expected = dict(model=window['model'], protocol=window['protocol'],
                    source=window['source'], report_sha256=window['review_sha'],
                    wheel=window['wheel'], implementation=window['software'],
                    archive=window['archive_sha'], public=rule['public'],
                    row=rule['row'], version=rule['version'])
    need(all(decision.get(k) == v for k, v in expected.items())
         and decision.get('automatic_grant') is False, 'SELECTION_IDENTITY')
    need(decision.get('grade') in ('原机理一致','部分机理一致','效果代理','证据不足')
         and all(type(decision.get(k)) is str and decision[k].strip()
                 for k in ('basis','reader','invariants','counterexample','scope')),
         'SELECTION_RATIONALE')
    need(len(entries) == 2 and {e['program'] for e in entries} == {'dcat','dcatpfi-registry'}
         and all(e['reported_consumer'] == decision['reader'] and e['state_restored'] is True
                 and e['readers'] and sum(e['readers']) > 0 for e in entries),
         'SELECTION_READER')
    # The saved scope includes both selections, contract, per-reader totals, and
    # exact single-activation evidence. A different slice requires a new review.
    payload = json.dumps(pair, ensure_ascii=False, sort_keys=True, separators=(',',':'))
    need(decision.get('pair_sha256') == sha256(payload.encode()).hexdigest(),
         'SELECTION_EVIDENCE')
    return decision


def projection_windows(coverage, model, read, pending=None):
    need(coverage['scope']=='historical_selected_paths_by_run' and
         coverage['qualification_granted'] is False and coverage['yellow_elf'] is False,'SCOPE')
    unique(coverage['windows'], lambda r:r['run'],'RUN')
    table=defaultdict(list)
    for w in coverage['windows']:
        if w['model']!=model:
            continue
        r=read(w['source'],w['review_sha'])
        need(r['run']==w['run'] and r['archive']==w['archive_sha'] and r['wheel']==w['wheel']
             and r['implementation']==w['software'] and r['qualification_granted'] is False
             and len(r['cycles'])==2*len(w['pairs']), 'PROJECTION_CHAIN')
        for pair in w['pairs']:
            c=pair['contract']
            entries=unique(pair['entries'],lambda e:e['program'],'PROJECTION_PROGRAM')
            need(set(entries)=={'dcat','dcatpfi-registry'} and all(
                 e['state_restored'] is True for e in entries.values()),'PROJECTION_RESTORE')
            by_program=unique([x for x in r['cycles'] if x['public']==c['public']],
                              lambda e:e['program'],'PROJECTION_SOURCE')
            need(by_program.keys()==entries.keys() and all(
                   e['operations']==by_program[k]['operation'] and e['generation']==by_program[k]['generation']
                   and e['consumed']==by_program[k]['calls'] and e['readers']==by_program[k]['readers']
                   and e['first_wave_hits']==by_program[k]['waves'][0]['hits']
                   and [v['on_token_changed'] for v in e['choices']]==by_program[k]['changed']
                   and [not v['off_token_changed'] for v in e['choices']]==by_program[k]['restored_equal']
                   for k,e in entries.items()),'PROJECTION_ENTRY_DRIFT')
            table[c['row']].append(dict(public=c['public'],version=c['version'],source=w['source'],
                deployment=dict(image=w['image'],model_identity=w['model_identity'],tp_groups=w['tp_groups']),
                first_wave=[first_wave(e) for e in entries.values()],
                artifact=w['wheel'],archive=w['archive_sha'],protocol=w['protocol'],
                review_sha=w['review_sha'],reviewed_selection=pair['reviewed_selected_paths'],
                recorded_grade=None,state_restored=True))
            key = (w['source'], c['public'])
            if pending and key in pending:
                table[c['row']][-1]['receipt_review'] = reviewed_selection(w,pair,pending.pop(key))
    return table


def assemble(folder, *, prior, coverage, extra, review, judgments=None, independent_reviews=None):
    """Join by model, site, identity and named variant. Never rank grades or fill missing ones."""
    files={}
    cache={}
    def read(name,expected=None):
        need(Path(name).name==name,'NON_LOCAL_REPORT')
        if name not in cache:
            raw=(folder/name).read_bytes()
            files[name]=sha256(raw).hexdigest()
            cache[name]=json.loads(raw)
        need(not expected or files[name]==expected,'STALE_SOURCE:'+name)
        return cache[name]
    models={}
    descriptors=product()
    context=read(prior)
    need(context['source_sha256']==digest(folder.parent.parent/'fault-contracts-41.source.json'),
         'STALE_REFERENCE')
    terms=exact_rows(context['rows'],'ORIGINAL')
    # Earlier ledgers predate the independent operator evidence.
    cases=(operator_cases(read(OPERATOR_CASES,OPERATOR_CASES_SHA),files[prior])
           if (folder/OPERATOR_CASES).is_file() else {})
    decisions=read(review)
    pending={}
    if judgments:
        signed=read(judgments)
        need(signed['original_sha256']==files[prior] and signed['qualification_granted'] is False
             and signed['decisions'], 'JUDGMENT_SOURCE')
        pending=unique(signed['decisions'],lambda r:(r['source'],r['public']),'SELECTION_REVIEW')
    named={}
    if independent_reviews:
        from .installed_receipts import reviewed_pair
        published=read(independent_reviews)
        need(published['original_sha256']==files[prior] and published['qualification_granted'] is False
             and published['decisions'], 'RECEIPT_SOURCE')
        if 'includes' in published:
            ref=published['includes']
            previous=read(ref['source'],ref['sha256'])
            need(previous['original_sha256']==files[prior] and previous['qualification_granted'] is False
                 and ref['retained']==len(previous['decisions'])>0
                 and published['decisions'][:ref['retained']]==previous['decisions'],'REVIEW_HISTORY')
        named=unique(published['decisions'],lambda r:(r['source'],r['public']),'RECEIPT_REVIEW')
    for model,versions in descriptors.items():
        ledger=read(model+'-41.json')
        old=historical(ledger,read)
        latest=projection_windows(read(coverage),model,read,pending)
        supplements=defaultdict(list)
        seen=set()
        for path in extra[model]:
            data=read(path)
            need(path[0]==model[0] and not data.get('measurement_only'),'MODEL_OR_MEASUREMENT')
            need(data['archive'] not in seen,'DUPLICATE_EXTRA')
            seen.add(data['archive'])
            for row,cycle in independent(data,versions,path):
                decision=decisions.get('receipt_reviews',{}).get(path)
                if decision:
                    need(decision['model']==model and decision['wheel']==cycle['artifact']
                         and decision['report_sha256']==files[path] and decision['archive']==cycle['archive']
                         and decision['public']==cycle['public'] and decision['version']==cycle['version']
                         and all(x['address']['reader']==decision['reader'] for x in cycle['cycles'])
                         and decision['automatic_grant'] is False,'STALE_RECEIPT_DECISION')
                    cycle['receipt_review']=decision
                key=path,cycle['public']
                need(data.get('protocol')!='q4-ep-routes' or (model=='q4' and key in named), 'ROUTE_ANNOTATION')
                if key in named:
                    need(not decision and cycle['version'] is None, 'RECEIPT_REVIEW_CONFLICT')
                    item=reviewed_pair(path,row,model,data,files[path],cycle,named.pop(key))
                    cycle['receipt_review']=item
                    for check,checksum in item.get('related_checks',{}).items():
                        proof=read(check,checksum)
                        attempt=proof.get('trial',proof)
                        need(proof['qualification_granted'] is False and attempt['archive']==cycle['archive']
                             and attempt.get('wheel',cycle['artifact'])==cycle['artifact'],'RELATED_ARCHIVE')
                    cycle['version']=item['version']
                supplements[row].append(cycle)
        result=[]
        scope=decisions['scope']
        excluded={int(k) for k in scope['non_independent']}
        covered=set()
        variants=set()
        changes=[]
        for n,r in exact_rows(ledger['rows'],'LEDGER').items():
            installed=old[n]
            grades={x['recorded_grade'] for x in installed}
            mismatch=bool(grades) and r['mechanism'] not in grades
            if mismatch:
                changes.append(n)
                need(str(n) in decisions['grade_review'][model], 'GRADE_REVIEW_REQUIRED')
            names={x['public'] for x in installed+latest[n]+supplements[n]}
            if names:
                need(n not in excluded,'REVIEW_EXCLUSION')
                covered.add(n)
                variants.update(names)
            declarations={v['public']:v for v in versions.values() if v['row']==n}
            need(names<=declarations.keys(),'UNMAPPED_HISTORICAL_NAME')
            note=decisions['grade_review'][model].get(str(n))
            result.append(dict(row=n,requirement=r['requirement'],original_ref=prior+'#row='+str(n),
                    reference_status=terms[n]['source']['reference_status'],
                    legacy_grade=r['mechanism'],all_installed_grades_differ=mismatch,
                    grade_review=note,legacy_installed=installed,
                    prior_limits=[v for v in r['contract22'] if v['limited']],
                    selection_reviews=latest[n],dedicated=supplements[n],installed_names=sorted(names),
                    current_descriptors=declarations,
                    actual_use_is_version_scoped=True,ownership=r['work'].get('owner'),
                    scope_note=scope['non_independent'].get(str(n)) or
                        decisions['gaps'][model].get(str(n)) or decisions['gaps']['common'].get(str(n)),
                    previous_next=r['work']['next'],field_validation='unverified',
                    current_qualification=False))
            if (model,n) in cases:
                result[-1]['operator_cases']=cases.pop((model,n))
        need(set(changes)==set(map(int,decisions['grade_review'][model])), 'STALE_GRADE_REVIEW')
        need(all(v['scope_note'] for v in result if not v['installed_names']), 'GAP_WITHOUT_REASON')
        models[model]=dict(rows=result,summary=dict(library=len(result),legacy_label_differences=changes,
             independent_review_pool=len(result)-len(excluded),historical_names=len(variants),
             evidence=evidence_counts(result),
             historical_rows=sorted(covered),missing_historical_rows=sorted(set(terms)-excluded-covered),
             representative_passed=None,field_receipts_in_scope=0,formal_qualified_in_scope=0))
    need(not cases,'UNMATCHED_OPERATOR_CASE')
    need(not pending,'UNMATCHED_SELECTION_REVIEW')
    need(not named,'UNMATCHED_RECEIPT_REVIEW')
    return dict(schema=1,method='version_linkage_only',qualification_granted=False,
                candidate_frozen=False,scope_by_model=models,files=files)


def measured_cycles(coverage, report, numeric, *, previous=None):
    """Link separate measurements to a historical comparison, never to its grade or counters."""
    from .projection_sample_report import aggregate
    from .projection_numeric import check_packet
    need(report['measurement_only'] is True and report['qualification_granted'] is False
         and report['yellow_elf'] is False and not report['dual_pass'] and not report['boundary_pass']
         and report['release']['removed'] is True and report['release']['exit']==0
         and report['release']['completed']==len(report['cycles'])>0, 'MEASURE_RELEASE')
    computed=aggregate(report)
    need({k:v for k,v in numeric.items() if k not in ('reporter_sha256','review_sha256')}==computed,
         'MEASURE_RECOUNT')
    seen=unique(report['cycles'],lambda c:c['generation'],'MEASURE_GENERATION')
    need(set(seen)==set(range(1,len(seen)+1)), 'MEASURE_SEQUENCE')
    if previous is not None:
        need(previous.keys()==seen.keys(),'MEASURE_LINEAGE_GENERATIONS')
    for c,summary in zip(report['cycles'],computed['cycles'],strict=True):
        candidates=[]
        for w in coverage['windows']:
            if (w['protocol'],w['image'],w['model_identity'],w['manifest'],w['selection'])!=(
                    report['protocol'],report['image'],report['model'],report['manifest'],report['scope']):
                continue
            for pair in w['pairs']:
                contract=pair['contract']
                if (contract['public'],contract['version'],contract['name'],contract['mode'])==(
                        c['public'],c['version'],c['variant'],c['producer_mode']):
                    candidates.append((w,contract['row']))
        if previous is not None:
            old=previous[c['generation']]
            need((old['run'],old['archive'],old['public'],old['version'],old['variant'],old['mode'])==
                 (report['run'],report['archive'],c['public'],c['version'],c['variant'],c['producer_mode']),
                 'MEASURE_LINEAGE_IDENTITY')
            candidates=[(window,n) for window,n in candidates
                        if (window['source'],window['review_sha'])==(old['comparison'],old['comparison_sha'])]
        need(len(candidates)==1,'MEASURE_SOURCE_SCOPE')
        w,row=candidates[0]
        need(w['archive_sha']!=report['archive'] and w['run']!=report['run'] and
             w['api_count']==1 and c['program']=='dcat' and c['states_restored'] is True
             and c['waves'] and [r['rank'] for r in c['numeric']]==[0,1], 'MEASURE_CONTEXT')
        mode=c['producer_mode']
        replay=bool(report.get('division_replay') or report.get('gate_gain_replay')) or (
            mode=='shared_int8' and report['protocol'] in ('v41-batched-shared','v41-batched-routed','q4-ep-stack'))
        packets=[p for worker in c['numeric'] for p in worker['samples']]
        need(packets and all(p['sampled'] and p['consumers'] for p in packets),'MEASURE_EMPTY')
        for p in packets:
            check_packet(p,mode,replay)
        observations=summary['sampled']
        measures={k:observations[k] for k in (
            'worker_packets','sampled_positions','elements','code_changes','new_clipped','new_endpoint',
            'merged_pairs','packets_with_new_merges','scale_reference_mismatch_packets','cpu_code_difference')}
        if mode=='shared_int8':
            measures['packets_with_lower_peak_request']=observations['packets_with_lower_peak_request']
            measures['lower_peak_and_new_merge']=sum(
                p['requests_below_peak']>0 and p['merged_pairs']>0 for p in packets)
        if 'fixed' in observations:
            measures['fixed']=observations['fixed']
        if 'fixed_replay' in observations:
            measures['fixed_replay']=observations['fixed_replay']
        if replay:
            measures['arithmetic_replay']=observations['arithmetic_replay']
        yield w['model'],row,dict(public=c['public'],version=c['version'],variant=c['variant'],
             protocol=report['protocol'],mode=mode,generation=c['generation'],program=c['program'],
             selection=w['selection'],comparison=w['source'],comparison_sha=w['review_sha'],
             run=report['run'],archive=report['archive'],wheel=report['wheel'],installed=report['implementation'],
             image=report['image'],manifest=report['manifest'],model_identity=report['model'],
             first_wave_hits=c['waves'][0]['hits'],token_changed=c['changed'],
             restored_token_equal=c['restored_equal'],states_restored=c['states_restored'],
             sampled_paths=[v['sampled_paths'] for v in summary['workers']],
             unobserved=[v['unobserved'] for v in summary['workers']],
             unavailable_roles=c.get('unavailable',[]),samples=measures,
             measurement_only=True,grade=None,qualification_granted=False)


def attach_measurements(folder,bundle,coverage,measurements,*,prior_trace=None):
    """Explicit reviewed inputs only. Count a run once, even if it has more than one reader."""
    need(coverage in bundle['files'] and digest(folder/coverage)==bundle['files'][coverage],
         'MEASURE_COVERAGE')
    index=json.loads((folder/coverage).read_bytes())
    # A later paired run can have the same semantic scope. Never move a
    # measurement to it, or choose the first candidate in file order.
    history=defaultdict(list)
    if prior_trace is not None:
        trace,expected=prior_trace
        need(Path(trace).name==trace and trace.endswith('.json') and
             digest(folder/trace)==expected, 'MEASURE_LINEAGE_SHA')
        prior=json.loads((folder/trace).read_bytes())
        for model in prior['scope_by_model'].values():
            for row in model['rows']:
                for old in row.get('measurements',[]):
                    history[old['receipt']].append(old)
    links=[]
    archives=set()
    runs=set()
    added={}
    for label in measurements:
        need(label.isascii() and label.isalnum(), 'MEASURE_NAME')
        name=label+'-numeric.json'
        source=label+'-review.json'
        summary=json.loads((folder/name).read_bytes())
        need(summary['review_sha256']==digest(folder/source), 'MEASURE_REVIEW_SHA')
        report=json.loads((folder/source).read_bytes())
        need(report['archive'] not in archives and report['run'] not in runs, 'MEASURE_DUPLICATE')
        archives.add(report['archive'])
        runs.add(report['run'])
        added.update({source:summary['review_sha256'],name:digest(folder/name)})
        previous=None
        if source in history:
            need(all(prior['files'].get(k)==added[k] for k in (source,name)), 'MEASURE_LINEAGE_FILES')
            previous=unique(history[source],lambda old:old['generation'],'MEASURE_LINEAGE')
        for model,row,entry in measured_cycles(index,report,summary,previous=previous):
            target=exact_rows(bundle['scope_by_model'][model]['rows'],'NUMERIC_ROWS')[row]
            need(any((old['source'],old['review_sha'],old['public'],old['version'])==
                     (entry['comparison'],entry['comparison_sha'],entry['public'],entry['version'])
                     for old in target['selection_reviews']), 'MEASURE_PAIR')
            links.append((target,dict(entry,receipt=source,numeric=name)))
    need(not bundle['files'].keys() & added.keys(), 'MEASURE_REPEATED')
    for target,item in links:
        target.setdefault('measurements',[]).append(item)
    bundle['files'].update(added)
    if prior_trace is not None:
        bundle['measurement_lineage']=dict(source=trace,sha256=expected)
    bundle.setdefault('review_tools',{}).update(
        {name:digest(Path(__file__).with_name(name)) for name in
         ('contract_trace.py','projection_numeric.py','projection_sample_report.py')})


def measured_tp_cycle(cycle, contrast, records, members):
    """Attribute a measured TP sum to just its own generation, path and rank set."""
    label={'dcat':'dcat-entry','dcatpfi-registry':'cfe-entry'}[cycle['program']]
    total=cycle['sum']
    route=total['dispatch']
    steps=total['steps']
    n=len(steps)
    need(cycle['states_restored'] is True and cycle['qualification_granted'] is False
         and cycle['both'] is True and cycle['persistent'] is True and total['native_proven'] is False
         and cycle['calls']==cycle['hits']==cycle['readers']==[n]*len(members)
         and n==total['step_count']==len(contrast['steps'])>0, 'TP_TRACE_CYCLE')
    need(route['group']==members and route['op']=='SUM' and route['dtype']=='bf16'
         and route['bits']==8 and route['step']=='local_absmax'
         and route['unsharded_tokens'] is True, 'TP_TRACE_ROUTE')
    need((cycle['program'],cycle['generation'])==(contrast['program'],contrast['generation'])
         and all(i==s['step']==c['step'] and s['same_scale'] is c['same_peak']
                 and s['scale']==[r['scale'] for r in c['ranks']] and len(s['scale'])==len(members)
                 for i,(s,c) in enumerate(zip(steps,contrast['steps'],strict=True),1)),
         'TP_TRACE_SCALE')
    pair=[r for r in records if r['generation']==cycle['generation']]
    need([r['rank'] for r in pair]==members
         and all(r['site']==total['site'] and r['dtype']=='BFP16' and r['step']==1
                 and r['label']==label and r['result']==steps[0]['received'] for r in pair),
         'TP_TRACE_PROFILE')
    return dict(program=cycle['program'],generation=cycle['generation'],steps=n,
                model=route['model'],site=total['site'],reader=route['consumer'],
                inspected_elements=contrast['independent_words'],
                distinct=contrast['distinguishable_steps'],equal_peak=contrast['same_peak_steps'],
                outside_shared=contrast['outside_shared_words'],profiled_step=1,
                local_count=pair[0]['count'],states_restored=True)


def attach_tp_profiles(folder,bundle,archives):
    """Replay archived A2 profiles independently of ordinary entry reviews."""
    from . import tp_hccl_review as verifier
    additions={}
    links=[]
    seen=set()
    for directory in archives:
        run=directory.name.removeprefix('dcat-blue-1215-service-')
        need(run.isascii() and run.isalnum(), 'TP_TRACE_NAME')
        def read(suffix):
            name=run+'-'+suffix+'.json'
            raw=(folder/name).read_bytes()
            additions[name]=sha256(raw).hexdigest()
            return json.loads(raw)
        entry=read('measurement')
        profile=read('hccl-review')
        scale=read('scale-test')
        need(entry['measurement_only'] is True and entry['members']==[0,1]
             and all(type(r) is int for r in entry['members'])
             and all(entry[k] is False for k in ('qualification_granted','yellow_elf',
                                                   'native_proven','network_int8_proven'))
             and entry['release']['removed'] is True and entry['release']['exit']==0
             and entry['release']['completed']==len(entry['cycles'])==len(scale['cycles'])==2,
             'TP_TRACE_SCOPE')
        need(profile['scale']==verifier.digest(scale) and profile['profile']==verifier.digest(read('profile'))
             and profile==verifier.review(directory,entry,read('msprof')), 'TP_TRACE_REPLAY')
        cycles=entry['cycles']
        need([x['program'] for x in cycles]==['dcat','dcatpfi-registry']
             and [x['generation'] for x in cycles]==[1,2] and len(profile['records'])==4,
             'TP_TRACE_GENERATIONS')
        facts=[measured_tp_cycle(c,s,profile['records'],entry['members'])
               for c,s in zip(cycles,scale['cycles'],strict=True)]
        model=facts[0]['model']
        need(all(all(x[k]==facts[0][k] for k in ('model','reader','site')) for x in facts)
             and entry['archive'] not in seen, 'TP_TRACE_MODEL')
        seen.add(entry['archive'])
        row=exact_rows(bundle['scope_by_model'][model]['rows'],'TP_TRACE_ROWS')[38]
        need(not row.get('tp_profile') and not any(r is row for r,_ in links)
             and any(all(c['variant']==old['internal'] and c['public']==old['public'] for c in cycles)
                     and old['archive']!=entry['archive'] for old in row['dedicated']), 'TP_TRACE_ENTRY')
        links.append((row,dict(receipt=run+'-measurement.json',review=run+'-hccl-review.json',
                   scale=run+'-scale-test.json',archive=entry['archive'],wheel=entry['wheel'],
                   image=entry['image'],members=entry['members'],cycles=facts,grade=None,
                   actual_symbol_proven=False,network_int8_proven=False,qualification_granted=False)))
    need(not (bundle['files'].keys() & additions.keys()), 'TP_TRACE_REPEATED')
    for row,item in links:
        row['tp_profile']=item
    bundle['files'].update(additions)
    bundle.setdefault('review_tools',{}).update({name:digest(Path(__file__).with_name(name)) for name in
        ('contract_trace.py','tp_hccl_review.py','tp_profile_review.py','tp_local_review.py','dedicated_effects.py')})


def replay_text(sample):
    """Summarise only the replay carried by this measurement, without inferring a root cause."""
    if 'fixed_replay' in sample:
        fixed=sample['fixed_replay']
        if not fixed['packets_with_replay']:
            return '，没有差异包需要回放'
        counts=fixed['counts']
        division,guard,rounding,cast,mixed,unknown=(counts[k] for k in
            ('division','guard','rounding','conversion','mixed','unresolved'))
        label=f"对 {fixed['packets_with_replay']} 份差异包回放"
    elif 'arithmetic_replay' in sample:
        counts=sample['arithmetic_replay']
        division,rounding,cast,mixed,unknown=(counts[k] for k in
            ('reproduced_division','reproduced_round','reproduced_cast','mixed_stage','unresolved'))
        guard=None
        label='分段回放'
    else:
        return ''
    gate='' if guard is None else f'、保护条件 {guard}'
    return (f'，{label}后按差异码统计，商 {division}{gate}、舍入 {rounding}、转码 {cast}、'
            f"多阶段 {mixed}、未解释 {unknown}。回放码和实收码共 {counts['replay_code_delta']} 个差异")


def attach_routed_commands(folder,bundle,build_name,mechanism_name,export_name):
    """Add installed, opt-in scopes without changing catalogue or receipt counts."""
    from dcatpfi_tools.b3_public_names import RESIDENT_CODES,RESIDENT_SCALES,resident_entry
    source=bundle['implementation']
    need(not bundle['qualification_granted'] and not source['qualification_granted']
         and 'routed_commands' not in bundle,'EXPERT_TRACE_STATE')
    for name in (build_name,mechanism_name,export_name):
        need(name and Path(name).name==name and name.endswith('.json'),'EXPERT_TRACE_FILE')
    build,document,export=(json.loads((folder/k).read_bytes()) for k in
                           (build_name,mechanism_name,export_name))
    need(bundle['files'][build_name]==digest(folder/build_name) and
         build['dependencies']['mechanisms']['sha256']==digest(folder/mechanism_name)
         and document['wheel']==source['wheel']==build['sha256']==export['wheel']
         and source['commit']==build['commit']==export['commit']
         and export['isolated'] is export['installation_only'] is True
         and export['contacted_service'] is export['elf_executed'] is export['qualification_granted'] is False
         and document['qualification_granted'] is False,'EXPERT_TRACE_ARTIFACT')
    links=document['expert_links']
    scope=links['dedicated']
    need(scope['online_clean'] is scope['qualification_granted'] is links['write_authorized'] is False
         and scope['authorization_required'] is True and scope['recovery']=='RESTART_REQUIRED'
         and scope['scope']=='all_routed_w4_only' and links['consumption'] is links['recovery']
         is links['actual_dispatch'] is None,'EXPERT_TRACE_SCOPE')
    templates=unique((x for x in export['runs'] if x['condition']=='explicit'),
                     lambda x:x['task'],'EXPERT_TEMPLATE')
    need(set(templates)=={RESIDENT_CODES,RESIDENT_SCALES},'EXPERT_TRACE_TASKS')
    bindings=[]
    for key,task in (('packed_code',RESIDENT_CODES),('weight_scale',RESIDENT_SCALES)):
        record=links[key]
        public,meta=resident_entry(task)
        original,=meta['source_rows']
        internal=meta['internal_name']
        cfg=templates[task]
        need(record['dedicated_command']==public and record['task']==task and
             cfg['names']==[public] and cfg['exit_code']==0 and cfg['command']=='export-cfe'
             and cfg['program']=='dcatpfi-registry','EXPERT_TRACE_COMMAND')
        if key=='packed_code':
            spec=record['semantic']
            need(record['public'] is None and spec['encoding_bits']==4 and
                 all(x['public']!=public for ds in source['by_model'].values() for x in ds),
                 'EXPERT_TRACE_PACKED')
            calculation=record['computation']
        else:
            spec=document['projection_edges'][internal]
            current,=(x for x in source['by_model']['q4'] if x['internal']==internal)
            need((current['public'],current['semantic_version'],current['row'])==
                 (public,spec['version'],original),'EXPERT_TRACE_SCALE')
            calculation=record['calculation']
        refs=(calculation,record['writer'],scope['functions'],links['whole_expert_columns'],
              links['non_sp_w4_observer'],links['replicated_shared_routed_first'])
        need(all(s and all(r in document['functions'] for r in s) for s in refs),'EXPERT_TRACE_REFS')
        bindings.append(dict(model='q4',row=original,name=internal,command=public,task=task,
            semantic=spec,source=mechanism_name,reference=key,template=cfg['sha256'],
            scope=scope['scope'],recovery=scope['recovery'],actual_call=None,
            device_consumer=None,restoration=None,qualification_granted=False))
    bundle['routed_commands']=bindings
    for name in (mechanism_name,export_name):
        bundle['files'][name]=digest(folder/name)


def render(bundle,model,*,index='variant-trace.json'):
    need(Path(index).name==index and index.endswith('.json'),'INDEX_PATH')
    m=bundle['scope_by_model'][model]
    s=m['summary']
    rows=['## 第 4.4 节 · 按版本追溯的 41 行检查',
          '本表只追溯蓝区同模型开发证据。早期快照、当前目录、正式候选资格各自保留。',
          f"全库 {s['library']} 行，{s['independent_review_pool']} 行进入独立复核池。"
          f"历史双入口至少一个变体覆盖 {len(s['historical_rows'])} 行、{s['historical_names']} 个不同公开名。"
          '统一候选尚未签核。现场实测和正式资格均未新增。',
          '按[原始契约及语义位置](causal-inputs.json)、[已复核差异](variant-decisions.json)和'
          f'[逐项制品及证据索引]({index})查阅。行号相同、名称相同均不表示语义版本相同。'
          '任一变体的单点命中不能推出全部位置通过。第一列后面的名称数按公开名去重。',
          '| 库行 | 历史双入口名称 | 旧行级判定 | 当时已安装变体判定 | 复核结论或证据边界 |',
          '|---:|---:|---|---|---|']
    attributes=bundle.get('implementation',{}).get('requirement_attributes',{})
    current=defaultdict(list)
    if 'implementation' in bundle:
        names=bundle['implementation']['by_model'][model]
        if attributes:
            for x in names:
                current[x['row']].append(x)
            rows[3]+=" 16 类计算属性可并列。原始需求与当前变体分别列示，属性不授予机理等级。"
        rows[3]+=f" 本次核对 {len(names)} 个目录名及其源文件位置。"
    if 'evidence' in s:
        stats=s['evidence']
        totals=stats['rows']
        first=stats['first_wave']
        levels='、'.join(f"{k} {len(v)} 行（{stats['grade_records'][k]} 条）"
                       for k,v in sorted(stats['grade_rows'].items()))
        rows[3]+=(
            f"\n\n按归档与公开名去重，共 {stats['paired_records']} 条双入口记录，"
            f"{len(totals['state_restored'])} 行有写入、消费和状态恢复回执。"
            f"{levels}。另有 {stats['ungraded_records']} 条未单独定级。"
            "同一行可能有多个机制和版本，各等级行数不可相加。"
            f"\n\n历史观察到 token 变化的有 {len(totals['changed_token'])} 行，"
            f"有文本差异记录的有 {len(totals['changed_text'])} 行。只统计观察，未归因。"
            f"量化投影另核 {first['entries']} 个入口周期，首轮 {first['choices']} 个同输入选择，"
            f"注入期有 {first['on_token_changed']} 个 token 序列不同，清理后有 {first['off_token_changed']} 个不同。"
            f"其中 {first['without_hit']} 个首轮未命中，其变化不计入上面的行数。"
            f"注入期 {first['on_text_changed_unknown']} 个选择无法比较文本。"
            "清理后序列差异与原值、缓存和审计证据分开判读。"
            "\n\n当前制品的逐项实测和指定代表通过数尚未签核。"
            "下表机理列保留旧安装版本的记录，新增选点与独立复核见索引。")
    if any(r.get('measurements') for r in m['rows']):
        rows[3]+="\n\n独立测量按 Worker、生产事件和抽样位置统计。合码指同一行原先异码的元素在改写后同码。多个读者可共用一份输入。每个记录保留自己的启动号、制品和恢复结果，不回填其他入口或改动历史机理等级。"
    for v in m['rows']:
        grades='、'.join(sorted({z['recorded_grade'] for z in v['legacy_installed']}))
        note=' '.join(dict.fromkeys(x for x in (v['grade_review'],v['scope_note']) if x)) or '逐变体及部署查索引'
        if attributes:
            note+=f" 需求属性为{attributes[str(v['row'])]}。"
            for x in current[v['row']]:
                extra='、'.join(x['attributes'][1:])
                note+=f" `{x['public']}` → `{x['primitive_id']}@{x['semantic_version']}`"
                if extra:
                    note+='（另涉'+extra+'）'
                note+='。'+x.get('reason','')
        for case in v.get('operator_cases',()):
            note+=' '+operator_note(case)
        for task in bundle.get('routed_commands',()):
            if task['model']==model and task['row']==v['row']:
                primitive=task['semantic']
                note+=(f" 专用命令 `{task['command']}` 对应 "
                       f"[`{primitive['primitive']}@{primitive['version']}`]({task['source']})，"
                       f"{primitive['computation']}。限 W4 路由专家，停用后需授权重启。"
                       "仅核包内接线与命令模板，不计入实机或恢复通过数。")
        scoped=defaultdict(list)
        for item in v['selection_reviews']:
            if 'receipt_review' in item:
                key=item['public'],item['version'],item['receipt_review']['grade']
                scoped[key].append(item['source'].removesuffix('-review.json'))
        for (public,version,grade),labels in scoped.items():
            note+=f" `{public}` {version} 在 {', '.join(labels)} 的实测范围内为{grade}。"
        for item in v['dedicated']:
            if 'address' in item['cycles'][0]:
                addr=item['cycles'][0]['address']
                scope='K、V 共用写址' if model=='q4' else '联合 KV 写址'
                grade=item.get('receipt_review',{}).get('grade','待复核')
                note+=f" [第 {item['version']} 版]({item['source']}) 的{scope}判为{grade}，实际读者为 `{addr['reader']}`，限单层。"
            elif 'receipt_review' in item:
                reviewed=item['receipt_review']
                note+=f" [`{item['public']}` {item['version']}]({item['source']}) 在该选点为{reviewed['grade']}，读者为 `{reviewed['reader']}`。"
        if 'tp_profile' in v:
            profile=v['tp_profile']
            cycles=profile['cycles']
            steps=sum(c['steps'] for c in cycles)
            different=sum(c['distinct'] for c in cycles)
            equal=sum(c['equal_peak'] for c in cycles)
            note+=(f" [独立 TP2 取样]({profile['scale']}) 共 {steps} 步，{different} 步可排除共用最大尺度，"
                   f"{equal} 步峰值相同。[通信对照]({profile['review']}) 只核每代首次业务 BF16 SUM，"
                   "未确认实际符号或 INT8 传输，未计入双入口通过数。")
        for entry in v.get('measurements',[]):
            sample=entry['samples']
            effect=(f"新增裁剪 {sample['new_clipped']} 个元素" if entry['mode']=='saturation' else
                    f"{sample['packets_with_new_merges']}/{sample['worker_packets']} 份样本出现合码")
            if entry['mode']=='floor_fixed':
                d=sample['fixed']
                effect=(f"两码均在内部且降低一码 {d['down_one']} 个，其中负值可区分向下和向零 {d['negative_floor_not_trunc']} 个")
            elif entry['mode']=='requant':
                d=sample['fixed']
                effect=(f"原码与最近舍入相符且增益后实收变化 {d['gain_changes']} 个，其中非端点 {d['gain_interior']} 个")
            if 'fixed' in sample:
                effect+=f"，固定尺度，实收与 CPU 复算有 {sample['cpu_code_difference']} 个差异"
            effect+=replay_text(sample)
            if 'lower_peak_and_new_merge' in sample:
                effect+=f"，其中 {sample['lower_peak_and_new_merge']} 份同时有请求峰值差异"
            label=entry['numeric'].removesuffix('-numeric.json')
            note+=f" [{label}]({entry['numeric']}) 的 `{entry['public']}` 独立测量中{effect}。"
        history='、'.join(f"`{n}`" for n in v['installed_names'])
        names=str(len(v['installed_names']))+(' · '+history if history else '')
        rows.append(f"|{v['row']}|{names}|{v['legacy_grade']}|{grades or '—'}|{note}|")
    return '\n\n'.join(rows[:4])+'\n\n'+'\n'.join(rows[4:])+'\n'


def audit(folder, additional=(), *, coverage='projection-coverage116.json', judgments=None, independent_reviews=None):
    """Replay the historical floor and only explicitly supplied independent windows."""
    extra={'q4':['qapi59b-cycles.json','qtp64c-tp-entry.json'],
           'v41':['vdpi58b-cycles.json','vtp64-tp-entry.json']}
    for model,receipt in additional:
        need(model in extra and receipt,'BINDING_MODEL')
        extra[model].append(receipt)
    return assemble(folder,prior='causal-inputs.json',coverage=coverage,extra=extra,
                    review='variant-decisions.json',judgments=judgments,independent_reviews=independent_reviews)


def with_artifact(folder, additional, wheel, build_name, install_name, *,
                  coverage='projection-coverage116.json', judgments=None, independent_reviews=None):
    """Join an explicitly selected installation. Leave older reports immutable."""
    from .implementation_map import source_map
    result=audit(folder,additional,coverage=coverage,judgments=judgments,independent_reviews=independent_reviews)
    docs=[]
    for name in (build_name,install_name):
        need(name and Path(name).name==name, 'INSTALL_REPORT')
        result['files'][name]=digest(folder/name)
        docs.append(json.loads((folder/name).read_bytes()))
    root=Path(__file__).resolve().parents[2]
    result['implementation']=source_map(root,wheel,*docs,result)
    result['review_tools']={name:digest(Path(__file__).with_name(name)) for name in
                            ('contract_trace.py','implementation_map.py')}
    if independent_reviews:
        result['review_tools']['installed_receipts.py']=digest(Path(__file__).with_name('installed_receipts.py'))
    return result


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--receipt',nargs=2,metavar=('MODEL','JSON'),action='append',default=[])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--wheel',type=Path)
    parser.add_argument('--coverage',default='projection-coverage116.json')
    parser.add_argument('--judgments',help='Explicit artifact-scoped review file in the reports folder')
    parser.add_argument('--independent-reviews',help='Paired vision and TP observations with manual decisions')
    parser.add_argument('--numeric',action='append',default=[],metavar='RUN',help='Isolated producer sample label')
    parser.add_argument('--tp-profile',action='append',default=[],type=Path,metavar='ARCHIVE_DIR',
                        help='Independent A2 TP2 archive for source and HCCL measurement replay')
    parser.add_argument('--build')
    parser.add_argument('--installed')
    parser.add_argument('--routed-commands',nargs=2,metavar=('MECHANISMS','EXPORT'),
                        help='Optional dedicated W4 mechanism index and installed registry export check')
    args=parser.parse_args()
    identity=args.wheel,args.build,args.installed
    if any(identity) and not all(identity):
        parser.error('use --wheel, --build and --installed together')
    options=dict(coverage=args.coverage, judgments=args.judgments, independent_reviews=args.independent_reviews)
    bundle=(with_artifact(args.folder,args.receipt,*identity,**options) if args.wheel
            else audit(args.folder,args.receipt,**options))
    if args.routed_commands:
        if not args.wheel:
            parser.error('--routed-commands requires --wheel, --build and --installed')
        attach_routed_commands(args.folder,bundle,args.build,*args.routed_commands)
    if args.numeric:
        attach_measurements(args.folder,bundle,args.coverage,args.numeric)
    if args.tp_profile:
        attach_tp_profiles(args.folder,bundle,args.tp_profile)
    # Emit a fresh snapshot. Do not silently invalidate existing ledger hashes.
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'variant-trace.json').write_text(
        json.dumps(bundle,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    for m,data in bundle['scope_by_model'].items():
        (args.output/(m+'-trace.md')).write_text(render(bundle,m),encoding='utf-8')
        print(m,data['summary'])


if __name__=='__main__':
    main()
