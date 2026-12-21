"""Compare deployment-specific code in sealed wheels, without importing old code.

The reviewed source paths are candidates only. Service execution, real readers,
the installed field ELF and authorisation still require their own evidence.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json

from .contract_trace import digest, exact_rows, need, unique
from .implementation_map import Index
from .paired_binding import operator_path, starts, state_restore
from .paired_commands import actions
from .paired_scope import attach, model_map
from .receipt_impact import compare, load, symbols, wheels


def read(path):
    return json.loads(path.read_bytes())


def verify_exports(binding):
    rows={}
    for doc in binding['exports']:
        data=doc['literal'].encode()
        actions(data,doc['commands'])
        snapshot={k:v for k,v in doc.items() if k not in ('export','literal','commands_sha256')}
        snapshot['commands']=[]
        for row in doc['commands']:
            key=row['task'],row['public']
            need(key not in rows and key[0]==doc['task'] and not any(row['actual_84'].values()),
                 'PAIRED_SCOPE_DUPLICATE_OR_PROMOTED')
            rows[key]=row
            snapshot['commands'].append({k:v for k,v in row.items()
                if k not in ('actual_84','contract','historical_only','reviewed_methods')})
        raw=(json.dumps(snapshot,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n').encode()
        need(sha256(raw).hexdigest()==doc['commands_sha256'] and
             sha256(data).hexdigest()==doc['cfe_sha256']==doc['export']['cfe_sha256'] and
             doc['profile']==binding['profile'],'PAIRED_EXPORT_DRIFT')
    need(starts(binding['exports'])==binding['planning'],'PAIRED_PLAN_DRIFT')
    return rows


def align(trace,manifest):
    """A matching version string alone does not establish descriptor continuity."""
    coverage={}
    tables={}
    for model,table in trace['scope_by_model'].items():
        old=exact_rows(table['rows'],'OLD_ROWS')
        current=exact_rows(manifest['models'][model],'BUILD_ROWS')
        variants=unique(trace['implementation']['by_model'][model],lambda v:v['internal'],'OLD_VARIANT')
        seen={}
        for number,row in current.items():
            for v in row['variants']:
                name=v['name']
                ref=variants.get(name)
                need(ref is not None and name not in seen and ref['row']==number
                     and ref['reviewed_descriptor_sha256']==v['descriptor'] and
                     all(ref[k]==v[k] for k in ('primitive_id','semantic_version','public')),
                     'REVIEW_DESCRIPTOR_DRIFT')
                declared=old[number]['current_descriptors'][v['public']]
                need(declared['name']==name and declared['row']==number and
                     all(declared[k]==v[k] for k in ('primitive_id','semantic_version','mode')),
                     'LEDGER_IDENTITY')
                seen[name]=(row,v,declared)
        need(seen.keys()==variants.keys(),'INCOMPLETE_VARIANT_LINK')
        tables[model]=seen
        coverage[model]=dict(rows=len(current),matching_descriptors=len(seen),
            without_named_variant=sorted(i for i,r in current.items() if not r['variants']))
    return tables['q4'],coverage


def history(rows,prior):
    """Join an extra archive only on its own task, public key, wheel and archive."""
    associations=defaultdict(dict)
    for key,row in rows.items():
        for ref in row['historical_only']:
            ids=ref['archive'],ref['wheel']
            need(ids not in associations[key] and ref['matching_version'] is not False and
                 ref.get('same_declared_filter',True) and ref.get('same_address_scope',True),
                 'PRIOR_SCOPE_DRIFT')
            associations[key][ids]=dict(archive=ids[0],wheel=ids[1],source=ref['source'],
                topology=ref['topology'],version=ref['semantic_version'],original_join=None)
    missing=set()
    for source,run in prior['runs'].items():
        ids=run['archive'],run['wheel']
        need(source==run['source'] and not run['actual_84'] and not run['qualification_granted']
             and not run['field_elf_proven'],'UNVERIFIED_ORIGINAL')
        for entry in run['combinations']:
            key=run['task'],entry['public']
            op=rows[key]['operation']
            observed=entry['observed']
            need(entry['internal']==rows[key]['internal'] and
                 entry['target_filter']==rows[key]['target_filter'] and
                 all(observed[k]==op[k] and type(observed[k]) is type(op[k])
                     for k in ('mode','gain','semantic_version')) and
                 observed['primitive_id'] in (None,op['primitive_id']),'ORIGINAL_OPERATION')
            rec=associations[key].setdefault(ids,dict(archive=ids[0],wheel=ids[1],source=source,
                    version=None,original_join=None))
            need(rec['original_join'] is None and rec['version'] in (None,observed['semantic_version'])
                 and rec['source']==source,'ORIGINAL_IDENTITY')
            rec.update(version=observed['semantic_version'],original_join=source,
                       primitive_id_observed=observed['primitive_id'] is not None)
            if not rec['primitive_id_observed']:
                missing.add(source)
    need(sorted([list(k) for k in rows.keys()-associations.keys()])==prior['without_prior']
         and len(associations)==prior['with_prior'] and len(rows)==prior['combinations'] and
         all(r['version']==rows[key]['operation']['semantic_version']
             for key,refs in associations.items() for r in refs.values()),'UNRESOLVED_ORIGINAL')
    return associations,sorted(missing)


def verified_symbols(stream,files,locations):
    found=symbols(stream,files,locations)
    for name,info in locations.items():
        candidate=found[name]
        need(candidate['status']=='found' and all(info[k]==candidate[k] for k in ('sha256','first','last')),
             'INDEX_DRIFT:'+name)


def review_wheels(files,refs,definitions,artifacts):
    """Compare each old wheel once. Keep file drift even for identical functions."""
    results={}
    for wheel,path in sorted(artifacts.items()):
        stream,other=load(path,wheel)
        selection={k:definitions[k] for k in sorted(refs[wheel])}
        diff=compare(files,other,selection,symbols(stream,other,selection))
        # The full file delta is reproducible from the two named immutable
        # wheels. Store its digest plus the files involved in this comparison.
        selected={v['file'] for v in selection.values()}
        selected.update(k for k in diff['files'] if k.startswith('.dist-info/') or k.endswith('.json'))
        file_delta=json.dumps(diff['files'],sort_keys=True,separators=(',',':')).encode()
        results[wheel]=dict(file=path.name,changed_files=len(diff['files']),
            all_changes_sha256=sha256(file_delta).hexdigest(),
            relevant_files={k:v for k,v in diff['files'].items() if k in selected},
            changed_symbols={k:v for k,v in diff['symbols'].items() if v['status']!='same_module'},
            totals=dict(Counter(v['status'] for v in diff['symbols'].values())))
    return results


def component_deltas(groups,changes):
    result={}
    for part,names in groups.items():
        counts=Counter(changes.get(name,{}).get('status','same_module') for name in names)
        result[part]=dict(counts)
    return result


# The RESTORE group is intentionally independent of arithmetic and command
# spelling. A successful switch is insufficient evidence of rollback.
_RESTORE=('~dedicated:require_idle ~dedicated:require_releasable ~dedicated:check_recovery_group '
          '~dedicated:release_decision ~dedicated:PairedControl.cache_ready '
          '~dedicated_worker:transition ~dedicated_worker:ready')
_CONTROLLER=('~dedicated:PairedControl.__init__ ~dedicated:PairedControl.rpc '
             '~dedicated:PairedControl.inspect ~dedicated:worker_rows ~dedicated:start')


def control_paths(index,binding):
    # Isolate the new offline export selector from control methods available
    # in previous releases. Neither category may be treated as live evidence.
    exports=index.references('~paired_commands:_selection ~paired_commands:_record '
                             '~paired_commands:render ~paired_commands:records')
    protected=index.references(_RESTORE)
    controller=sorted((set(binding['common'])-set(exports))|set(index.references(_CONTROLLER)))
    return dict(controller=controller,recovery=protected,command_export=exports)


def partition(row, index):
    # Proof anchors can overlap the code that delivered the operand. Keep that
    # overlap explicit: identical scalar code says nothing about the consumer.
    task=row['task']
    mode=row['operation']['mode']
    if task in ('q4-dp-persistent','q4-dp-scales'):
        return index.references('projection_snapshots:SnapshotSet.capture projection_snapshots:SnapshotSet.restore '
                                'projection:PersistentOperands.verify_undo projection:PersistentOperands.restore '
                                'qsa_replicas:verify_copies qsa_replicas:snapshot_copies')
    if task in ('q4-ep-resident-codes','q4-ep-resident-scales'):
        return index.references('~ep_resident:Resident.stop ~dedicated:PairedControl.terminal_columns '
                                '~resident_recheck:verify_origin ~resident_recheck:compare_start '
                                '~resident_recheck:checked_fields')
    if mode=='vocabulary_int8':
        return index.references('head_replica:_Lease.restore vocabulary_ops:VocabularyPatch.restore')
    if mode=='tail_column':
        return index.references('tail:TailLease.call')
    if mode=='alias_lost_update':
        return index.references(state_restore(index))
    if mode=='previous':
        return index.references('expert_packets:previous_call' if task=='q4-ep-stack'
                                else '!quant_squeeze_join:invoke_qmm')
    return []


# EP2 and EP4 do not enter the same callbacks. A method present in a
# wheel can be inactive for the topology actually observed in an archive.
def stack_paths(index):
    shared=index.references(
        'expert_binding:GroupedBinding.step ~ep_temporary:PacketSession.attach '
        '~ep_temporary:PacketSession.detach ~ep_temporary:PacketSession.packet_details '
        '~ep_temporary:LayerSession.report expert_layers:encode_layers '
        '~ep_scale:LayerHooks.visit ~ep_temporary:PacketSession.begin '
        '~ep_temporary:StepPages.publish ~ep_temporary:StepPages.consume '
        'expert_layers:decode_layers expert_layers:layer_packets expert_join:source_records '
        'expert_join:summarize')
    blue=index.references(
        '~ep_scale:LayerHooks.bind_layers ~ep_temporary:PacketSession.source '
        '~ep_temporary:LayerSession.select ~ep_temporary:PacketSession.gather '
        '~ep_scale:ExpertScaleSession.gather '
        '~ep_temporary:PacketSession.dispatch ~ep_temporary:PacketSession.finish '
        '~ep_scale:ExpertScaleSession.selection ~ep_scale:ExpertScaleSession.finish '
        '~ep_scale:GatherReads.dispatch')
    target=index.references('~ep_stack_call:ColumnLayerSession.source ~ep_route_call:GatherEdges.bind_mlp '
                            '~ep_wire:_reports ~ep_wire:segments ~ep_wire:read_pages')
    return dict(stack_shared=shared,blue_tp1=blue,field_tp_columns_wire=target)


def assessment(groups,changes):
    result=component_deltas(groups,changes)
    return {'counts':result, 'review':sorted(k for k,v in result.items() if set(v)-{'same_module'})}


def _ordered_teams(run):
    # The serialized waves have no rank field. Each value is assigned by the
    # startup roster, in engine and TP-slot order. Sorting would lose ownership.
    members,teams,ep=run['members'],run['tp'],run['ep']
    flat=[r for team in teams for r in team]
    need(members and all(type(r) is int and r>=0 for r in members+flat)
         and all(teams) and flat==members and len(set(members))==len(members)
         and len(members)==len(run['boots'])==len(set(run['boots']))==len(ep),'PRIOR_TEAMS')
    by_rank=dict(zip(members,ep,strict=True))
    for rank,group in by_rank.items():
        if group is None:
            continue
        need(group and rank in group and len(set(group))==len(group)
             and all(type(peer) is int and peer in by_rank and by_rank[peer]==group
                     for peer in group),'PRIOR_EP')
    return teams


def _increments(waves,teams):
    """Index cumulative report differences. A query interval is not a request or a forward."""
    columns=('attempts','hits','skips','failed','consumed','readers')
    groups=[]
    start=0
    for team in teams:
        evidence=[]
        for slot,rank in enumerate(team,start):
            last=dict.fromkeys(columns,0)
            hits,consumption=[],[]
            for i,wave in enumerate(waves):
                now=wave[slot]
                need(all(type(now[k]) is int and now[k]>=last[k] for k in columns)
                     and now['failed']==0 and now['attempts']==now['hits']+now['skips'],'PRIOR_COUNTS')
                if now['hits']>last['hits']:
                    hits.append(i)
                if now['consumed']>last['consumed']:
                    consumption.append(i)
                last=now
            evidence.append(dict(rank=rank,hit_queries=hits,consumption_queries=consumption))
        groups.append(evidence)
        start+=len(team)
    return groups


def evidence_counts(run,entry,*,implementation,wheel):
    """Keep the two entry points and the original member order. No inferred hits."""
    ranks=run['members']
    teams=_ordered_teams(run)
    same=run['software']==implementation and run['wheel']==wheel
    need(run['same_installation'] is same,'PRIOR_INSTALLED')
    by_entry=unique(entry['cycles'],lambda c:c['program'],'DUPLICATE_ENTRY')
    need(set(by_entry)=={'dcat','dcatpfi-registry'},'PRIOR_PROGRAMS')
    endpoints={}
    for name,cycle in by_entry.items():
        need(cycle['audit'] is True and cycle['bytes_verified'] is True and cycle['waves'] and
             all(len(wave)==len(ranks) for wave in cycle['waves']),'PRIOR_MEMBERS')
        last=cycle['waves'][-1]
        increments=_increments(cycle['waves'],teams)
        endpoints[name]=dict(generation=cycle['generation'],prefix=cycle['source_prefix'],
                             final_query=last,queries=len(cycle['waves']),audit=cycle['audit'],
                             tp_query_increments=increments)
    return dict(same_installation=same,service=run['service'],members=ranks,tp=teams,ep=run['ep'],
                api_count=run['api_count'],endpoints=endpoints,
                readers_declared=entry['reader_contract'],review_sha256=run['review_sha256'])


def summarize(commands):
    def key(item):
        return [item['task'],item['public']]
    fresh=[]
    old=[]
    missing=[]
    # Rows overlap tasks. One demonstrated scope must never upgrade another.
    scopes=defaultdict(Counter)
    for item in commands:
        if not item['receipts']:
            missing.append(key(item))
            status='no_receipt'
        elif any(ref.get('observed',{}).get('same_installation') for ref in item['receipts']):
            fresh.append(key(item))
            status='same_installation'
        else:
            old.append(key(item))
            status='prior_only'
        scopes[item['parent']['row']][status]+=1
    row_scopes=[dict(row=row,combinations=sum(stats.values()),same_installation=stats['same_installation'],
                     prior_only=stats['prior_only'],no_receipt=stats['no_receipt'])
                for row,stats in sorted(scopes.items())]
    return dict(same_installation_blue_only=fresh,prior_blue_only=old,without_original=missing,
                row_scopes=row_scopes,
                associations=sum(len(t['receipts']) for t in commands),
                task_count=len({x['task'] for x in commands}),public_count=len({x['public'] for x in commands}),
                row_count=len({x['parent']['row'] for x in commands}))


def report(root,artifacts,trace_file,binding_file,original_file,*,wheel_roots,expected):
    """Inputs are pinned by an independent review. Output is advisory and offline."""
    root=Path(root)
    receipts=binding_file.parent
    paths=[trace_file,binding_file,original_file]
    need({f.name:digest(f) for f in paths}==expected and len(expected)==len(paths),'REVIEW_INPUT_DRIFT')
    trace,binding,prior=map(read,paths)
    path=artifacts/'mechanisms.json'
    m=read(path)
    wheel=binding['wheel']
    need(m['scope']=='build_sources_only' and binding['schema']=='paired-source-join.1'
         and prior['schema']=='paired-original-receipts.1' and prior['binding']==binding_file.name
         and prior['binding_sha256']==expected[binding_file.name] and prior['wheel']==m['wheel']==wheel
         and digest(path)==binding['machine_manifest']['sha256']
         and digest(receipts/'causal-inputs.json')==m['inputs']
         and not trace['candidate_frozen'] and not binding['actual_84'] and
         not any(source['qualification_granted'] for source in (trace,binding,prior,m)),
         'INPUT_SCOPE')
    for link in (trace['files'],binding['prior'],{k:v['review_sha256'] for k,v in prior['runs'].items()}):
        for k,v in link.items():
            need(Path(k).name==k and digest(receipts/k)==v,'PRIOR_DIGEST:'+k)
    tools={}
    for name,old in trace['review_tools'].items():
        new=digest(root/'tools/service_validation'/name)
        if new!=old:
            tools[name]=dict(before=old,after=new)
    rows=verify_exports(binding)
    versions={e['implementation'] for e in binding['exports']}
    need(len(versions)==1,'MIXED_INSTALLATION')
    installed,=versions
    descriptors,coverage=align(trace,m)
    receipts_by_key,missing=history(rows,prior)
    current=read(artifacts/'build.json')
    need(current['sha256']==wheel and current['commit']==binding['commit'],'CURRENT_WHEEL')
    stream,files=load(artifacts/current['wheel'],wheel)
    paths_by_wheel=defaultdict(set)
    commands=[]
    with ZipFile(stream) as release:
        index=Index(root,release)
        common=control_paths(index,binding)
        mapping=model_map(release)
        for (task,public),row in sorted(rows.items()):
            recipe=operator_path(index,m,row)
            recipe['local_recovery']=partition(row,index)
            recipe['topology_specific']=stack_paths(index) if task=='q4-ep-stack' else {}
            op=row['operation']
            source=descriptors.get(row['internal'])
            if source:
                origin,v,d=source
                need(origin['row'] in row['rows'] and v['public']==public and
                     all(op[k]==d[k] and type(op[k]) is type(d[k]) for k in
                         ('primitive_id','mode','semantic_version','gain')),'RECIPE_DESCRIPTOR')
                parent=dict(row=origin['row'],descriptor=v['descriptor'],consumer_role=v['consumer_role'],
                            semantic_site=origin['semantic_site'],attributes=v['attributes'])
            else:
                need(recipe['kind']=='packed_w4_codes','UNKNOWN_DEDICATED_VARIANT')
                origin,=[r for r in m['models']['q4'] if r['row']==2]
                parent=dict(row=2,descriptor=None,consumer_role=op['calculation']['reader'],
                            semantic_site=origin['semantic_site'],attributes=origin['attributes'])
            key=task,public
            refs=list(receipts_by_key.get(key,{}).values())
            for ref in refs:
                if ref['original_join']:
                    run=prior['runs'][ref['original_join']]
                    entry,=[v for v in run['combinations'] if v['public']==public]
                    ref['observed']=evidence_counts(run,entry,implementation=installed,wheel=wheel)
                paths_by_wheel[ref['wheel']].update(
                    *common.values(),recipe['calculation'],recipe['context'],recipe['local_recovery'],
                    *recipe['topology_specific'].values())
            commands.append(dict(task=task,public=public,internal=row['internal'],scope=row['target_filter'],
                                 recovery=row['recovery'],identity=op,parent=parent,sources=recipe,
                                 receipts=refs,actual_84=None))
    definitions={}
    for table in (m['functions'],binding['functions'],index.functions):
        for name,f in table.items():
            need(definitions.setdefault(name,f)==f,'DIVERGING_SOURCE:'+name)
    verified_symbols(stream,files,definitions)
    wheels_by_id=wheels(wheel_roots,set(paths_by_wheel))
    details=review_wheels(files,paths_by_wheel,definitions,wheels_by_id)
    for row in commands:
        recipe=row['sources']
        for ref in row['receipts']:
            changes=details[ref['wheel']]['changed_symbols']
            ref['delta']=assessment(dict(computation=recipe['calculation'],context=recipe['context'],
                                         local_recovery=recipe['local_recovery'],**common,
                                         **recipe['topology_specific']),changes)
    summary=summarize(commands)
    need(summary['same_installation_blue_only']==prior['current_installation'] and
         summary['without_original']==prior['without_prior'],'PRIOR_TOTALS')
    projections=attach(receipts,m,commands,rows,mapping)
    names={r['internal'] for r in commands}
    return dict(schema='paired-impact.1',scope='static_review_not_dispatch',wheel=wheel,
        machine_manifest=digest(path),inputs=expected,coverage=coverage,summary=summary,
        projection_scope=projections,previous_review_tools_changed=tools,previous_receipts_without_primitive_id=missing,
        unexported=sorted(descriptors.keys()-names),extra_dedicated=sorted(names-descriptors.keys()),
        common=common,candidate_functions=definitions,artifacts=details,commands=commands,
        devices_used=False,actual_84=False,field_elf_proven=False,qualification_granted=False)

def _persistent_startup(view, checked, census, owners, implementation):
    """Replay the additional identity reports. A missing historical section supplies no bindings."""
    from dcatpfi_tools import service_combined
    expected = {e['name']: e for e in checked['read_only'] if e['state'] == 'startup_read_only'}
    if 'persistent_startup' not in view:
        return dict(recorded=False, by_name={n: dict(binding=None, executable=False,
                    reason='STARTUP_NOT_RECORDED') for n in expected})
    receipt = view['persistent_startup']
    manifest = checked['manifest']
    need(expected and type(receipt) is dict and receipt.get('schema') == 'persistent-startup.1'
         and receipt.get('run') == owners.service and receipt.get('api_boot') == view['api_boot']
         and receipt.get('implementation') == implementation and receipt.get('manifest') == manifest
         and receipt.get('executable') is False and receipt.get('restart_authorized') is False,
         'PERSISTENT_STARTUP_IDENTITY')
    workers = receipt.get('workers')
    need(type(workers) is list and len(workers) == len(owners.members)
         and all(type(w) is dict and w.keys() == expected.keys() for w in workers),
         'PERSISTENT_STARTUP_ROSTER')
    summaries = {}
    for name, contract in expected.items():
        rows = [w[name] for w in workers]
        for row, identity in zip(rows, view['identity'], strict=True):
            need(type(row) is dict and type(row.get('rank')) is int and row['rank'] == identity['rank']
                 and row.get('boot') == identity['boot'], 'PERSISTENT_STARTUP_MEMBER')
            if 'reason' in row:
                need(row.keys() == {'rank', 'boot', 'reason'} and type(row['reason']) is str
                     and row['reason'], 'PERSISTENT_STARTUP_REASON')
                continue
            need(row.get('name') == name and row.get('run') == owners.service
                 and type(row.get('engine')) is int and row['engine'] == identity['replica']['engine']
                 and row.get('projection_inventory', {}).get('manifest') == manifest
                 and set(row.get('sites', {})) == {contract['routed']['name']},
                 'PERSISTENT_STARTUP_SITE')
        summary = service_combined.assess_persistent(rows, owners, view['identity'], census, name)
        need(summary['recovery'] == contract['recovery'] and all(summary[k] is False for k in
             ('calls_observed', 'restart_authorized', 'executable', 'qualification_granted',
              'counts_as_online_clean')), 'PERSISTENT_STARTUP_POLICY')
        if any('reason' in r for r in rows):
            need('binding' not in summary, 'PERSISTENT_STARTUP_INCOMPLETE')
        else:
            # assess_persistent runs the same all-member W8/W4 preflight as the live controller.
            need(summary.get('binding') and summary.get('manifest') == manifest
                 and summary.get('version') == contract['linear']['version'], 'PERSISTENT_STARTUP_PROOF')
        summaries[name] = summary
    return dict(recorded=True, by_name=summaries)


def _startup_binding(checked, entry, owners, identities, records):
    """A missing branch is never evidence that its reader was fused."""
    from inspect import signature
    from fault_injection.b3 import service_combined_scope as scope
    from fault_injection.b3.environment import fingerprint

    name = entry['command']['internal']
    members = tuple(zip(owners.members, owners.boots, strict=True))
    need(len(records) == len(members) and all(
        isinstance(r, dict) and r.get('site') == entry['site'] and r.get('name') == name
        and type(r.get('rank')) is int and (r['rank'], r.get('boot')) == member
        and r.get('reason') == 'ValueError SERVICE_READ_ONLY'
        and r.get('witness') and r['witness'] == r.get('binding')
        for r, member in zip(records, members, strict=True)), 'COMBINED_DISCOVERY')
    compiler = getattr(scope, 'service_plan', None)
    profiled = callable(compiler) and 'profile' in signature(compiler).parameters
    # combined_export has independently verified the full layer axis and both
    # reader families against the installed declaration. Only the new ABI can
    # prove a fourth-slice exclusion. Legacy receipts require both branches.
    declared = next(t['layers'] for t in checked['targets'] if t['role'] == 'qkv')
    exclusions = records[0].get('excluded_pairs', [])
    need(type(exclusions) is list and (profiled or not exclusions)
         and all(r.get('excluded_pairs', []) == exclusions for r in records)
         and all(type(x) is dict and type(x.get('layer')) is int for x in exclusions),
         'COMBINED_STARTUP_EXCLUSIONS')
    omitted = [x['layer'] for x in exclusions]
    need(omitted == sorted(set(omitted)) and set(omitted) <= set(declared), 'COMBINED_STARTUP_EXCLUSIONS')
    visible = set(declared) - set(omitted)
    roles = tuple(k for k in checked['branches'] if k != 'qsa' or visible)
    need(all((r.keys() & checked['branches'].keys()) == set(roles)
             and all(isinstance(r[k], dict) and isinstance(r[k].get('ticket'), str) and r[k]['ticket']
                     for k in roles)
             and len({r[k]['ticket'] for k in roles}) == len(roles)
             for r in records), 'COMBINED_STARTUP_BRANCHES')
    # Validate the actual split widths, physical paths, shard owners and
    # ticket witnesses on all Workers before accepting a reduced scope.
    proof = scope.preflight(records, owners, identities, name)
    if profiled:
        from .paired_combined import projection_axis
        profile = identities[0]['profile']
        need(profile == 'q4' and all(x['profile'] == profile for x in identities), 'COMBINED_PROFILE')
        model = scope.installed()[1]['models'][profile]
        projection_axis(records, declared, entry['command']['operation']['mode'], model=model)
    need(sorted(pair['layer'] for pair in proof['scope']['qsa']) == sorted(visible),
         'COMBINED_STARTUP_COVERAGE')
    if compiler is not None:
        plan = compiler(name, owners, records, **({'profile': profile} if profiled else {}))
        targets = tuple(fingerprint((r['binding'], tuple(r[k]['ticket'] for k in roles))) for r in records)
        need(plan.name == name and plan.version == proof['version'] and plan.policy == entry['recovery']
             and plan.service == owners.service and plan.members == members
             and plan.roles == roles and plan.targets == targets, 'COMBINED_STARTUP_PLAN')
    return proof


def _check_layout(layout, site, unit):
    """One boot, one physical inventory. Only producers may use joint readers."""
    fused = site.get('fused_pairs', [])
    excluded = site.get('excluded_pairs', [])
    physical = site['prefix'], sorted([*excluded, *fused], key=lambda p: p['layer'])
    need(layout.setdefault('physical', physical) == physical, 'COMBINED_STARTUP_LAYOUT')
    if unit == 'producer':
        need(layout.setdefault('producers', fused) == fused, 'COMBINED_STARTUP_PRODUCERS')
    else:
        need(unit == 'borrowed_input' and not fused, 'COMBINED_STARTUP_BORROWED')


def combined_review(directory, *, implementation, version, manifest, selector, plan='contract.1',
                    startup=None, serve_argv=None, run=None):
    """Check one installed export and, optionally, its unarmed start-0 record."""
    from .paired_binding import combined_export
    checked = combined_export(directory, implementation=implementation, version=version,
                              manifest=manifest, selector=selector, plan=plan)
    result = dict(schema='paired-combined-impact.1', declaration=checked, startup=None,
                  calls_observed=False, control_enabled=False, devices_used=False,
                  recovery_proven=False, field_elf_proven=False, qualification_granted=False)
    if startup is None and serve_argv is None and run is None:
        return result

    import os
    from fault_injection.b3.service_admission import _unique
    from fault_injection.b3.service_snapshot_ownership import Owners
    from . import paired_accept, paired_q4
    need(startup is not None and serve_argv is not None and run
         and os.environ.get('DCAT_DISCOVERY_RUN_ID', run) == run, 'COMBINED_RUN')
    raw, argv = Path(startup).read_bytes(), Path(serve_argv).read_bytes()

    def unarmed(items):
        # Check every object, including incomplete branches not replayed by preflight.
        record = _unique(items)
        need('permit' not in record, 'COMBINED_STARTUP_PERMIT')
        return record

    view = json.loads(raw, object_pairs_hook=unarmed)
    expected = paired_q4.configuration(*paired_accept.launch(json.loads(argv)))
    census = paired_q4.startup([view], run=run, installed=implementation, expected=expected)
    owners = Owners.bind(census, view['identity'])
    names = {e['command']['internal'] for e in checked['entries']}
    need(all(set(r['sites']) == names for r in view['sites']), 'COMBINED_STARTUP_ROSTER')
    bindings = {}
    layout = {}
    for entry in checked['entries']:
        row = entry['command']
        name = row['internal']
        records = [r['sites'][name] for r in view['sites']]
        proof = _startup_binding(checked, entry, owners, view['identity'], records)
        _check_layout(layout, records[0], entry['unit'])
        need(proof['manifest'] == manifest and proof['recovery'] == entry['recovery']
             and proof['service'] == run and proof['version'] == row['operation']['semantic_version'],
             'COMBINED_STARTUP_CONTRACT')
        bindings[name] = proof
    need(len({b['placement'] for b in bindings.values()}) == 1, 'COMBINED_PLACEMENT')
    result['startup'] = dict(run=run, sha256=sha256(raw).hexdigest(), argv_sha256=sha256(argv).hexdigest(),
                             tp=owners.tp, ep=owners.ep, boots=owners.boots, bindings=bindings,
                             api_boot=view['api_boot'], implementation=implementation, manifest=manifest,
                             persistent_startup=_persistent_startup(view, checked, census, owners, implementation))
    return result


def _combined_cli(argv):
    import argparse
    from .paired_binding import COMBINED_REVIEWS
    cli = argparse.ArgumentParser(description=combined_review.__doc__, allow_abbrev=False)
    cli.add_argument('--plan', choices=tuple(COMBINED_REVIEWS), default='contract.1',
                     help='Reviewed deployment policy. contract.1 is the historical preflight-only interface.')
    cli.add_argument('--selector', required=True, choices=('unset', 'q4-combined'))
    cli.add_argument('--export', type=Path, required=True)
    cli.add_argument('--installed', required=True)
    cli.add_argument('--version', required=True)
    cli.add_argument('--manifest', required=True)
    cli.add_argument('--startup', type=Path)
    cli.add_argument('--serve-argv', type=Path)
    cli.add_argument('--run')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args(argv)
    data = combined_review(args.export, implementation=args.installed, version=args.version, plan=args.plan,
                           manifest=args.manifest, selector=None if args.selector == 'unset' else args.selector,
                           startup=args.startup, serve_argv=args.serve_argv, run=args.run)
    _write_review(args.output, data)


def main(argv=None):
    """Recreate one offline comparison. SHA inputs come from the review record."""
    import argparse
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['combined-v1']:
        return _combined_cli(argv[1:])
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
          epilog='For one installed Qwen4 export use combined-v1 --help (separate from the historical review).')
    cli.add_argument('--artifacts',required=True,type=Path)
    cli.add_argument('--wheel-root',required=True,action='append',type=Path)
    for key in ('trace','binding','originals'):
        cli.add_argument('--'+key,nargs=2,metavar=('FILE','SHA256'),required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args(argv)
    docs=(args.trace,args.binding,args.originals)
    paths=[Path(f).resolve(strict=True) for f,_ in docs]
    need(len({p.parent for p in paths})==1,'MIXED_RECEIPT_ROOT')
    pins={Path(f).name:h for f,h in docs}
    data=report(Path(__file__).resolve().parents[2],args.artifacts,*paths,
                wheel_roots=args.wheel_root,expected=pins)
    _write_review(args.output, data)


def _write_review(output, data):
    raw=(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    with output.open('xb') as stream:
        stream.write(raw)
    print(sha256(raw).hexdigest(),output.name)


if __name__=='__main__':
    main()
