"""Reconcile reviewed artifacts for one paired deployment. Never grant a gate.

No product imports from historical wheels, service access or device operations.
Pass reviewed SHA256 values explicitly. One task can reuse a public name in
another task with a different selection or a different recovery contract.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from .inventory import check, sha
from ..service_validation import paired_impact


def _keyed(records):
    result={}
    for r in records:
        key=(r['task'],r['public'])
        check(key not in result,'REPEATED_COMBINATION')
        result[key]=r
    return result


def _equal(a,b):
    # JSON numbers and booleans can compare equal in Python even though
    # the installed contract validates the original scalar types.
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)


def _native(native):
    # These checks belong only to the declared Q4 field reference. The
    # topology of any prior device receipt is independent of these CLI values.
    cfg=native['config']
    argv=native['argv']
    chain=['anomaly_middleware.AnomalyMiddleware','dcatpfi_tools.service_dedicated.Middleware']
    check(type(native['api_count']) is int and native['api_count']==1 and native['tp']==native['dp']==2 and native['ep'] is True
          and cfg['capacity']==32 and cfg['ingress']['cli']==chain
          and cfg['ingress']['outer_to_inner']==chain[::-1]
          and argv[:2]==['vllm','serve'] and '--enforce-eager' in argv
          and '--enable-prefix-caching' in argv and '--no-enable-prefix-caching' not in argv
          and native['service_started'] is False and native['devices_used'] is False,'NATIVE_REFERENCE')


def _mirrors(images,client,binding,impl):
    """Link independently recorded CLI exports and parsed command lines.

    The first image replay passes the subcommand to the parser. The separate
    client also records the executable. Neither run starts a model.
    """
    check(images['installed']==impl and images['commit']==binding['commit'] and
          images['profiles'].keys()==client['checks'].keys() and
          images['devices_used'] is images['field_elf_proven'] is False,'IMAGE_LINKS')
    reports={}
    for stack,p in images['profiles'].items():
        ctl=client['checks'][stack]
        cli=p['cli_export']
        g=p['ingress']
        native=ctl['native']
        check(p['image']==ctl['image'] and cli['installation']==g['installed']==impl and
              cli['wheel']==binding['wheel'] and cli['elf_executed'] is False and
              set(cli['script_owners'])=={'dcat','dcatpfi-registry'} and
              all(v[k] is False for v in (cli,g) for k in
                  ('devices_used','service_started','qualification_granted')),'IMAGE_TOOLCHAIN')
        check(native['mode']=='native' and ctl['checks']['mode']=='check' and
              native['argv']==['vllm',*g['argv']] and _equal(native['config'],g['declared']),
              'NATIVE_COMMAND')
        check(g['synthetic_engine_boundary'] is g['synthetic_companion'] is True
              and g['field_handler_tested'] is False and g['actual_stack'][:2]==[
                  'dcatpfi_tools.service_dedicated_gate.Middleware',g['declared']['ingress']['cli'][0]]
              and g['stream_lease'] is True and g['hold']==503 and g['unauthorized']==403
              and _equal([g['accepted'],g['completed'],g['inflight']],[1,1,0])
              and _equal(g['companion_calls'],[['/v1/chat/completions',1],['/health',1]]),
              'IMAGE_INGRESS')
        tasks=client['windows']['profiles']
        check(len(cli['runs'])==len(tasks) and {x['task'] for x in cli['runs']}==tasks.keys(),
              'IMAGE_EXPORT_SET')
        for export in cli['runs']:
            name=export['task']
            local=tasks[name]
            check(export['argv']==['dcatpfi-registry','export-cfe','--paired-field','--output',name]
                  and type(export['exit']) is int and export['exit']==0 and
                  cli['version']==local['version'] and export['recipes']==len(local['public'])
                  and all(_equal(export[k],local[k]) for k in
                          ('actions','commands_sha256','cfe_sha256')),'IMAGE_CFE')
        reports[stack]=dict(image=p['image'],tasks=len(tasks),actions=sum(x['actions'] for x in cli['runs']),
                            raw_argv_matches=True,synthetic_companion=True,field_handler_tested=False,
                            real_elf_tested=False)
    return reports


def _tasks(binding,impact,client,delta,upgrade):
    issued=paired_impact.verify_exports(binding)
    compared=_keyed(impact['commands'])
    check(issued.keys()==compared.keys() and binding['profile']=='isolated-q4-2x2','SCOPE_KEYS')
    hosts=client['windows']['profiles']
    check(hosts.keys()==delta['tasks'].keys()=={x[0] for x in issued},'TASKS')
    check(set(client['checks'])==set(upgrade['stacks'])=={'q2','q3'},'IMAGE_SET')
    check(len({s['image'] for s in upgrade['stacks'].values()})==len(upgrade['stacks']),'IMAGE_ALIAS')
    for stack,proof in client['checks'].items():
        up=upgrade['stacks'][stack]
        check(proof['image']==up['image'] and up['current']==binding['wheel']
              and up['paired_binding']==upgrade['paired_binding'] and up['devices_used'] is False
              and up['equal_exports_for_stages']==['clean','upgrade','reinstalled']
              and [s['stage'] for s in up['checks']]==['empty','clean','uninstalled','prior',
                  'upgrade','reinstalled','rollback','removed']
              and up['checks'][-1]['files']==0,'UPGRADE_REFERENCE')
        check(hosts.keys()==proof['checks']['profiles'].keys()==up['exports'].keys(),'PROFILE_SET')
        _native(proof['native'])
        for phase in ('native','checks'):
            entry=proof[phase]
            check(entry['client']==client['client']['sha256'] and entry['software']==client['windows']['installed']
                  and not entry['devices_used'] and not entry['service_started']
                  and entry['field_elf_proven'] is False and entry['qualification_granted'] is False,
                  'STATIC_IDENTITY')
    for spec in binding['exports']:
        t=spec['task']
        local=hosts[t]
        replay=delta['tasks'][t]
        entries=spec['commands']
        public=[c['public'] for c in entries]
        check(len(set(public))==len(public) and set(public)==set(replay['cases'])==set(local['public'])
              and len(public)==len(local['public']) and local['task']==t
              and local['implementation']==spec['implementation']==client['windows']['installed']
              and local['version']==spec['version'] and local['actions']==3*len(entries),'PROFILE_EXPORT')
        for stack,up in upgrade['stacks'].items():
            remote=client['checks'][stack]['checks']['profiles'][t]
            check(remote['actions']==local['actions'] and remote['entry']==local['entry']
                  and remote['exit']==0 and up['exports'][t]['exit']==0
                  and up['exports'][t]['recipes']==len(entries),'ACTION_COUNT')
            # paired_accept.main emits a sorted one-line JSON record followed by LF.
            expected=sha((json.dumps(local,sort_keys=True,allow_nan=False)+'\n').encode())
            check(remote['sha256']==expected and local['qualification_granted'] is
                  local['field_elf_proven'] is False,'PROFILE_BYTES')
            for k in ('commands_sha256','cfe_sha256'):
                check(spec[k]==replay[k]==up['exports'][t][k]==local[k],'PROFILE_DIGEST')
        _cases(t,entries,compared,local,replay)
    return issued


def _cases(task,entries,compared,local,replay):
    for cmd in entries:
        item=compared[task,cmd['public']]
        sample=replay['cases'][cmd['public']]
        raw=json.dumps([cmd['dcat'],cmd['registry']],sort_keys=True).encode()
        check(sha(raw)==sample['command_sha256'] and cmd['target_filter']==item['scope']
              and cmd['internal']==item['internal'] and _equal(cmd['operation'],item['identity'])
              and item['parent']['row'] in cmd['rows'],'SCOPE_OR_COMMAND')
        check(cmd['recovery']==item['recovery']==sample['recovery'] and
              cmd['recovery'] in ('RESTART_REQUIRED','BOUNDED_SNAPSHOT','ONLINE_CHECK_REQUIRED'),'RECOVERY_SCOPE')
        if cmd['recovery']=='RESTART_REQUIRED':
            check(local['entry']=='RESTART_REQUIRED' and sample['kind']=='audit-held'
                  and sample['requests'] is None,'RESTART_SCOPE')
        else:
            check(local['entry']=='DEDICATED' and sample['kind']!='audit-held'
                  and sample['requests'],'ONLINE_SCOPE')


def _archive_refs(prior,impact,installed):
    # Reconcile the observed query increments with the original paired
    # reviewer. Keep historical vocabulary joins without waves separate.
    rows=_keyed(impact['commands'])
    claimed=set()
    pairs=Counter()
    unrecorded=Counter()
    for key,item in rows.items():
        for ref in item['receipts']:
            tag=ref['original_join']
            if not tag:
                check('observed' not in ref,'UNPAIRED_COUNTS')
                continue
            run=prior['runs'][tag]
            entry,=[e for e in run['combinations'] if e['public']==item['public']]
            check(tag==run['source'] and key[0]==run['task'] and (tag,key) not in claimed
                  and ref['archive']==run['archive'] and ref['wheel']==run['wheel'],'RUN_JOIN')
            check(item['actual_84'] is None and entry['internal']==item['internal']
                  and _equal(entry['target_filter'],item['scope'])
                  and entry['recipe_row']==item['parent']['row'],'RUN_SCOPE')
            observed_fields={'gain','mode','semantic_version','primitive_id'}
            check(entry['observed'].keys()==entry['compared_to_export'].keys()==observed_fields
                  and observed_fields<=item['identity'].keys(),'RUN_RECIPE')
            for field,observed in entry['observed'].items():
                value=item['identity'][field]
                if observed is None:
                    check(field=='primitive_id' and entry['compared_to_export'][field] is None,
                          'RUN_MISSING_DEFINITION')
                    unrecorded[field]+=1
                else:
                    check(_equal(observed,value) and entry['compared_to_export'][field] is True,
                          'RUN_SEMANTICS')
            claimed.add((tag,key))
            facts=paired_impact.evidence_counts(run,entry,implementation=installed,wheel=impact['wheel'])
            check(_equal(facts,ref['observed']),'ORIGINAL_COUNTS')
            pairs.update((report['program'] for report in entry['cycles']))
    n=sum(len(v['combinations']) for v in prior['runs'].values())
    check(len(claimed)==n and sum(pairs.values())==prior['reviewed_cycles']
          and len({k for _,k in claimed})==prior['reviewed_combinations'],'ORIGINAL_COVERAGE')
    summary=paired_impact.summarize(impact['commands'])
    check(summary==impact['summary'] and len(rows)==prior['combinations']
          and summary['same_installation_blue_only']==prior['current_installation']
          and summary['without_original']==prior['without_prior'],'COMBINATION_TOTALS')
    return dict(unrecorded_fields=dict(unrecorded),endpoint_cycles=dict(pairs),runs=len(prior['runs']),combinations=len(rows),
                by_recovery=dict(Counter(r['recovery'] for r in rows.values())),
                paired_scope_count=prior['reviewed_combinations'],same_install=len(prior['current_installation']),
                historical_only=len(summary['prior_blue_only']),missing=len(prior['without_prior']),
                rows=summary['row_count'],public=summary['public_count'],tasks=summary['task_count'])


INPUTS=('build','provenance','client','delta','upgrade','binding','mechanisms','prior','impact','trace','images')


def reconcile(inputs):
    check(set(inputs)==set(INPUTS),'INPUT_SET')
    data={}
    pins={}
    for key,(f,digest) in inputs.items():
        path=Path(f)
        contents=path.read_bytes()
        check(path.name not in pins and sha(contents)==digest,'INPUT_SHA')
        pins[path.name]=digest
        data[key]=json.loads(contents)
    build,proof,client,delta,upgrade,binding,mechs,prior,impact,trace,images=(data[k] for k in INPUTS)
    wheel=build['sha256']
    impl=client['windows']['installed']
    check(wheel==client['windows']['wheel'] and proof['build_commit']==binding['commit']==build['commit']
          and all(v['wheel']==wheel for v in (proof,delta,upgrade,binding,mechs,impact,prior,images))
          and proof['product_changes'] is False and proof['same_exclusions'] is True,'PRODUCT_IDENTITY')
    check(proof['build_sha256']==inputs['build'][1] and
          proof['client_receipt_sha256']==inputs['client'][1]==delta['client_check']
          and client['windows']['client']==proof['client']['sha256']==client['client']['sha256']==delta['client']
          and delta['installed']==impl and proof['client']['product_included'] is False,'CLIENT_IDENTITY')
    check(proof['differs_from_sealed_client']==[delta['delta']['module']] and
          any(x['path']==delta['delta']['module'] and x['after']==delta['delta']['after']
              and x['sealed_client_sha256']==delta['delta']['prior'] for x in proof['changes']),
          'CLIENT_DELTA')
    check(binding['machine_manifest']['sha256']==inputs['mechanisms'][1]==impact['machine_manifest']
          and upgrade['paired_binding']==prior['binding_sha256']==inputs['binding'][1]
          and impact['inputs']=={Path(inputs[k][0]).name:inputs[k][1] for k in ('binding','prior','trace')},
          'REFERENCE_LINKS')
    for item in (proof,client,delta,upgrade,binding,mechs,prior,impact,images):
        check(item['qualification_granted'] is False and not item.get('actual_84')
              and not item.get('field_elf_proven'),'NOT_A_FIELD_RECEIPT')
    _,coverage=paired_impact.align(trace,mechs)
    check(coverage==impact['coverage'],'LEDGER_DRIFT')
    _tasks(binding,impact,client,delta,upgrade)
    mirrors=_mirrors(images,client,binding,impl)
    counts=_archive_refs(prior,impact,impl)
    published={x['parent']['row'] for x in impact['commands']}
    unbound=set(coverage['q4']['without_named_variant'])
    check(published.isdisjoint(unbound) and published|unbound=={x['row'] for x in mechs['models']['q4']},
          'LEDGER_COUNT')
    return dict(schema='paired-evidence-links.2',mirrors=mirrors,evidence=pins,wheel=wheel,implementation=impl,
                audit_source=sha(Path(__file__).read_bytes()),client=proof['client']['sha256'],
                deployment=binding['profile'],summary=counts,descriptors=coverage['q4'],
                scope='offline_consistency_only',devices_used=False,actual_84=False,
                field_elf_proven=False,qualification_granted=False)


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in INPUTS:
        cli.add_argument('--'+name,required=True,nargs=2,metavar=('FILE','SHA256'))
    cli.add_argument('--output',required=True,type=Path)
    args=cli.parse_args(argv)
    result=reconcile({k:getattr(args,k) for k in INPUTS})
    raw=(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    with args.output.open('xb') as handle:
        handle.write(raw)
    print(sha(raw),args.output.name)


if __name__=='__main__':
    main()
