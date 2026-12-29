"""Single-entry field validation on an existing, explicitly admitted service.

This tool cannot start a service, approve an operation, clear a hold or restart.
Its CLI path uses the installed wheel. The audit path never opens a socket.
"""
import argparse
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import sys

from dcatpfi_tools.b3_public_names import service_public_names
from dcatpfi_tools.service_install import installed_files
from .archive_protocol import collection_label
from .dedicated_review import require


def collection_row(row):
    """Translate the verified semantic key only for old collection/replay readers."""
    from dcatpfi_tools import service_dedicated_worker as worker
    from fault_injection.b3.service_catalogue import CONTRACTS
    if row['task']!='model.1':
        return row
    name=row['internal']
    require(row.get('role')==CONTRACTS[name].role.key,'STARTUP_ROLE')
    legacy=dict(row,task=collection_label(name) or worker.selected_route(name) or 'q4-combined')
    del legacy['role']
    return legacy


def selected(directory,implementation,version):
    """Both the selected task and the literal registry expansion must be fixed."""
    from dcatpfi_tools import service_dedicated_worker as worker, service_paired_commands as export
    from . import paired_commands
    require(worker.paired_layout()==('q4',2),'COLLECT_PROFILE')
    task=worker.replay(label=True)
    if worker.ep_resident():
        names={export.resident_entry(task)[0]}
        rows=export.records(names,resident_task=task)
    else:
        rows=export.records(set(service_public_names(model='q4')))
    # The installed product resolves absent task selectors. Never set the
    # variable here: doing so can change the set of public names.
    release=worker.selected_service()
    if release:
        require(rows and all(r['task']=='model.1' or (worker._archive.get() is not None and
                r['task']==(collection_label(r['internal']) or worker.selected_route(r['internal'])
                            or 'q4-combined')) for r in rows),'COLLECT_TASK')
        task='model.1'
    else:
        require(rows and all(r['task']==rows[0]['task'] for r in rows),'COLLECT_TASK')
        task=rows[0]['task']
    parsed=paired_commands.read(Path(directory),installed=implementation,records=rows)
    raw=(Path(directory)/'paired.cfe').read_bytes()
    record=(Path(directory)/'commands.json').read_bytes()
    doc=json.loads(record)
    require(raw==export.render(rows) and doc['version']==version and doc['commands']==rows
            and record==(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n').encode(),
            'COLLECT_EXPORT')
    if release:
        rows=[collection_row(r) for r in rows]
    return rows,dict(**({'model_release':release.receipt} if release else {}),task=task,implementation=implementation,version=version,
                     cfe_sha256=sha256(raw).hexdigest(),commands_sha256=sha256(record).hexdigest(),
                     public=sorted(parsed),actions=len(parsed)*3,entry='RESTART_REQUIRED'
                     if worker.ep_resident() else 'DEDICATED',
                     field_elf_proven=False,qualification_granted=False)


def parser():
    cli=argparse.ArgumentParser(allow_abbrev=False,
        epilog='Use check-model --help for separate offline inventory. It cannot select a live service.')
    cli.add_argument('operation',choices=('check','startup','collect','audit','audit-held'))
    cli.add_argument('--export',type=Path,required=True)
    cli.add_argument('--installed',required=True)
    cli.add_argument('--run')
    cli.add_argument('--public')
    cli.add_argument('--program',choices=('dcat','dcatpfi-registry','gdn-preflight'))
    cli.add_argument('--serve-argv',type=Path)
    cli.add_argument('--receipts',type=Path)
    cli.add_argument('--replacement',type=Path)
    cli.add_argument('--output',type=Path,required=True)
    return cli


def launch(args):
    from . import paired_q4
    from vllm.entrypoints.cli.serve import ServeSubcommand,FlexibleArgumentParser
    from vllm.engine.arg_utils import AsyncEngineArgs
    from dcatpfi_tools.service_dedicated import validate
    require(isinstance(args,list) and all(type(a) is str for a in args)
            and args[:2]==['vllm','serve'],'COLLECT_ARGV')
    # Parse only the operator's actual native arguments. Never invoke serve.
    serve=ServeSubcommand()
    root=FlexibleArgumentParser()
    serve.subparser_init(root.add_subparsers())
    opts=root.parse_args(args[1:])
    serve.validate(opts)
    opts.model=opts.model_tag
    cfg=AsyncEngineArgs.from_cli_args(opts)
    paired_q4.configuration(opts,cfg)
    validate(opts)
    return opts,cfg


def startup(view, rows, plan, **expected):
    """Review the immutable startup view only. Never construct a permit or contact a service."""
    from dcatpfi_tools import service_dedicated_worker as worker
    from fault_injection.b3.service_snapshot_ownership import Owners
    from . import paired_combined, paired_q4, paired_text
    from .dedicated_review import check_members
    require(plan['task']=='model.1' and view.get('model_release')==plan['model_release'],
            'STARTUP_RELEASE')
    census=paired_q4.startup([view], **expected)
    owners=Owners.bind(census, view['identity'])
    check_members(view['sites'],owners.members,owners.boots,worker=True)
    scope=set(worker.scope())
    require(len(rows)==len(scope) and {r['internal'] for r in rows}==scope
            and all(set(x['sites'])==scope for x in view['sites']), 'STARTUP_SCOPE')
    entries={}
    for item in rows:
        row=collection_row(item)
        name=row['internal']
        require(row['recovery']=='ONLINE_CHECK_REQUIRED' and not row['target_filter'],
                'STARTUP_STRATEGY')
        local=collection_label(name)
        if local=='visual':
            from dcatpfi_tools.service_replica_target import visual_target
            require(row['task']==local,'STARTUP_ROLE')
            records=[r['sites'][name] for r in view['sites']]
            require(all(r.get('candidate_only') is True and r['reason']=='DP2_READ_ONLY'
                        and 'permit' not in r for r in records),'STARTUP_PATCH')
            ids={x['rank']:x for x in view['identity']}
            site=visual_target(census,ids,dict(zip(owners.members,records,strict=True)),name,
                               software=view['identity'][0]['software']['sha256'])
            site.validate(census)
            roles=[records[0]['role']]
            targets=[site.site]
            missing=[]
        elif local:
            require(row['task']==local,'STARTUP_ROLE')
            from fault_injection.b3.service_cache_replica import ALIAS_NAME
            from fault_injection.b3.service_head_replica import NAMES as HEAD
            # A recognised unavailable role removes the entire operation from
            # the candidate set. Keep the full roster and never issue a partial
            # witness. Unknown reader failures remain hard failures.
            if name==ALIAS_NAME or name in HEAD:
                warm=name==ALIAS_NAME
                reason='ALIAS_LAUNCHER_NOT_LOADED' if warm else 'VOCAB_NORMAL_GATHER_REQUIRED'
                cold=[s['sites'][name] for s in view['sites']]
                refusal=dict(candidate_only=False,reason=reason)
                pending=[r for r,s in zip(owners.members,cold,strict=True) if s==refusal]
                if pending:
                    require(all(s==refusal or (s.get('candidate_only') is True
                            and s.get('reason')=='DP2_READ_ONLY' and 'permit' not in s
                            and s.get('rank')==r and s.get('boot')==boot and paired_text.digest(s.get('witness')))
                            for s,r,boot in zip(cold,owners.members,owners.boots,strict=True)),
                            'STARTUP_CACHE_PENDING' if warm else 'STARTUP_HEAD_MIXED')
                    entries[row['public']]=dict(protocol=local,roles=[],targets=[],
                        status='warmup_pending' if warm else 'not_applicable',
                        recovery=row['recovery'],missing=[dict(reason=reason,ranks=pending)],
                        witnesses={},requires_unarmed_decode=warm)
                    continue
            records=paired_text.discovery([view],owners,name)
            roles=[records[0]['role']]
            from fault_injection.b3.service_catalogue import SAMPLING_NAME
            # Both the sampler and the last-stage head bind once per rank.
            # Head shard and real TP gather are checked by discovery above.
            targets=([records[0]['site']] if name==SAMPLING_NAME or local=='q4-dp-head'
                     else records[0]['dispatch']['paths'])
            missing=[]
        elif worker.selected_route(name):
            from .paired_routes import routing_paths
            require(row['task']==worker.selected_route(name),'STARTUP_ROLE')
            paired_q4.route_scope([view],census,(name,))
            records=[s['sites'][name] for s in view['sites']]
            targets=list(routing_paths(view,name))
            require(targets,'STARTUP_ROUTE_AXIS')
            roles=[records[0]['role']]
            missing=[]
        else:
            if row['operation']['mode']=='previous_scale':
                reason='PREDECESSOR_NO_SEPARATE_SHARED_READER'
                absent=[s['rank'] for s in view['sites'] if
                        s['sites'][name]==dict(candidate_only=False,reason=reason)]
                if absent:
                    require(absent==list(owners.members),'STARTUP_SCALE_MIXED')
                    entries[row['public']]=dict(protocol=row['task'],roles=[],targets=[],
                        status='not_applicable',recovery=row['recovery'],missing=[dict(reason=reason,ranks=absent)],
                        witnesses={},requires_unarmed_decode=False)
                    continue
            records,proof,service=paired_combined.discovery(view,owners,row)
            require(service is not None, 'STARTUP_PLAN')
            roles=list(service.roles)
            targets=proof['scope']
            missing=proof['missing']
        entries[row['public']]=dict(status='ready',protocol=row['task'],roles=roles,targets=targets,
            recovery=row['recovery'],missing=missing,
            witnesses={str(r):s['witness'] for r,s in zip(owners.members,records,strict=True)})
        if local=='q4-dp-head':
            from .paired_head import layout
            entries[row['public']]['vocabulary_groups']=layout(name,records,owners.tp)
    require(len(entries)==len(rows),'STARTUP_PUBLIC')
    ready=sorted(k for k,x in entries.items() if x['status']=='ready')
    # Identity RPC evidence belongs to this exact release. Keep it out of
    # the selectable roster, even when both persistent bindings are complete.
    from fault_injection.b3.service_persistent_spec import PERSISTENT_NAMES, persistent_spec
    contracts=[dict(persistent_spec(n).describe(),state='startup_read_only') for n in PERSISTENT_NAMES]
    require(scope.isdisjoint(PERSISTENT_NAMES),'STARTUP_PERSISTENT_SCOPE')
    readonly=paired_combined.persistent_startup(view,dict(read_only=contracts,
        manifest=plan['model_release']['digest']),census,owners,expected['installed'])
    return dict(members=owners.members,boots=owners.boots,tp=owners.tp,ep=census['ep'],
                persistent_startup=readonly,ready=ready,max_batched_tokens=expected['expected']['max_batched_tokens'],
                entries=entries,write_permitted=False,consumption_proven=False,recovery_proven=False)


def run(ns):
    from dcatpfi_tools import service_dedicated_worker as worker
    from . import paired_q4, paired_text_io
    software=installed_files()
    require(software['sha256']==ns.installed,'COLLECT_INSTALL')
    rows,plan=selected(ns.export,ns.installed,software['version'])
    require(ns.replacement is None or ns.operation=='audit-held','COLLECT_ONLY_HELD')
    if ns.operation=='check':
        require(all(x is None for x in (ns.program,ns.run,ns.public,ns.serve_argv,ns.receipts)),
                'COLLECT_STATIC_ONLY')
        return plan
    if ns.operation=='startup':
        require(plan['task']=='model.1' and ns.receipts and ns.serve_argv and ns.run
                and ns.program is ns.public is None,'STARTUP_ARGUMENTS')
        from fault_injection.b3.service_admission import _unique
        argv=ns.serve_argv.read_bytes()
        opts,cfg=launch(json.loads(argv))
        raw=ns.receipts.read_bytes()
        result=startup(json.loads(raw,object_pairs_hook=_unique),rows,plan,run=ns.run,
                       installed=ns.installed,expected=paired_q4.configuration(opts,cfg))
        return dict(plan,operation=ns.operation,run=ns.run,argv_sha256=sha256(argv).hexdigest(),
                    startup_sha256=sha256(raw).hexdigest(),result=result)
    held=ns.operation=='audit-held'
    if held:
        require(plan['entry']=='RESTART_REQUIRED' and ns.receipts and
                ns.program in ('dcat','dcatpfi-registry'),'COLLECT_HELD')
    else:
        require(plan['entry']=='DEDICATED','COLLECT_RESTART_SEPARATE')
    require(ns.run and ns.public in plan['public'] and ns.serve_argv,'COLLECT_TARGET')
    if ns.operation=='audit':
        require(ns.receipts and ns.program is None,'COLLECT_ARCHIVE')
    elif not held:
        require(ns.receipts is None and ns.program and worker.environment().name==ns.run,
                'COLLECT_LOCAL')
    argv=ns.serve_argv.read_bytes()
    opts,cfg=launch(json.loads(argv))
    case,=[item for item in rows if item['public']==ns.public]
    args=dict(run=ns.run,installed=ns.installed,public=ns.public)
    if held:
        from .paired_hold_review import review
        result=review(ns.receipts,row=case,program=ns.program,run=ns.run,installed=ns.installed,
                      expected=paired_q4.configuration(opts,cfg),replacement=ns.replacement)
    elif ns.operation=='audit':
        require((ns.receipts/'field/commands.json').read_bytes()==(ns.export/'commands.json').read_bytes()
                and (ns.receipts/'field/paired.cfe').read_bytes()==(ns.export/'paired.cfe').read_bytes(),
                'COLLECT_EXPORT_DRIFT')
        result=paired_text_io.replay(ns.receipts,**args,expected=paired_q4.configuration(opts,cfg),
                                    variant=case['internal'],records=rows)
        require(result['cfe_sha256']==plan['cfe_sha256'],'COLLECT_EXPORT_DRIFT')
    else:
        entry=None if ns.program=='gdn-preflight' else ns.program
        result=paired_text_io.run_one(opts,cfg,**args,program=entry)
    return dict(plan,run=ns.run,selected=ns.public,program=ns.program,operation=ns.operation,
                argv_sha256=sha256(argv).hexdigest(),result=result)


def failure(operation,error):
    label=str(error) if isinstance(error,ValueError) else ''
    guard=label if re.fullmatch('[A-Z][A-Z0-9_]{2,79}',label) else None
    if re.fullmatch(r'HEAD_PEER_DELIVERY:[0-9]{1,6}->[0-9]{1,6}',label):
        guard=label
    # Keep the bounded, public diagnostic. Never serialize free-form errors.
    if label.partition(' ')[0] in ('EP_DETAIL_MISSING','EP_DETAIL_TRUNCATED'):
        guard=label.partition(' ')[0]
    advice={'startup':'check_service_generation_and_every_declared_reader',
            'check':'verify_installed_artifact_and_export',
            'collect':'keep_isolated_reconcile_all_workers_before_retry',
            'audit':'verify_original_receipts_and_service_identity',
            'audit-held':'keep_held_verify_original_and_replacement_separately'}
    return dict(failed=True,operation=operation,error=type(error).__name__,reason=guard,
                next_check=advice[operation],qualification_granted=False)


def main():
    if sys.argv[1:2]==['check-model']:
        require(sys.flags.isolated and not os.environ.get('PYTHONPATH'),'COLLECT_CLEAN_RUNTIME')
        # A declaration alone never issues a grant. This independent static
        # check does not open a service or run a command.
        from .projection_manifest import main as preflight
        return preflight(sys.argv[1:])
    opts=parser().parse_args()
    require(sys.flags.isolated and not os.environ.get('PYTHONPATH'),'COLLECT_CLEAN_RUNTIME')
    # Reserve the output name before any calls. Keep a first failure marker.
    with opts.output.open('x',encoding='utf-8') as target:
        try:
            data=json.dumps(run(opts),sort_keys=True,allow_nan=False)
        except BaseException as error:
            json.dump(failure(opts.operation,error),target)
            raise
        target.write(data+'\n')
