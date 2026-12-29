"""Reconcile an isolated routed INT4 code or scale activation and a held stop.

Offline only. The two front ends must exercise distinct service incarnations.
No grant, restart, release, or automatic qualification is issued here.
"""
from dataclasses import replace
from hashlib import sha256
import json

from dcatpfi_tools.service_ep_commit import ColumnCommit
from dcatpfi_tools.service_ep_resident import FILTER, POLICY, SCALE_NAME, W4_CODE, review_sites
from dcatpfi_tools.service_replica_target import ExpertWriteGroup
from dcatpfi_tools.service_transition_evidence import Transition
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_snapshot_ownership import Owners
from .dedicated_review import check_apis, check_held_stop, check_members, require, review_calls


def _match(actual,expected,label):
    require(fingerprint(actual)==fingerprint(expected),label)


def _check_stages(apis,owners,ev,ctx,selection,permit,variant):
    active=ctx.action=='enable'
    key=[ctx.service,ctx.owner,ctx.generation,variant]
    require(ev['name']==variant and ev['profile']=='exclusive-q4'
            and ev['site']==selection['site'] and ev['started_inflight']==0
            and ev['engines']==apis[0]['frontend']['engines']
            and not {'rolled_back','no_write','first_refusal','prefix_disabled',
                     'unverified_replies','allocation_budget','remaining_budget'}.intersection(ev),
            'COLUMN_CONTROL')
    _match(ev['stamp'],ctx.stamp(),'COLUMN_STAMP')
    if active:
        review_calls(ev['calls'],budget=True,profile='q4',prefix_enabled=True)
        admitted=check_apis(ev,apis,ctx.service)
        labels=('drained','prepared','applied','attached','verify')
    else:
        admitted=check_held_stop(ev,apis,ctx.service)
        labels=('drained','applied')
    ready=ev['prepared_workers']
    check_members(ready,owners.members,owners.boots,worker=True)
    for i,row in enumerate(ready):
        require(row['run']==ctx.service and row['engine']==i//len(owners.tp[0])
                and row['stage']=='status' and row['synchronized'] is True
                and row['binding']==(None if active else key)
                and row['encoder']['request_inputs']==0,'COLUMN_PREPARE')
    for label in labels:
        rows=ev[label]
        owners.phase(rows,stage=label,operation=ev['operation'],stamp=ctx.stamp())
        armed=label in ('attached','verify') if active else label=='drained'
        for row in rows:
            require(row['site']==selection['site'] and row['name']==variant
                    and type(row['encoder']['request_inputs']) is int
                    and row['encoder']['request_inputs']==0 and row['binding']==(key if armed else None)
                    and not row.get('partial_write'),'COLUMN_WORKER')
            if active:
                if label!='verify':
                    require(row['witness']==permit['targets'][variant][str(row['rank'])]
                            and row['permit']==permit['sha256'] and row['ready'] is True,'COLUMN_WITNESS')
                else:
                    _match(row['encoder']['caches'],dict(encoder_outputs=0),'COLUMN_ENCODER')
                if armed:
                    require(row['binding_verified'] is True,'COLUMN_ARMED')
            elif label=='applied':
                require(row['recovery_proven'] is row['release_allowed'] is False
                        and row['restart_required'] is row['recovery_required'] is True,'COLUMN_RELEASE')
    return admitted[0]


def _permit(permit_bytes,selection,owners,variant):
    from fault_injection.b3.service_admission import _unique
    require(type(permit_bytes) is bytes and len(permit_bytes)<=65536,'COLUMN_PERMIT_BYTES')
    permit=json.loads(permit_bytes,object_pairs_hook=_unique)
    require(set(permit)=={'scope','boots','targets','expires'} and type(permit['expires']) is int and permit['expires']>0 and
            permit['scope']=='isolated-development' and
            permit['boots']==dict(zip(map(str,owners.members),owners.boots,strict=True)) and
            permit['targets']=={variant:{k:v['witness'] for k,v in selection['discovery'].items()}},
            'COLUMN_PERMIT')
    return dict(permit,sha256=sha256(permit_bytes).hexdigest())


def _receipt_rows(query,tx):
    """Recover the synchronized Worker records, with no additional status call."""
    from dcatpfi_tools.service_ep_wire import _resident_reports
    from fault_injection.b3.service_expert_layers import bounds,decode_frame
    receipt=query['resident_reads']
    require('resident_reads_unavailable' not in query and receipt['readbacks']==tx.readbacks
            and receipt['group']==tx.digest,'COLUMN_WIRE_EPOCH')
    workers=_resident_reports(query)
    out=[]
    for sender,member in zip(workers,tx.members,strict=True):
        meta=sender['worker']
        require((meta['rank'],meta['boot'])==member and 'columns' not in meta['report']
                and len(sender['frames'])==len(tx.group.bindings[0][-1]),'COLUMN_WIRE_MEMBERS')
        bounds(sender['frames'],column_pages=sender.get('column_pages'))
        records=[json.loads(decode_frame(frame)) for frame in sender['frames']]
        out.append(dict(meta,report=dict(meta['report'],columns=records)))
    return out


def _readers(query,tx,api,key,raw,variant):
    from dcatpfi_tools.service_ep_resident import summarize
    from copy import deepcopy
    require(query['exit_code']==0 and query['active_key']==key and query['inflight']==0
            and query['qualification_granted'] is False and not query.get('status_unknown')
            and query['service']==key['key'][0],'COLUMN_STATUS')
    _match(query['identity'],api['identity'],'COLUMN_STATUS_IDENTITY')
    ranks,boots=zip(*tx.members)
    check_members(query['ranks'],ranks,boots)
    reports=[item['value']['report'] for item in query['ranks']]
    require(all(item['value']['owner']==key['owner']
                and item['value']['recipe']['name']==variant
                and item['value']['recipe']['recovery']==POLICY for item in query['ranks']),
            'COLUMN_STATUS_OWNER')
    require(all(r['observations']==reports[0]['observations'] for r in reports),'COLUMN_OBSERVATIONS')
    require(all(r['readback']==tx.readbacks and r['ballot']==tx.ready
                and r['scope']=='all_routed_w4_only' and r['recovery']==POLICY
                and r['joined'] is True and r['steps']==reports[0]['steps']>0
                and r['final_contribution_proven'] is False and r['qualification_granted'] is False
                and r['readback_owner']==bound['applied_binding']
                for r,bound in zip(reports,tx.applied,strict=True)),'COLUMN_READER_EVIDENCE')
    embedded='resident_reads' in query
    if embedded:
        observed=_receipt_rows(query,tx)
        if raw is not None:
            _match(observed,raw,'COLUMN_WIRE_CONFLICT')
        raw=observed
    if raw is not None:
        # A digest in a CLI summary cannot by itself prove actual slot reads.
        source=deepcopy(raw)
        check_members(source,ranks,boots,worker=True)
        require(all(row['binding']==key['key'] and row['stage']=='status'
                    and row['run']==key['key'][0] for row in source),'COLUMN_RAW_OWNER')
        summarize(tx,source)
        _match([r['report'] for r in source],reports,'COLUMN_RAW_READERS')
    totals=reports[0]['service_totals']
    require(not any('service_totals' in r for r in reports[1:])
            and sum(r['owner_pairs']['actual_pairs'] for r in reports)==totals['layer_pairs']
            and sum(r['owner_pairs']['remote_idle'] for r in reports)==totals['remote_to_idle']
            and totals['steps']==reports[0]['steps'] and totals['tokens']>0
            and totals['final_contribution_proven'] is False,'COLUMN_COUNTS')
    return dict(steps=totals['steps'],tokens=totals['tokens'],pairs=totals['layer_pairs'],
                retained_steps=totals.get('retained_steps',totals['steps']),
                sample_complete=totals.get('sample_complete',True),
                remote_to_idle=totals['remote_to_idle'],reader_records_replayed=raw is not None,
                same_query_evidence=embedded,unavailable=query.get('resident_reads_unavailable'),
                observations=reports[0]['observations'],final_contribution_proven=False)


def replay(apis,*,program,expected,installed,run,permit_bytes,show,opened,query,stopped,
           raw_query=None,variant=SCALE_NAME):
    """Recompute all four votes and readbacks from saved CLI and optional Worker receipts."""
    from .paired_q4 import startup
    from dcatpfi_tools.b3_public_names import resident_entry, RESIDENT_CODES, RESIDENT_SCALES
    from fault_injection.b3.service_quant_roles import signed_offset
    from fault_injection.b3.service_catalogue import CONTRACTS
    census=startup(apis,run=run,installed=installed,expected=expected)
    api,=apis
    owners=Owners.bind(census,api['identity'])
    require(variant in (W4_CODE,SCALE_NAME) and
            all(set(r['sites'])=={variant} for r in api['sites']),'COLUMN_VARIANT')
    resolved=review_sites(census,api['identity'],api['sites'],variant)
    permit=_permit(permit_bytes,resolved,owners,variant)
    public,metadata=resident_entry(RESIDENT_CODES if variant==W4_CODE else RESIDENT_SCALES)
    spec=signed_offset(variant)[0] if variant==W4_CODE else CONTRACTS[variant]
    require(program in ('dcat','dcatpfi-registry')
            and metadata['internal_name']==variant,'COLUMN_PROGRAM')
    for verb,reply in zip(('show','inject','query','clean'),(show,opened,query,stopped),strict=True):
        command=reply['command']
        require(command['verb']==verb and command['name']==reply['public_name']==public
                and command['layers'] is None and command['module_glob']==(
                    FILTER['module_glob'] if verb=='inject' else None)
                and reply['source_metadata']==metadata
                and reply['qualification_granted'] is False and not reply.get('status_unknown')
                and not reply.get('control_transport_error'),'COLUMN_COMMAND')
    check_members(show['ranks'],owners.members,owners.boots)
    require(show['exit_code']==0 and show['service']==run and show['active_key'] is None
            and show['inflight']==0,'COLUMN_SHOW')
    _match(show['identity'],api['identity'],'COLUMN_IDENTITY')
    for row in show['ranks']:
        binding=resolved['discovery'][str(row['rank'])]
        recipe=row['value']['recipe']
        if variant==W4_CODE:
            from dcatpfi_tools.service_ep_resident import packed_recipe
            reference=packed_recipe(resolved['site'])
            _match({k:recipe.get(k) for k in reference},reference,'COLUMN_PACKED_CONTRACT')
        require(row['value']['supported'] is True and recipe['name']==variant
                and recipe['semantic_version']==spec.version
                and recipe['execution_scope']==binding['dispatch']['scope']=='all_routed_w4_only'
                and recipe['recovery']==POLICY and recipe['requires_restart_authorization'] is True
                and recipe['reader_bindings']==binding['dispatch']['readers'],'COLUMN_POLICY')
    key=opened['active_key']
    service,owner,generation,name=key['key']
    require(service==run and owner==key['owner'] and name==key['name']==variant
            and key['site']==resolved['site'] and opened['recovery']==POLICY
            and opened['exit_code']==0 and opened['outcome']=='applied'
            and opened['counts_as_online_clean'] is opened['recovery_proven'] is False,
            'COLUMN_KEY')
    ctx=Transition(service,generation,owner,owners.members,True,True,False,'enable')
    on=opened['evidence']
    off=stopped['evidence']
    _match(on['discovery'],resolved['discovery'],'COLUMN_DISCOVERY')
    require(on['permit']==permit['sha256'],'COLUMN_AUTHORIZATION')
    _check_stages(apis,owners,on,ctx,resolved,permit,variant)
    _match(opened['ranks'],on['verify'],'COLUMN_OPEN_RECEIPT')
    def columns(label):
        return [r['column'] for r in on[label]]
    group=ExpertWriteGroup.review(census,api['identity'],api['sites'],columns('drained'),
                                  operation=on['operation'],name=name)
    tx=ColumnCommit(group,ctx,groups=owners.tp,boots=permit['boots'])
    _match(tx.prepare(columns('prepared')),on['column_prepared'],'COLUMN_PREPARATION')
    written=tx.wrote(columns('applied'))
    _match(written,on['column_writes'],'COLUMN_WRITES')
    _match(tx.attached(columns('attached')),on['column_observers'],'COLUMN_ATTACHED')
    reads=_readers(query,tx,api,key,raw_query,variant)
    closing=replace(ctx,action='disable')
    _check_stages(apis,owners,off,closing,resolved,permit,variant)
    end=tx.stopped(closing,off['operation'],[r['column_stop'] for r in off['applied']])
    _match(end,off['recovery_hold'],'COLUMN_STOP')
    _match(end,{k:stopped.get(k) for k in end},'COLUMN_FINAL')
    return dict(program=program,service=service,generation=generation,installed=installed,
                variant=variant,command=public,semantic_version=spec.version,
                boots=owners.boots,operations=(on['operation'],off['operation']),
                site=key['site'],scope='all_routed_w4_only',writes=written,reads=reads,
                receipts=fingerprint([show,opened,query,stopped]),stop=end,
                restart_required=True,traffic_released=False,counts_as_online_clean=False,
                recovery_proven=False,qualification_granted=False,field_elf_proven=False)


def recovery_reference(cycle, *, variant):
    """Derive a private comparison file from the original four-owner transaction."""
    from dcatpfi_tools.service_resident_recheck import SCHEMA, bootset, layout
    proof=replay(**cycle,variant=variant)
    require(proof['stop']['stop_proven'] is True and proof['restart_required'] is True
            and proof['traffic_released'] is proof['recovery_proven'] is False,'COLUMN_NOT_STOPPED')
    view,=cycle['apis']
    on=cycle['opened']['evidence']
    owners=[]
    for first,done in zip(on['drained'],on['applied'],strict=True):
        proposal=first['column']
        applied=done['column']
        require(proposal['all_expert_layers'] is True and proposal['rank']==applied['rank']
                and proposal['boot']==applied['boot'],'COLUMN_REFERENCE_OWNER')
        layers=[]
        for start,finish in zip(proposal['records'],applied['layers'],strict=True):
            require(start['layer']==finish['layer'] and finish['proposal']==fingerprint(start['fields']),
                    'COLUMN_REFERENCE_FIELDS')
            fields={role:{k:dict(nbytes=v['nbytes'],sha256=v['before']) for k,v in data.items()}
                    for role,data in start['fields'].items()}
            layers.append(dict(layer=start['layer'],physical_ids=list(start['physical_ids']),
                               fields=fields,protected=finish['protected']))
        owners.append(dict(rank=proposal['rank'],layers=layers))
    return dict(schema=SCHEMA,policy=POLICY,previous=proof['service'],name=variant,
                boots=bootset(view),receipts=proof['receipts'],members=list(view['members']),
                layout=layout(view,variant),owners=owners)


def review_replacement(cycle, fresh, report, *, variant):
    """Rebuild the held origin and compare the independent cold read, without releasing traffic."""
    from dcatpfi_tools.service_resident_recheck import verify_origin, checked_fields
    from .paired_q4 import startup
    origin=recovery_reference(cycle,variant=variant)
    digest=fingerprint(origin)
    run=fresh['frontend']['run']
    census=startup([fresh],run=run,installed=cycle['installed'],expected=cycle['expected'])
    verify_origin(origin,fresh,census,digest,variant)
    hold=report['hold']
    op=hold['operation']
    require(type(op) is str and len(op)==32 and all(c in '0123456789abcdef' for c in op)
            and op not in (cycle['opened']['evidence']['operation'],cycle['stopped']['operation'])
            and hold==dict(operation=op,service=run,action='read-originals',reference=digest,name=variant),
            'COLUMN_COLD_HOLD')
    ack,=report['api'].values()
    require(list(map(str,report['api']))==['0'] and ack['api']==0 and ack['run']==run
            and ack['boot']==fresh['api_boot'] and ack['pid']==fresh['api_pid']
            and ack['failed'] is False and ack['query']['operation']==op and ack['query']['run']==run
            and all(type(ack[k]) is int and ack[k]==0 for k in
                    ('accepted','complete','inflight','unfinished')),'COLUMN_COLD_GATE')
    expected=[dict(is_running=[True,True],is_scheduler_paused=[False,False],has_work=[False,False])]*2
    _match(report['engine_states'],expected,'COLUMN_COLD_ENGINES')
    for label in ('before','after'):
        status=report[label]
        require(len(status)==4,'COLUMN_COLD_COUNT')
        for row,x in zip(status,fresh['identity'],strict=True):
            require(row['rank']==x['rank'] and row['engine']==x['replica']['engine']
                    and row['run']==run and row['boot']==x['boot'] and row['ok'] is True
                    and row['stage']=='status' and row['synchronized'] is True
                    and row['binding'] is row['trace'] is None and row['report']==dict(idle=True,pins=0)
                    and row['encoder']['request_inputs']==0 and row['encoder']['caches']==dict(encoder_outputs=0),
                    'COLUMN_COLD_IDLE')
    result=checked_fields(origin,fresh,report['workers'],op)
    _match(result,report['summary'],'COLUMN_COLD_SUMMARY')
    return dict(result,old_receipts=origin['receipts'],cold_receipt=fingerprint(report),
                members=origin['members'],program=cycle['program'],variant=variant,
                pending=['old_service_exit','model_source_and_image','cache_generation',
                         'new_inference_both_engines','post_request_audit'])
