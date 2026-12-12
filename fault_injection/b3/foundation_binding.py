"""Bind the four control contracts from an actual host/Worker check.

The host statement is authenticated with an ephemeral launch key inherited by
its Workers. It is not a user permit or a qualification receipt. A signature
alone is insufficient: each Worker checks its own current observations and all
peers agree before committing the four records. Numerical recovery contracts
remain separate and unknown until their own adapters prove them.
"""
import copy
import hashlib
import hmac
import inspect
import os
import pathlib
import re

from .environment import fingerprint
from .entry_contract_catalog import REGISTRY

KEY_ENV = 'DCAT_V11_HOST_ATTESTATION_KEY'
FOUNDATION = ('C23', 'C36', 'C37', 'C38')
ZERO = ('active_hooks','kv_leases','method_pins','snapshots','native_regions',
        'hccl_state','hccl_buffer_bytes','pending')


def require(value, reason):
    if not value:
        raise ValueError(reason)


def mac(statement):
    key = os.environ.get(KEY_ENV, '')
    require(re.fullmatch('[0-9a-f]{64}', key), 'FOUNDATION_TRUSTED_HOST_STARTUP_REQUIRED')
    return hmac.new(bytes.fromhex(key), fingerprint(statement).encode(), hashlib.sha256).hexdigest()


def source_snapshot(runtime):
    """Record declared functions as well as every wrapper's actual code file."""
    import dcatpfi_tools
    roots = (pathlib.Path(__file__).parent, pathlib.Path(dcatpfi_tools.__path__[0]))
    files = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
             for root, pattern in zip(roots, ('*.py', 'b3_*.py')) for p in root.glob(pattern)}
    functions = []
    entries = [(runtime.runner, 'execute_model'), (runtime.runner, 'sample_tokens'),
               (runtime.model, 'compute_logits')]
    for name in ('prepare_inputs', 'sample'):
        if inspect.isfunction(inspect.getattr_static(type(runtime.runner), name, None)):
            entries.append((runtime.runner, name))
    # V2 calls super().sample_tokens; preserve that source too, not just the
    # leaf wrapper that delegates to it.
    for cls in type(runtime.runner).__mro__[1:]:
        if inspect.isfunction(vars(cls).get('sample_tokens')):
            entries.append((cls, 'sample_tokens'))
    for obj, name in entries:
        cls = obj if inspect.isclass(obj) else type(obj)
        declared = inspect.getattr_static(cls, name, None)
        functions.append((cls, name, declared))
        if not inspect.isfunction(declared):
            continue
        fn = declared
        seen = set()
        while callable(fn) and id(fn) not in seen:
            seen.add(id(fn))
            path = inspect.getsourcefile(fn)
            require(path and pathlib.Path(path).is_file(), 'FOUNDATION_FUNCTION_SOURCE_REQUIRED')
            files[path] = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
            fn = getattr(fn, '__wrapped__', None)
    return files, functions


def current(runtime):
    monitor = runtime.foundation_protocol
    runtime._identity_current()
    require(all(inspect.isfunction(fn) and inspect.getattr_static(cls, name, None) is fn for cls,name,fn in monitor.declared_functions),
            'FOUNDATION_DECLARED_FUNCTION_CHANGED')
    require(all(pathlib.Path(p).is_file() and hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() == digest
                for p,digest in monitor.installed_sources.items()), 'FOUNDATION_INSTALLED_SOURCE_CHANGED')
    require(runtime.boot_id == runtime.contract_store.boot_id, 'FOUNDATION_WORKER_RESTARTED')
    tp = runtime.contract_store.inventory['topology']['tp']
    require(tp['status'] == 'known' and tp['value']['members'] == list(runtime.group.members)
            and tp['value']['rank'] == runtime.rank, 'FOUNDATION_ACTUAL_GROUP_CHANGED')
    if 'software' in runtime.contract_store.environment:
        from .contract_survey import environment_identity
        from .capability_inventory import stored,config_record,collect_topology,normalized_topology
        require(environment_identity(runtime.worker) == runtime.contract_store.environment,
                'FOUNDATION_DEPLOYMENT_ENVIRONMENT_CHANGED')
        cfg = stored(runtime.model,'config')
        if cfg is None:cfg=stored(stored(stored(runtime.runner,'vllm_config'),'model_config'),'hf_config')
        require(config_record(stored(cfg,'text_config',cfg)) == runtime.contract_store.inventory['config'],
                'FOUNDATION_MODEL_CONFIGURATION_CHANGED')
        require(normalized_topology(collect_topology(runtime.worker)) == runtime.contract_store.inventory['topology'],
                'FOUNDATION_LIVE_TOPOLOGY_CHANGED')


def frame_proof(report):
    frames = {}; samples = {}; cleans = []
    protocol = report.get('runner_protocol', 'stored_batch')
    require(protocol in ('stored_batch', 'prepared_batch'), 'FOUNDATION_RUNNER_PROTOCOL_UNKNOWN')
    for event in report['events']:
        require(event['owner'] is None and event['generation'] == 0 and event['recipe_sha256'] is None,
                'FOUNDATION_CHECK_REQUIRES_UNMODIFIED_STARTUP')
        seq = event['sequence']; kind = event['kind']
        if kind == 'execute_begin':
            require(seq not in frames and event['scheduled'], 'FOUNDATION_FRAME_BEGIN')
            frames[seq] = dict(scheduled=event['scheduled'], ended=False, logits=False)
        if kind in ('execute_begin','execute_end'):
            # The control RPC in finalize() compares frame_sha256 across the
            # exact worker set. No per-step peer data is synthesized.
            if event.get('local_only') is True:
                require(event['rank'] == report['rank'] and event['members'] == report['members']
                        and event['boot_id'] == report['boot_id'] and event['quarantined'] is False
                        and 'metadata_replies' not in event, 'FOUNDATION_FRAME_IDENTITY')
            else:
                peers = event['metadata_replies']; members = report['members']
                require(len(peers) == len(members) and {p['rank'] for p in peers} == set(members), 'FOUNDATION_FRAME_PEERS')
                require(all(list(p['members']) == members and p['sequence'] == seq and p['owner'] is None
                            and p['generation'] == 0 and not p['quarantined'] for p in peers), 'FOUNDATION_FRAME_IDENTITY')
        if kind == 'execute_end':
            require(seq in frames and not event['failure'], 'FOUNDATION_FRAME_END')
            frames[seq]['ended'] = True
        if kind == 'logits_result':
            require(seq in frames and event['request_row_join'] and
                    set(event['batch_rows']['request_ids']) == set(frames[seq]['scheduled']), 'FOUNDATION_LOGITS_FRAME')
            if protocol == 'prepared_batch':
                require(samples.get(seq) == ['sample_begin'] and not frames[seq]['logits'],
                        'FOUNDATION_PREPARED_LOGITS_ORDER')
            frames[seq]['logits'] = True
            frames[seq]['row_order'] = list(event['batch_rows']['request_ids'])
        if kind in ('sample_begin','sample_end'):
            require(seq in frames and frames[seq]['ended'], 'FOUNDATION_SAMPLER_FRAME')
            require((protocol == 'prepared_batch' and kind == 'sample_begin') or frames[seq]['logits'],
                    'FOUNDATION_SAMPLER_LOGITS_MISSING')
            samples.setdefault(seq, []).append(kind)
        if kind == 'idle_clean':
            require(event['standard_clean_restored'] and event['mutation_recovery_tested'] is False,
                    'FOUNDATION_IDLE_CLEAN_UNPROVEN')
            for phase in ('before','after'):
                audit = event[phase]
                require(audit['owner'] is None and not audit['recovery_required'] and all(audit[k] == 0 for k in ZERO),
                        'FOUNDATION_IDLE_AUDIT_NONZERO')
            cleans.append(event)
    require(frames and cleans and all(f['ended'] and f['logits'] and
            samples.get(seq) == ['sample_begin','sample_end'] for seq,f in frames.items()), 'FOUNDATION_EXECUTION_INCOMPLETE')
    return dict(frames=frames, last_clean=cleans[-1], frame_sha256=fingerprint(frames))


def prepare(runtime, envelope):
    require(type(envelope) is dict and set(envelope) == {'statement','mac'}, 'FOUNDATION_INTERNAL_ENVELOPE')
    statement = envelope['statement']
    require(type(statement) is dict and set(statement) == {'schema','nonce','members','workers','host_source_sha256',
            'ingress_drained','own_pause_resumed','mutation_recovery_tested'}, 'FOUNDATION_INTERNAL_STATEMENT')
    require(hmac.compare_digest(str(envelope['mac']), mac(statement)), 'FOUNDATION_HOST_ATTESTATION_INVALID')
    require(statement['schema'] == 'dcat.foundation-host-check.v1' and statement['ingress_drained'] is True and
            statement['own_pause_resumed'] is True and statement['mutation_recovery_tested'] is False,
            'FOUNDATION_HOST_FLOW_UNPROVEN')
    require(re.fullmatch('[0-9a-f]{32}', str(statement['nonce'])), 'FOUNDATION_HOST_NONCE')
    monitor = runtime.foundation_protocol
    require(statement['nonce'] not in monitor.bound_nonces, 'FOUNDATION_HOST_ATTESTATION_REPLAY')
    current(runtime)
    require(runtime.startup_identity_probe['status'] == 'PASS', 'FOUNDATION_STARTUP_IDENTITY_UNPROVEN')
    report = monitor.report()
    require(report['complete'] and report['dropped'] == 0, 'FOUNDATION_OBSERVATIONS_TRUNCATED')
    require(statement['members'] == list(runtime.group.members) and
            set(statement['workers']) == {str(r) for r in runtime.group.members}, 'FOUNDATION_HOST_MEMBER_SET')
    require(statement['workers'][str(runtime.rank)] == dict(boot_id=runtime.boot_id,report_sha256=report['sha256']),
            'FOUNDATION_HOST_WORKER_OBSERVATION_CHANGED')
    import dcatpfi_tools
    host_root = pathlib.Path(dcatpfi_tools.__path__[0])
    names = {'b3_control.py','b3_verified_control.py','b3_contract_control.py','b3_serve.py'}
    require(set(statement['host_source_sha256']) == names and all(
        hashlib.sha256((host_root/n).read_bytes()).hexdigest() == statement['host_source_sha256'][n] for n in names),
        'FOUNDATION_HOST_INSTALLED_IDENTITY_CHANGED')
    proof = frame_proof(report)
    facts = dict(startup=runtime.startup_identity_probe,observations_sha256=report['sha256'],
        host_statement_sha256=fingerprint(statement),source_sha256=fingerprint(monitor.installed_sources),
        actual_members=list(runtime.group.members),rank=runtime.rank,frame_sha256=proof['frame_sha256'],
        protocol_scope='control_only_no_numerical_recovery_qualification')
    references = dict(inputs=[fingerprint(runtime.startup_identity_probe),fingerprint(report['originals'])],
        outputs=[report['sha256']],consumer=[proof['frame_sha256'],fingerprint(statement)],
        recovery_boundary=[fingerprint(proof['last_clean']),fingerprint(statement)],
        invalidation=[fingerprint(dict(files=monitor.installed_sources,boot=runtime.boot_id,
            group=runtime.group.members,deployment=runtime.contract_store.identity))])
    locations = {
        'C23':['Runtime.exchange','Group.checked_replies'],
        'C36':[report['originals'][name]['qualname'] for name in ('execute_model','sample_tokens','compute_logits')],
        'C37':['Ingress.control','ContractControl.command','Runtime._identity_current'],
        'C38':['Runtime.clean','Runtime.fence','Runtime.audit'],
    }
    rows = {cid:dict(status='PASS',layer='control',deployment_sha256=runtime.contract_store.identity,
        boot_id=runtime.boot_id,inventory_sha256=runtime.contract_store.inventory['sha256'],proofs=references,
        sites=[dict(site_id=site,rank=runtime.rank,evidence_sha256=[report['sha256'],fingerprint(statement)])
               for site in locations[cid]],
        source_identity_sha256=fingerprint(monitor.installed_sources),evidence=facts,
        mutation_recovery_tested=False,qualification_granted=False) for cid in FOUNDATION}
    trial = copy.deepcopy(runtime.contract_store)
    for cid,value in rows.items():trial.record(cid,value)
    return rows, proof['frame_sha256'], statement['nonce']


def finalize(runtime, envelope):
    reason = None; records = {}; frames = None; nonce = None; digest = 'invalid_json'
    try:
        digest = fingerprint(envelope)
        records,frames,nonce = prepare(runtime,envelope)
    except (ValueError,KeyError,TypeError,OSError,AttributeError) as error:
        reason = str(error) or type(error).__name__
    rows = runtime.exchange(dict(rank=runtime.rank,members=list(runtime.group.members),reason=reason,
        envelope_sha256=digest,frame_sha256=frames,nonce=nonce))
    members = runtime.group.members
    if (len(rows) != len(members) or {r.get('rank') for r in rows} != set(members) or
        any(r.get('members') != list(members) or r.get('reason') is not None for r in rows) or
        any(len({r.get(k) for r in rows}) != 1 for k in ('envelope_sha256','frame_sha256','nonce'))):
        for cid in FOUNDATION:runtime.contract_store.observe_failure(cid,'FOUNDATION_ALL_RANK_BINDING_REFUSED',evidence=rows)
        raise ValueError('FOUNDATION_ALL_RANK_BINDING_REFUSED:' + ';'.join(str(r.get('reason')) for r in rows))
    for cid,value in records.items():runtime.contract_store.record(cid,value)
    runtime.foundation_protocol.bound_nonces.add(nonce)
    return dict(rank=runtime.rank,foundation=runtime.contract_store.foundation(),
        bindings={cid:runtime.contract_store.bindings[cid] for cid in FOUNDATION},
        audit=runtime.audit(),mutation_recovery_tested=False,qualification_granted=False)
