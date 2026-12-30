"""Installed dedicated binding for a single-host dedicated service."""
import os
from fault_injection.b3.bindings.config import settings
from fault_injection.b3.bindings.adapters import linear_release
from fault_injection.b3.bindings.topology import native_ep, joint_routes, pin as pin_layout
from pathlib import Path
from demoncat.runtime.vllm_ascend.worker_extension import DemonCATWorkerExtension as DedicatedWorker

from fault_injection.b3.service_visual_cache import local_only, worker
from fault_injection.b3.service_catalogue import PATCH_NAMES, TP_NAME, NATIVE_CONTRACTS as CONTRACTS, EXPERT_BIT
from .service_entry import _archive
from .service_replicas import launch, observe, observed_groups, require


# Only these two larger single-host layouts have a dedicated test path.
# Declaring the layout does not approve a stack, target or transaction.
_PAIRED = {'isolated-q4-2x2': ('q4', 2), 'isolated-v41-2x8': ('v41', 8)}
COMBINED_SITE = 'q4.saturation.combined.1'


def paired_layout():
    return None if settings() else _PAIRED.get(os.environ.get('DCAT_DEDICATED_DP'))


def check_paired_mode():
    # These larger layouts currently have a dedicated execution protocol only.
    # Optional profilers need their own reviewed, same-mode Worker receipts.
    require(not any(os.environ.get(k) for k in ('DCAT_QUANT_SAMPLE','DCAT_TP_PROFILE')),
            'PAIRED_MEASUREMENT_SCOPE')


def checked_replica(identity, expected):
    """Compare the declaration to the measured Worker. No ordinal rank assumption."""
    from fault_injection.b3.service_profiles import replica_shape
    model,width=expected
    group=identity['replica']
    runtime=identity['runtime']
    if model=='v41' and runtime.get('runner')=='v2':
        require(False,'PAIRED_WORKER_LAYOUT_V41_V2_READ_ONLY')
    require(replica_shape(model,width) and identity['profile']==group['profile']==model
            and len(group['tp'])==runtime['tp_size']==width
            and len(group['world'])==len(group['ep'])==len(group['dp'])*width
            and set(group['world'])==set(group['ep'])
            and group['tp']==identity['tp'] and group['ep']==identity['ep']
            and group['rank']==identity['rank'] and group['rank'] in group['tp']
            and runtime['dp']==len(group['dp'])>0 and runtime['ep_enabled'] is True
            and runtime['runner']==('v2' if model=='q4' else 'v1')
            and runtime['eager'] is identity['eager'] is True
            and runtime['prefix'] is identity['prefix'] is True
            and type(identity['async_scheduling']) is bool
            and runtime['asynchronous'] is identity['async_scheduling']
            and type(identity['capacity']) is int and runtime['capacity']==identity['capacity']>0
            and all(type(runtime[k]) is int and runtime[k]==1 for k in ('pp','pcp','dcp'))
            and all(runtime[k] is False for k in ('dbo','lora','speculative','external_kv')),
            'PAIRED_WORKER_LAYOUT')


def single_engine():
    if settings():
        return False
    return os.environ.get('DCAT_DEDICATED_DP') in ('isolated-v41-1x2','isolated-q4-1x2')


def v41():
    if settings():
        from fault_injection.b3.bindings.adapters import joint
        return joint(selected_service().release.family)
    return (os.environ.get('DCAT_DEDICATED_DP') == 'isolated-v41-1x2'
            or paired_layout()==('v41',8))


def _step_receipt(row, obj, runner, synchronize):
    binding = list(obj.key) if obj is not None and obj.key is not None else None
    if row.get('restart_required') is True and 'reload' in row.get('final', {}):
        # A failed native copy may leave the stream in an error state. Preserve
        # the actual reload failure without another NPU call or idle certificate.
        return dict(row, binding=binding, synchronized=False, encoder=None)
    synchronize()
    return dict(row, binding=binding, synchronized=True, encoder=encoder_receipt(runner))


def encoder_receipt(runner):
    # External linear declarations do not pin the encoder ABI to a model.
    return worker(runner, 'declared' if linear_release() else 'v41' if v41() else 'q4')


def replay(*,label=False):
    source = _archive.get()
    return source(label=label) if source is not None and selected_service() is None else None


def rehearsal():
    return replay()=='projection-reload'


def ep_w13():
    return replay()=='q4-ep-w13-snapshots'


def ep_resident():
    from .b3_public_names import RESIDENT_CODES, RESIDENT_SCALES
    return replay() in (RESIDENT_CODES,RESIDENT_SCALES)


def combined():
    if settings():
        return False
    task = replay()
    if task is not None:
        return task == 'q4-combined'
    return (os.environ.get('DCAT_SERVICE_PROFILE') == 'q4'
            and os.environ.get('DCAT_DEDICATED_DP') in ('isolated-q4-2x1', 'isolated-q4-2x2'))


def ep_layers():
    return combined() or replay()=='q4-ep-stack'


def ep_routes():
    return replay()=='q4-ep-routes'


def ep_packets():
    return ep_routes() or ep_layers() or replay() in ('q4-ep-inputs','q4-ep-shared','q4-ep-all','q4-ep-previous')


def w13_trial():
    return ep_w13() or replay()=='q4-w13-snapshots'


def grouped():
    return ep_packets() or w13_trial() or replay() in ('q4-grouped-scale','q4-grouped-activation','q4-grouped-reference')


def dp_persistent():
    return replay() == 'persistent'


def dp_layers():
    if not dp_persistent():
        return None
    from fault_injection.b3.service_qsa_replicas import weight_subset
    return weight_subset(os.environ.get('DCAT_DP_WEIGHT_LAYERS'))


def dp_scales():
    return replay() == 'scales'


def snapshot_task():
    return dp_persistent() or dp_scales() or w13_trial() or replay() in ('qsa-snapshots','v41-snapshots','v41-shared-snapshots')


def ep_inputs():
    return replay() in ('v41-ep-inputs','v41-batched-routed')


def v41_queries():
    return replay() in (
        'v41-queries','v41-batched-queries','v41-batched-shared','v41-snapshots','v41-shared-reference','v41-shared-snapshots','v41-shared-inputs','v41-ep-inputs','v41-batched-routed')


# Local protocols share a single dedicated transaction. A legacy dedicated
# task stores its sole adapter in _dcat_text. Declared services pin each one.
_LOCAL_INVENTORIES={'text':'_dcat_text','cache':'_dcat_cache','roles':'_dcat_roles',
                    'head':'_dcat_head','attention':'_dcat_attention',
                    'visual':'_dcat_visual','sum':'_dcat_sum'}


def local_family(name):
    """Return the installed local protocol. Neither a grant nor a task selector."""
    from fault_injection.b3.service_catalogue import (CONTRACTS,NORM,ROTARY,MAIN_CACHE,ALIAS,
                                                     GATE,MLP,SAMPLING,VOCAB,ORDER,NONFINITE,RANGE,VOCAB_NAME,
                                                     DESTINATION,KEY_MASS,PATCH,TP_SUM)
    if settings():
        return None
    head_roles=(VOCAB,ORDER,NONFINITE,RANGE)
    contract=CONTRACTS.get(name)
    if contract is None or contract.role not in (NORM,ROTARY,MAIN_CACHE,ALIAS,GATE,MLP,SAMPLING,DESTINATION,KEY_MASS,PATCH,TP_SUM,*head_roles):
        return None
    selected=selected_service()
    if selected is None:
        return None
    role=contract.role
    if role in (MAIN_CACHE,ALIAS):
        from fault_injection.b3.service_cache_replica import DECLARED as allowed
        protocol='cache'
    elif role==PATCH:
        allowed=PATCH_NAMES
        protocol='visual'
    elif role in (DESTINATION,KEY_MASS):
        from fault_injection.b3.service_attention_replica import NAMES as allowed
        protocol='attention'
    elif role==TP_SUM:
        if paired_layout()!=('q4',2):
            return None
        from fault_injection.b3.service_tp_replica import NAMES as allowed
        protocol='sum'
    elif role in head_roles:
        if paired_layout()!=('q4',2):
            return None  # No TP gather on the single-member blue replica.
        from fault_injection.b3.service_head_replica import NAMES as allowed
        protocol='head'
    elif role in (GATE,MLP,SAMPLING):
        from fault_injection.b3.service_local_roles import NAMES as allowed
        protocol='roles'
    else:
        from fault_injection.b3.service_text_replica import NAMES as allowed
        protocol='text'
    if name not in allowed:
        return None
    rule=selected.roles['roles'].get(role.key)
    consumer=selected.readers[role.consumer]
    if role in head_roles:
        require(contract.persistent==(name==VOCAB_NAME) and rule is None
                and consumer==role.reader(selected.receipt['profile']),'DECLARED_HEAD_READER')
    elif role in (SAMPLING,PATCH):
        # These roles bind once per runner, outside the decoder axis.
        require(not contract.persistent and rule is None and consumer==role.reader(selected.receipt['profile']),
                'DECLARED_PATCH_READER' if role==PATCH else 'DECLARED_SAMPLER_READER')
    else:
        require(not contract.persistent and rule and rule['reader']==consumer,
                'DECLARED_TEXT_READER')
    return protocol


def selected_local(name):
    """Display the historical collection label for offline report consumers."""
    family=local_family(name)
    archive = _archive.get()
    return archive.local_label(family) if archive else family


def selected_route(name):
    """Routing is a grouped reader, not a projection producer or a text task."""
    from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
    if settings() or name not in (OVERFLOW_NAME,ROUTING_NAME):
        return None
    release=selected_service()
    if release is None:
        return None
    role=CONTRACTS[name].role
    rule=release.roles['roles'].get(role.key)
    require(rule and rule['family']=='decoder' and rule['reader']==release.readers[role.consumer]
            and not CONTRACTS[name].persistent,'DECLARED_ROUTE_READER')
    return 'q4-ep-routes'


def route_inventory(worker,identity,cache,ops):
    from fault_injection.b3 import service_layer_roles as roles
    from fault_injection.b3 import service_expert_binding as routes
    from .service_ep_route_call import RouteLayers
    inv=routes.Inventory(worker.model_runner,identity,cache,ops,names=routes.ROUTE_NAMES,
                         ep_reader=RouteLayers,ep_layers=True)
    _,axis=roles.text_axis(worker.model_runner,identity['profile'])
    require(all(selected_route(name) and
                roles.paths(identity['profile'],CONTRACTS[name].role,axis)==tuple(s.path for s in inv.layers)
                for name in routes.ROUTE_NAMES),'DECLARED_ROUTE_AXIS')
    return inv


def selected_text(name):
    return local_family(name)=='text'


def selected_service():
    from fault_injection.b3.service_model_manifest import service
    return service()


def dp_text():
    return replay() in ('text','cache','roles','head','attention','sum')


def local_adapter(name=None):
    task=local_family(name)
    if not task:
        require(dp_text(),'DEDICATED_LOCAL_TASK')
        task=replay()
    if task=='visual':
        from fault_injection.b3 import service_visual_site as adapter
    elif task=='head':
        from fault_injection.b3 import service_head_replica as adapter
    elif task=='sum':
        from fault_injection.b3 import service_tp_replica as adapter
    elif task=='attention':
        from fault_injection.b3 import service_attention_replica as adapter
    elif task=='roles':
        from fault_injection.b3 import service_local_roles as adapter
    elif task=='cache':
        from fault_injection.b3 import service_cache_replica as adapter
    else:
        from fault_injection.b3 import service_text_replica as adapter
    return adapter


def dp_queries():
    return dp_persistent() or dp_scales() or replay() == 'queries'


def projection_adapter():
    if dp_queries():
        from fault_injection.b3 import service_qsa_replicas as impl
    elif ep_inputs():
        from . import service_ep_inputs as impl
    elif replay() in ('v41-shared-inputs','v41-batched-shared'):
        from fault_injection.b3 import service_shared_inputs as impl
    elif replay()=='v41-shared-snapshots':
        from fault_injection.b3 import service_shared_prebound as impl
    elif v41_queries():
        from fault_injection.b3 import service_v41_prebound as impl
    elif grouped():
        from fault_injection.b3 import service_expert_binding as impl
    else:
        from fault_injection.b3 import service_qsa_prebound as impl
    return impl


def producers():
    return dp_queries() or grouped() or v41_queries() or replay() in ('qsa-production','qsa-readers','qsa-boundary','qsa-snapshots')


def single_head():
    return replay()=='q4-tp-head'


def scope():
    if settings():
        from .b3_public_names import service_public_names
        from fault_injection.b3.service_catalogue import PREVIOUS_SEED
        release = selected_service().release
        from fault_injection.b3.bindings.config import sampling_family
        names = tuple(v['internal_name'] for v in service_public_names(model=sampling_family()).values()
                      if v['internal_name'] in CONTRACTS and v['internal_name'] != PREVIOUS_SEED)
        from fault_injection.b3.service_catalogue import PCP_NAME
        from fault_injection.b3.bindings.topology import pcp_declared
        extra = EXPERT_BIT in names
        require(not extra or v41(), 'EXPERT_CODE_SCOPE')
        expected=set(CONTRACTS)-{PREVIOUS_SEED}
        if not extra:
            expected.discard(EXPERT_BIT)
        require(len(names)==len(set(names)) and set(names)==expected, 'PRECISION_LEDGER')
        if pcp_declared():
            return (PCP_NAME,)
        names = tuple(n for n in names if n != PCP_NAME)
        from fault_injection.b3.bindings.declarations import catalogue
        state=catalogue(release.native_document)
        return tuple(n for n in names if n==EXPERT_BIT or state[n]['status']=='candidate')
    task = replay() or 'visual'
    pair=paired_layout()
    selected=selected_service()
    if selected is not None:
        require(combined(),'DECLARED_SERVICE_LAYOUT')
    if combined():
        from .service_combined import names as combined_names
        check_paired_mode()
        require(pair==('q4',2) or os.environ.get('DCAT_DEDICATED_DP')=='isolated-q4-2x1',
                'COMBINED_LAYOUT')
        if selected is not None:
            from fault_injection.b3.service_text_replica import NAMES
            from fault_injection.b3.service_cache_replica import DECLARED
            from fault_injection.b3.service_expert_binding import ROUTE_NAMES
            from fault_injection.b3.service_local_roles import NAMES as LOCAL
            from fault_injection.b3.service_head_replica import NAMES as HEAD
            from fault_injection.b3.service_attention_replica import NAMES as ATTENTION
            local=tuple(n for n in (*NAMES,*DECLARED,*LOCAL,*HEAD,*ATTENTION,*PATCH_NAMES,TP_NAME) if local_family(n))
            return combined_names()+local+tuple(n for n in ROUTE_NAMES if selected_route(n))
        return combined_names()
    if dp_text():
        check_paired_mode()
        if task=='head':
            require(pair==('q4',2),'HEAD_GATHER_TOPOLOGY')
        if task=='sum':
            require(pair==('q4',2),'SUM_TOPOLOGY')
        NAMES=local_adapter().NAMES
        require(pair==('q4',2) or os.environ.get('DCAT_DEDICATED_DP')=='isolated-q4-2x1',
                'TEXT_DP_LAYOUT')
        return NAMES
    if ep_resident():
        from .service_ep_resident import POLICY, NAMES
        from .b3_public_names import resident_entry
        require(pair==('q4',2) and os.environ.get('DCAT_DEDICATED_RECOVERY')==POLICY,
                'EP_RESTART_DECLARATION_REQUIRED')
        name=resident_entry(task)[1]['internal_name']
        require(name in NAMES,'EP_RESIDENT_VARIANT')
        return (name,)
    if pair:
        require(task=='visual' or (pair==('q4',2) and (dp_queries() or ep_routes() or ep_layers())),'PAIRED_TASK_SCOPE')
    if producers():
        if dp_queries():
            require(pair or os.environ.get('DCAT_DEDICATED_DP')=='isolated-q4-2x1','DP_QUERY_SCOPE')
            if dp_persistent():
                return projection_adapter().local.PERSISTENT
            return projection_adapter().SCALES if dp_scales() else projection_adapter().TRANSIENT
        if ep_w13() or ep_packets():
            require(pair==('q4',2) and (ep_routes() or ep_layers()) or
                    os.environ.get('DCAT_DEDICATED_DP')=='isolated-q4-2x1','EP_PRODUCER_SCOPE')
        else:
            require(single_engine() and v41()==v41_queries(),'PRODUCER_SCOPE')
        if ep_packets():
            if ep_routes():
                return projection_adapter().ROUTE_NAMES
            if task=='q4-ep-previous':
                return projection_adapter().EP_PREVIOUS
            if ep_layers() or task=='q4-ep-all':
                return projection_adapter().EP_ALL
            return projection_adapter().EP_SHARED if task=='q4-ep-shared' else projection_adapter().EP_INPUTS
        if snapshot_task():
            return projection_adapter().PERSISTENT
        if task in ('v41-batched-queries','v41-batched-shared','v41-batched-routed'):
            require(v41(),'BATCH_TOPOLOGY')
            return projection_adapter().BATCHED
        if v41_queries():
            return projection_adapter().NAMES
        if grouped():
            return projection_adapter().ACTIVATIONS if task=='q4-grouped-activation' else projection_adapter().NAMES
        from fault_injection.b3.service_qsa_prebound import NAMES, READERS
        if task=='qsa-boundary':
            return NAMES+READERS
        if task=='qsa-readers':
            from fault_injection.b3.service_catalogue import SCALE_PREDECESSOR
            return READERS+(SCALE_PREDECESSOR,)
        return NAMES
    if rehearsal():
        from fault_injection.b3.service_catalogue import PROJECTION
        require(single_engine() and not v41(), 'RELOAD_TP2_Q4_ONLY')
        return tuple(n for n,c in CONTRACTS.items() if c.role==PROJECTION)
    if task == 'kv-address':
        from fault_injection.b3.service_catalogue import ADDRESS_NAME
        require(single_engine(), 'KV_ADDRESS_TP2_ONLY')
        return (ADDRESS_NAME,)
    if single_head():
        from .service_dedicated_single import q4_tp
        from fault_injection.b3.service_head_replica import NAMES
        require(q4_tp() and os.environ.get('DCAT_SERVICE_PROFILE')=='q4-tp2'
                and selected is None, 'HEAD_TP2_ONLY')
        return NAMES
    if task == 'tp-sum':
        require(single_engine(), 'TP_SUM_REQUIRES_TP2')
        return (TP_NAME,)
    require(task=='visual' and os.environ.get('DCAT_DEDICATED_DP')!='isolated-q4-1x2',
            'DEDICATED_TASK')
    return PATCH_NAMES


def environment():
    from .service_socket import address
    run = launch()
    path = address().parent
    if settings():
        require(not any(os.environ.get(k) for k in ('DCAT_SERVICE_ENABLED',
                'DCAT_SERVICE_MEASURE', 'DCAT_B3_URL', 'DCAT_SERVICE_PROJECTION_SURVEY'))
                and selected_service() is not None, 'NATIVE_CONTROL_CONFLICT')
        return path / run
    plugins = os.environ.get('VLLM_PLUGINS', '').split(',')
    pair=(os.environ.get('DCAT_DEDICATED_DP'),os.environ.get('DCAT_SERVICE_PROFILE'))
    allowed={('isolated-q4-1x2','q4-tp2'),('isolated-q4-2x1','q4'),('isolated-v41-1x2','v41-tp2-ep2')}
    allowed.update((k,v[0]) for k,v in _PAIRED.items())
    require(scope() and pair in allowed and path.name == run
            and path.parent == Path('/tmp') and len(os.environ.get('DCAT_TESTER_KEY','')) == 64
            and os.environ.get('DCAT_SERVICE_TRIAL_FILE') == str(path/'permit.json')
            and all(plugins) and 'dcatpfi_service' not in [s.strip() for s in plugins]
            and not any(os.environ.get(k) for k in (
                'DCAT_SERVICE_ENABLED','DCAT_SERVICE_MEASURE','DCAT_B3_URL','DCAT_DISCOVERY_EP',
                'VLLM_SERVER_DEV_MODE','LD_PRELOAD','DCAT_SERVICE_INDEX_TRACE','DCAT_SERVICE_PROJECTION_SURVEY')),
            'NOT_DEDICATED')
    return path


def ready(binding, runner):
    if binding is None:
        return dict(idle=True, pins=0)
    require(binding.owns_target(runner), 'TARGET_REPLACED')
    if settings() or combined() and selected_service() is not None:
        from fault_injection.b3.service_text_plan import TextSession
        if isinstance(binding,TextSession):
            return binding.worker_status()
    if combined():
        from fault_injection.b3.service_combined_session import CombinedSession
        require(type(binding) is CombinedSession, 'COMBINED_BINDING')
        if binding.live is None:
            binding.audit()
            return dict(idle=True, pins=0)
        return binding.worker_status()
    if replay() == 'text':
        from fault_injection.b3.service_text_plan import TextSession
        if isinstance(binding, TextSession):
            return binding.worker_status()
    if binding.live is None:
        binding.audit()
    else:
        obj = binding.live
        if dp_text():
            require(not obj.inside and obj.axis is None, 'TEXT_BUSY')
            if replay()=='cache':
                require(not obj.fresh and getattr(obj,'active',None) is None
                        and getattr(obj,'tail_lease',None) is None and getattr(obj,'positions',None) is None,
                        'CACHE_READER_INFLIGHT')
        require(binding.matches() and obj.pending is None and obj.frame is None
                and obj.thread is None, 'DEDICATED_READER')
        if replay()=='kv-address':
            require(obj.spec.mode=='misdirect_kv' and obj.tail_lease is None and not obj.fresh, 'KV_ADDRESS_READER')
            if not v41():
                require(obj.active is None and not obj.inside, 'QSA_ADDRESS_READER')
    return binding.snapshot()


def _combined_site(worker, name, boots):
    """Revalidate the two startup selections. Only the union may be authorized."""
    from fault_injection.b3 import service_worker as sw
    from fault_injection.b3.service_qsa_replicas import local_group
    identity = worker._dcat_service_identity
    from .service_combined import startup_item, site as bound_site
    pair, bundle = worker._dcat_combined
    receipt = startup_item(bundle, name)
    require(pair is not None and 'reason' not in receipt, receipt.get('reason', 'COMBINED_UNAVAILABLE'))
    require(pair.expert is worker._dcat_producers and pair.expert.identity is identity
            and pair.expert.runner is worker.model_runner and receipt['name'] == name
            and pair.receipt(name) == receipt, 'COMBINED_STALE')
    members = local_group(identity)
    for label, inventory in pair.inventories(name).items():
        sw.check_local_variant(worker.model_runner, sw.PROFILES[identity['profile']], name,
                               inventory.targets[name], identity['runtime'], receipt[label])
    site = dict(receipt, site=bound_site(name), witness=receipt['binding'])
    try:
        site['permit'] = sw.permit(name, site['witness'], identity['rank'], members, boots)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        site['reason'] = type(exc).__name__ + ' ' + str(exc)[:150]
    return site


def _combined_step(worker, stage, data, row):
    """Check authorization before both enable steps, never to undo a prior write."""
    from fault_injection.b3.service_combined_session import CombinedSession
    obj = getattr(worker, '_dcat_binding', None)
    stamp, name, operation = data['stamp'], data['name'], data['operation']
    enabling = stamp['action']=='enable'
    from .service_combined import site as bound_site, startup_item
    from fault_injection.b3.service_text_plan import TextSession
    handoff=selected_service() is not None and isinstance(obj,TextSession) and enabling and stage=='drained'
    require(name in scope() and data['site']==bound_site(name)
            and (obj is None or type(obj) is CombinedSession or handoff),
            'COMBINED_BINDING')
    try:
        if enabling and stage in ('drained','applied'):
            facts = _combined_site(worker, name, data['boots'])
            require(facts.get('permit') and facts['permit']==data['permit']
                    and set(data['witnesses']) == set(data['boots'])
                    and facts['witness']==data['witnesses'][str(row['rank'])],
                    facts.get('reason','COMBINED_SELECTION_DRIFT'))
            pair, bundle = worker._dcat_combined
            if stage=='drained' and (obj is None or obj.name != name):
                successor = pair.session(startup_item(bundle, name))
                if obj is not None:
                    obj.transfer_idle(successor, stamp['generation'])
                obj = worker._dcat_binding = successor
            inventories=pair.inventories(name)
            require(obj is not None and obj.branches.keys()==inventories.keys()
                    and all(branch.target is inventories[k].targets[name] for k,branch in obj.branches.items()),
                    'COMBINED_TARGET_DRIFT')
            row.update(permit=facts['permit'], witness=facts['witness'])
        require(obj is not None and obj.owns_target(worker.model_runner), 'TARGET_NOT_PINNED')
        row.update(obj.worker_step(stage, stamp, name, operation=operation))
    except Exception as exc:
        if not enabling or stage=='rolled_back' or (obj is not None and obj.isolated):
            raise
        row.update(ok=False, error=str(exc)[:200], refused=True)
    return obj


def trial(runner, identity, name, data, members):
    """Read the participant grant for the whole service, never for just one TP group."""
    from fault_injection.b3 import service_worker as sw
    rank = identity['rank']
    if name == EXPERT_BIT:
        from fault_injection.b3.bindings.expert_codes import candidate
        facts, module, adapter = candidate(runner, identity)
    elif 'operations' in identity:
        from fault_injection.b3.bindings.linear import candidate
        facts, module, adapter = candidate(runner,identity,name)
    else:
        facts, module, adapter = sw.for_operation(runner, identity, name)
    if 'operations' in identity:
        require(identity['operations'][name]['status']=='candidate','UNAVAILABLE_ROLE')
    elif single_engine() or settings():
        sw.trial_checks(runner, sw.PROFILES[identity['profile']], name, module, adapter, identity, facts)
    else:
        sw.check_local_variant(runner, sw.PROFILES[identity['profile']], name, module, identity['runtime'], facts)
    require(facts['witness'] == data['witnesses'][str(rank)] and facts['site'] == data['site']
            and adapter is not None, 'SELECTION_CHANGED')
    require(sw.permit(name, facts['witness'], rank, members, data['boots']) == data['permit'],
            'TRIAL_CHANGED')
    return facts, module, adapter


def head_sites(inventory,names,boots):
    """Single-engine startup and enable use the same pinned shard and sampler."""
    from fault_injection.b3 import service_worker as sw
    x=inventory.identity
    require(inventory.single and names and set(names)<=set(scope()) and
            set(boots)==set(map(str,x['tp'])) and boots[str(x['rank'])]==x['boot'],'HEAD_TP2_REQUEST')
    sites={}
    for name in names:
        item={}
        try:
            rec,obj,adapter=inventory.target(name)
            item.update(rec,upstream=inventory.runner_evidence)
            # These are distinct TP shards. Keep the per-rank operands in the
            # ticket, never present them as a replicated-weight equality claim.
            item.pop('replica')
            sw.trial_checks(inventory.runner,sw.PROFILES[x['profile']],name,obj,adapter,x,item)
            item['permit']=sw.permit(name,item['witness'],x['rank'],x['tp'],boots)
        except (ValueError,RuntimeError,LookupError,TypeError,AttributeError) as exc:
            item['reason']=type(exc).__name__+' '+str(exc)[:220]
        sites[name]=item
    return sites


def transition(previous,stage,operation,journal):
    """Snapshot enables add two read-only measurements around the copy."""
    stages=('budget','drained','reserved') if journal else ('drained',)
    if stage==stages[0]:
        require(previous is None or previous[1]=='verify','UNFINISHED_GENERATION')
    else:
        allowed={second:(first,) for first,second in zip(stages,stages[1:])}
        allowed.update(applied=(stages[-1],),no_write=stages,rolled_back=('applied',),
                       verify=('applied','rolled_back','no_write'))
        require(previous is not None and previous[0]==operation and previous[1] in allowed.get(stage,()),
                'DUPLICATE_OR_STALE_STEP')
    return operation,stage


def dcat_service(self, stage, data):
    from fault_injection.b3 import service_worker as sw
    if stage == 'resolve':
        from .effects.control import check_effect_idle
        check_effect_idle(self)
    import torch
    from .service_discovery import ALLOWED
    environment()
    if settings():
        pin_layout(self.model_runner.vllm_config.parallel_config)
    independent = None
    if stage == 'identity' and set(data) == {'independent_dp'}:
        independent = data['independent_dp']
        require(settings() and linear_release() and type(independent) is int and independent > 1,
                'INDEPENDENT_DISCOVERY')
        data = {}
    if stage=='resolve' and data.get('activate_alias') is True:
        from fault_injection.b3.service_catalogue import ALIAS_NAME
        from fault_injection.b3.service_gdn import load_for_activation
        require(settings() and data['names']==[ALIAS_NAME] and
                set(data)==ALLOWED[stage]|{'activate_alias'} and
                getattr(getattr(self,'_dcat_binding',None),'key',None) is None,'ALIAS_GRANT')
        load_for_activation(settings(),data['boots'])
        data=dict(data)
        del data['activate_alias']
    require(stage in ALLOWED and set(data)==ALLOWED[stage], 'READ_STAGE')
    if stage=='identity' and not hasattr(self, '_dcat_combined_mode'):
        self._dcat_combined_mode = combined()
        self._dcat_combined_names = scope() if self._dcat_combined_mode else ()
    require(getattr(self,'_dcat_combined_mode',False)==combined()
            and (not combined() or self._dcat_combined_names == scope()), 'COMBINED_MODE_DRIFT')
    obj = getattr(self,'_dcat_binding',None)
    if stage != 'status':
        require(obj is None or obj.key is None, 'ACTIVE')
    with torch.inference_mode():
        if single_engine():
            if (rehearsal() or producers() or single_head()) and stage=='resolve':
                require(data['names'] and set(data['names'])<=set(scope()),'RELOAD_CATALOGUE')
                row=sw.ServiceExtension.dcat_service(self,stage,dict(data,names=[]))
            else:
                row=sw.ServiceExtension.dcat_service(self,stage,data)
            require(row.get('ok') is True, 'SINGLE_WORKER_READ ' + str(row.get('error',''))[:180])
            if single_head():
                from fault_injection.b3.service_head_replica import Inventory
                if stage=='identity' and not hasattr(self,'_dcat_head'):
                    self._dcat_head=Inventory(self.model_runner,row['identity'],single=True)
                if stage=='resolve':
                    row['sites']=head_sites(self._dcat_head,data['names'],data['boots'])
            elif rehearsal() or producers():
                from .service_discovery import projection_start, projection_sites
                if stage=='identity':
                    projection_start(self,row['identity'])
                    if producers() and not hasattr(self,'_dcat_producers'):
                        import torch_npu
                        Inventory=projection_adapter().Inventory
                        cache,error=self._dcat_projection_cache
                        require(cache is not None and not error,'QSA_INVENTORY '+str(error)[:90])
                        extra={}
                        if v41_queries():
                            links,reason=self._dcat_projection_attention
                            require(links is not None and not reason,'V41_LINKS '+str(reason)[:120])
                            extra['links']=links
                        if os.environ.get('DCAT_QSA_OBSERVER')=='scale-edge-msprobe.1':
                            require(replay()=='qsa-readers'
                                    and single_engine() and not v41(),'OBSERVER_SCOPE')
                            # The optional acceptance observer must be the underlying
                            # callable before any writer binds. No observers by default.
                            from dcat_qsa_observer import install
                            self._dcat_qsa_observer=install(self.model_runner,row['identity'],cache,torch_npu)
                        self._dcat_producers=Inventory(self.model_runner,row['identity'],cache,torch_npu,
                                                      names=scope(),**extra)
                        if replay()=='q4-grouped-reference':
                            from fault_injection.b3.service_group_reference import GroupReference
                            self._dcat_group_obs=GroupReference(self._dcat_producers,environment())
                            self._dcat_group_obs.attach()
                        elif replay()=='v41-shared-reference':
                            from .service_ep_reference import RoutedReference
                            self._dcat_shared_obs=RoutedReference(self._dcat_producers,environment())
                            self._dcat_shared_obs.attach()
                if stage=='resolve':
                    if producers():
                        row['sites']=self._dcat_producers.discovery(data['names'],data['boots'])
                    else:
                        projection_sites(self,data['names'],row)
        elif dp_text():
            Inventory=local_adapter().Inventory
            if stage=='resolve':
                require(data['names'] and set(data['names'])<=set(scope()),'TEXT_DP_SCOPE')
            row=observe(self,stage,dict(data,names=[]) if stage=='resolve' else data)
            if stage=='identity' and not hasattr(self,'_dcat_text'):
                self._dcat_text=Inventory(self.model_runner,row['identity'])
            if stage=='resolve':
                require(type(self._dcat_text) is Inventory,'TEXT_TASK_DRIFT')
                row['sites']=self._dcat_text.discovery(data['names'])
        elif ep_resident():
            if stage=='resolve':
                require(data['names'] and set(data['names'])<=set(scope()),'EP_RESIDENT_SCOPE')
            row=observe(self,stage,dict(data,names=[]) if stage=='resolve' else data)
            if stage=='identity' and not hasattr(self,'_dcat_resident'):
                import torch_npu
                from .service_discovery import projection_start,projection_sites
                from .service_ep_resident import Resident
                x=row['identity']
                projection_start(self,x)
                cache,error=self._dcat_projection_cache
                require(cache is not None and not error,'EP_RESIDENT_BINDING')
                inventory={}
                projection_sites(self,(),inventory)
                self._dcat_resident=Resident(cache,self.model_runner,x,torch_npu,
                                             inventory['projection_inventory'],names=scope())
            require(self._dcat_resident.names==scope(),'EP_RESIDENT_TASK_DRIFT')
            if stage=='resolve':
                row['sites']=self._dcat_resident.sites(data['names'])
                row['projection_inventory']=self._dcat_resident.report
        elif dp_queries() or ep_w13() or ep_packets():
            if stage=='resolve':
                require(data['names'] and set(data['names'])<=set(scope()),'EP_CATALOGUE')
            row=observe(self,stage,dict(data,names=[]) if stage=='resolve' else data)
            if stage=='identity' and not hasattr(self,'_dcat_producers'):
                import torch_npu
                from .service_discovery import projection_start
                from .service_ep_scale import ExpertScaleSession
                from .service_ep_temporary import LayerSession, PacketSession
                projection_start(self,row['identity'])
                cache,error=self._dcat_projection_cache
                require(cache is not None and not error,'EP_INVENTORY '+str(error)[:120])
                options = dict(weight_layers=dp_layers()) if dp_queries() else dict(
                    ep_reader=PacketSession if ep_packets() else ExpertScaleSession)
                if ep_layers():
                    if paired_layout():
                        from .service_ep_stack_call import ColumnLayerSession
                        options.update(ep_reader=ColumnLayerSession,ep_layers=True)
                    else:
                        options.update(ep_reader=LayerSession,ep_layers=True)
                elif ep_routes():
                    from .service_ep_route_call import RouteLayers
                    options.update(ep_reader=RouteLayers,ep_layers=True)
                adapter=projection_adapter()
                self._dcat_producers=adapter.Inventory(
                    self.model_runner,row['identity'],cache,torch_npu,
                    names=adapter.EP_ALL if combined() else scope(),**options)
            if stage=='identity' and native_ep() and not hasattr(self,'_dcat_routes'):
                inv=self._dcat_producers
                self._dcat_routes=route_inventory(self,row['identity'],inv.cache,inv.ops)
            if stage=='identity' and not native_ep() and selected_service() is not None and not hasattr(self,'_dcat_text'):
                from fault_injection.b3.service_text_replica import Inventory as TextInventory
                from fault_injection.b3.service_cache_replica import Inventory as CacheInventory
                self._dcat_text=TextInventory(self.model_runner,row['identity'])
                self._dcat_cache=CacheInventory(self.model_runner,row['identity'])
                from fault_injection.b3.service_local_roles import Inventory as LocalInventory
                self._dcat_roles=LocalInventory(self.model_runner,row['identity'])
                from fault_injection.b3.service_attention_replica import Inventory as AttentionInventory
                from fault_injection.b3.service_visual_site import Inventory as ImageInventory
                optional={'attention':AttentionInventory,'visual':ImageInventory}
                if paired_layout()==('q4',2):
                    from fault_injection.b3.service_head_replica import Inventory as HeadInventory
                    from fault_injection.b3.service_tp_replica import Inventory as SumInventory
                    optional['head']=HeadInventory
                    optional['sum']=SumInventory
                self._dcat_local_errors={}
                for protocol,factory in optional.items():
                    attr=_LOCAL_INVENTORIES[protocol]
                    try:
                        setattr(self,attr,factory(self.model_runner,row['identity']))
                    except (ValueError,RuntimeError,TypeError,AttributeError,LookupError,ImportError) as exc:
                        setattr(self,attr,None)
                        self._dcat_local_errors[protocol]=type(exc).__name__+' '+str(exc)[:124]
                try:
                    inv=self._dcat_producers
                    self._dcat_routes=route_inventory(self,row['identity'],inv.cache,inv.ops)
                except (ValueError, RuntimeError, TypeError, AttributeError, KeyError, IndexError) as exc:
                    self._dcat_route_error=type(exc).__name__+' '+str(exc)[:124]
                    self._dcat_routes=None
            if stage=='identity' and (ep_layers() or (dp_queries() and not snapshot_task())):
                from .service_combined import startup
                row['combined_startup']=startup(self)
                if combined() and replay() is None and paired_layout()==('q4',2):
                    from .service_combined import persistent_startup
                    row['persistent_startup']=persistent_startup(self)
            if stage=='resolve' and combined():
                requested = data['names']
                require(requested and len(set(requested)) == len(requested)
                        and set(requested) <= set(scope()), 'COMBINED_REQUEST')
                row['sites']={}
                for protocol,attr in _LOCAL_INVENTORIES.items():
                    local=[n for n in requested if local_family(n)==protocol]
                    if local:
                        inventory=getattr(self,attr)
                        if inventory is None and protocol in self._dcat_local_errors:
                            row['sites'].update({n:dict(reason=self._dcat_local_errors[protocol]) for n in local})
                        else:
                            row['sites'].update(inventory.discovery(local))
                routed=[n for n in requested if selected_route(n)]
                if routed:
                    if self._dcat_routes is None:
                        row['sites'].update({n:dict(reason=self._dcat_route_error) for n in routed})
                    else:
                        row['sites'].update(self._dcat_routes.discovery(routed,data['boots']))
                for name in requested:
                    if name in row['sites']:
                        continue
                    try:
                        if native_ep() and CONTRACTS[name].mode=='weight':
                            from fault_injection.b3.bindings.topology import expert_budget
                            facts=expert_budget(self._dcat_producers.layers)
                        elif (CONTRACTS[name].mode=='previous_scale'
                                and getattr(self,'_dcat_combined',None)
                                and self._dcat_combined[1].get(name,{}).get('reason')==
                                    'PREDECESSOR_NO_SEPARATE_SHARED_READER'):
                            facts=dict(candidate_only=False,reason='PREDECESSOR_NO_SEPARATE_SHARED_READER')
                        else:
                            facts = _combined_site(self, name, data['boots'])
                    except (ValueError, RuntimeError, TypeError, AttributeError, KeyError, IndexError) as exc:
                        facts = dict(reason=type(exc).__name__ + ' ' + str(exc)[:150])
                    row['sites'][name] = facts
            elif stage=='resolve':
                row['sites']=self._dcat_producers.discovery(data['names'],data['boots'])
        else:
            row = observe(self,stage,data,independent=independent)
        if paired_layout():
            checked_replica(self._dcat_service_identity, paired_layout())
        if stage == 'status':
            torch.npu.synchronize()
            if ep_resident():
                binding,report=self._dcat_resident.status()
            else:
                binding=list(obj.key) if obj is not None and obj.key is not None else None
                report=ready(obj,self.model_runner)
            row.update(binding=binding,report=report,
                       encoder=encoder_receipt(self.model_runner), synchronized=True)
        return row


def dcat_reload_evidence(self, stage, data):
    from .service_dedicated_gate import read_record
    from fault_injection.b3.service_reload_evidence import observe as inspect_reload
    require(rehearsal() and stage in ('before','native','after') and set(data)=={'operation','boots'},
            'RELOAD_ONLY')
    directory=environment()
    run=launch()
    require(read_record(directory/'hold')==dict(service=run,operation=data['operation'],
            action='reference-reload',stage=stage) and
            not any((directory/k).exists() for k in ('open','isolated','permit.json')), 'RELOAD_HOLD')
    if stage=='native':
        # Only the sealed rehearsal chooses this diagnostic. No RPC flag,
        # client-provided path or observer is accepted.
        import json
        profile=json.loads(Path('/trial/profile.json').read_bytes())
        if 'diagnostic' in profile:
            from .service_reload_probe import MODE,trace
            require(profile==dict(model='q4',api_count=1,operation='dedicated-visual',
                                  protocol='projection-reload',diagnostic=MODE),'RELOAD_DIAGNOSTIC')
            with trace(self,data['operation'],run):
                return inspect_reload(self,stage,data,run)
    return inspect_reload(self,stage,data,run)


def dcat_resident_readback(self, data):
    from .service_resident_recheck import read_worker
    return read_worker(self,data)


def dcat_visual_step(self, stage, data):
    from fault_injection.b3 import service_worker as sw
    if data.get('stamp', {}).get('action') == 'enable':
        from .effects.control import check_effect_idle
        check_effect_idle(self)
    require(not rehearsal(),'RELOAD_FORBIDS_BINDING')
    if ep_resident():
        from .service_resident_recheck import declared
        require(declared() is None and not hasattr(self,'_dcat_recheck_done'),'EP_REBIND_READ_ONLY')
    require(replay() not in ('q4-grouped-reference','v41-shared-reference'),'REFERENCE_ONLY')
    import torch
    import torch_npu
    from vllm.distributed.parallel_state import get_world_group, get_tp_group, get_dp_group, get_ep_group
    from .service_dedicated_gate import read_record
    directory = environment()
    require(getattr(self,'_dcat_combined_mode',False)==combined()
            and (not combined() or self._dcat_combined_names == scope()), 'COMBINED_MODE_DRIFT')
    runner = self.model_runner
    x = self._dcat_service_identity
    pc = runner.vllm_config.parallel_config
    if single_engine():
        from .service_dedicated_single import worker_group
        group = worker_group(self,x,pc,get_world_group(),get_tp_group(),get_dp_group(),
                             get_ep_group() if pc.enable_expert_parallel else None)
    else:
        group = observed_groups(self.rank,pc,get_world_group(),get_tp_group(),get_dp_group(),
                                get_ep_group() if pc.enable_expert_parallel else None)
        if 'physical' in x['replica']:
            from .service_replicas import control_groups
            group = control_groups(runner.vllm_config, group, len(x['replica']['dp']))
        require(group == x['replica'], 'REPLICA_CHANGED')
    rank, members = group['rank'], group['world']
    stamp, name = data['stamp'], data['name']
    if stamp['action']=='enable' and stage in ('drained','applied'):
        from fault_injection.b3.service_model_manifest import service,check_members
        service(check_request=True)
        check_members([x])
    key = (stamp['service'], stamp['owner'], stamp['generation'], name)
    hold = read_record(directory/'hold')
    expected=paired_layout()
    if expected:
        checked_replica(x,expected)
    require(len(members)==(pc.tensor_parallel_size*pc.prefill_context_parallel_size*len(group['dp']) if settings() else
                          2*expected[1] if expected else 2) and rank == x['rank']
            and data['boots'][str(rank)] == x['boot'] and set(data['boots']) == set(map(str,members))
            and x['runtime'] == sw.deployment(runner) and not x['plugin'] and not x['measure']
            and name in scope() and stamp['service']==group['run']==hold['service']
            and stamp['action'] in ('enable','disable') and data['operation']==hold['operation']
            and hold['key']==list(key) and hold['action']==stamp['action'] and hold['stage']==stage
            and not (directory/'open').exists(), 'HOLD_OR_IDENTITY')
    local_only(runner.vllm_config)
    if settings() or single_engine() or dp_queries() or dp_text() or ep_w13() or ep_packets():
        require(getattr(runner,'execute_model_state',None) is None,'INCOMPLETE_STEP')
    obj = getattr(self,'_dcat_binding',None)
    local_protocol=local_family(name)
    text_task = replay() == 'text' or bool(local_protocol)
    route=selected_route(name)
    planned=bool((settings() and not combined()) or text_task or route)
    if planned:
        from fault_injection.b3.service_text_plan import TextSession
    enabling = stamp['action']=='enable'
    row = dict(**stamp,rank=rank,engine=group['engine'],boot=x['boot'],stage=stage,
               operation=data['operation'],name=name,site=data['site'],ok=True)
    with torch.inference_mode():
        torch.npu.synchronize()
        if ep_resident():
            check_paired_mode()
            resident=self._dcat_resident
            require(resident.names==scope() and obj is None
                    and resident.args[1] is runner and resident.args[2] is x and
                    getattr(runner,'execute_model_state',None) is None and
                    not (directory/'isolated').exists(),'EP_RESIDENT_WORKER')
            row.update(resident.step(stage,data,hold))
            torch.npu.synchronize()
            return dict(row,synchronized=True,encoder=worker(runner,'q4'))
        journal=enabling and snapshot_task()
        previous=getattr(self,'_dcat_dp_sequence',None)
        self._dcat_dp_sequence=transition(previous,stage,data['operation'],journal)
        if combined() and not planned and stage in ('drained','applied','rolled_back'):
            obj = _combined_step(self, stage, data, row)
        elif stage in ('budget','drained','reserved','applied'):
            bound = obj.binding if planned and isinstance(obj, TextSession) else obj
            if enabling:
                # A returned admission refusal is definite. Transport errors
                # and identity loss propagate without a second dispatch.
                try:
                    if expected:
                        check_paired_mode()
                    if producers() and not text_task:
                        ProducerBinding=projection_adapter().ProducerBinding
                        if grouped():
                            ProducerBinding=projection_adapter().GroupedBinding
                        source=self._dcat_routes if route else self._dcat_producers
                        facts,module,adapter=source.resolve(name,data['boots'])
                        require(facts['site']==data['site'] and facts['permit']==data['permit']
                                and facts['witness']==data['witnesses'][str(rank)],
                                'PRODUCER_SELECTION_DRIFT')
                    elif dp_text() or text_task:
                        inv=getattr(self,_LOCAL_INVENTORIES[local_protocol]) if local_protocol else self._dcat_text
                        require(type(inv) is local_adapter(name).Inventory and inv.runner is runner
                                and inv.identity is x,'TEXT_OWNER_DRIFT')
                        facts,module,adapter=inv.resolve(name,data['boots'])
                        require(facts['site']==data['site'] and facts['permit']==data['permit']
                                and facts['witness']==data['witnesses'][str(rank)],
                                'TEXT_SELECTION_DRIFT')
                    elif single_head():
                        inv=self._dcat_head
                        require(inv.runner is runner and inv.identity is x and inv.single,'HEAD_INVENTORY')
                        facts,module,adapter=inv.target(name)
                        sw.trial_checks(runner,sw.PROFILES[x['profile']],name,module,adapter,x,facts)
                        require(facts['witness']==data['witnesses'][str(rank)] and facts['site']==data['site']
                                and sw.permit(name,facts['witness'],rank,members,data['boots'])==data['permit'],
                                'HEAD_SELECTION_CHANGED')
                    else:
                        facts,module,adapter = trial(runner,x,name,data,members)
                    if settings():
                        restart = data.get('restart_authorized', False)
                        require(restart is hold.get('restart_authorized', False)
                                and restart is (facts.get('budget', {}).get('recovery') == 'RESTART_REQUIRED'),
                                'RESTART_AUTHORIZATION_REQUIRED')
                    if (stage=='applied' and bound is not None and getattr(adapter,'declared_linear',False)
                            and module.equivalent(bound.target)):
                        module=bound.target
                    if stage == ('budget' if journal else 'drained'):
                        prior_session = obj if planned else None
                        if obj is not None:
                            obj.audit()
                        from fault_injection.b3.bindings.single import same_site
                        if ((planned and not isinstance(obj,TextSession)) or
                                not same_site(bound, module, adapter, CONTRACTS[name].role)):
                            if producers() and not text_task:
                                obj=ProducerBinding(runner,module,torch_npu)
                            else:
                                obj=sw.Binding(runner,module,adapter,inv if dp_text() or text_task or single_head() else torch_npu,
                                               role=CONTRACTS[name].role)
                                obj.site=facts['site']
                            bound=obj
                        if planned:
                            if settings() and not combined():
                                from fault_injection.b3.bindings.single import select
                                obj = select(name, obj, x, facts, group['run'], restart=restart)
                                if obj.plan.policy.method == 'NATIVE_RELOAD':
                                    obj.binding.reload_worker = self
                            else:
                                obj = TextSession.select(name, obj)
                            if prior_session is not None and obj.binding is not getattr(prior_session,'binding',None):
                                prior_session.transfer_idle(obj,stamp['generation'])
                        self._dcat_binding=obj
                    require(bound is not None and bound.target is module and bound.adapter is adapter,
                            'BINDING_CHANGED')
                    if dp_text() or text_task or single_head():
                        require(bound.ops is inv and bound.before==facts['replica'],'TEXT_ORIGINAL_DRIFT')
                    row.update(permit=data['permit'], witness=facts['witness'])
                except Exception as exc:
                    row.update(ok=False, error=str(exc)[:200],refused=True)
            if row['ok']:
                require(obj is not None and bound.site==data['site'] and obj.owns_target(runner),
                        'TARGET_NOT_PINNED')
                try:
                    extra={}
                    if journal:
                        extra['operation']=data['operation']
                        if w13_trial() and stage=='reserved':
                            from fault_injection.b3.environment import fingerprint
                            require(fingerprint(data['domain'])==hold['domain_digest'],
                                    'GROUP_W13_BARRIER')
                            extra['domain']=data['domain']
                        if stage in ('drained','applied'):
                            votes=data['votes']
                            require(set(votes)==set(map(str,members)) and hold['votes']==votes,
                                    'SNAPSHOT_BARRIER')
                            extra['vote']=votes[str(rank)]
                    if planned:
                        require(isinstance(obj, TextSession), 'TEXT_PLAN_MISSING')
                        row.update(obj.worker_step(stage, stamp, name, operation=data['operation']))
                    else:
                        row.update(obj.step(stage,stamp,name,**extra))
                    if stage=='applied' and enabling and os.environ.get('DCAT_QUANT_SAMPLE'):
                        from .service_projection_measurement import install_session
                        install_session(obj.live, obj.generation)
                        row['measurement_only']=True
                    if stage=='applied' and enabling and os.environ.get('DCAT_TP_PROFILE'):
                        require(name==TP_NAME and os.environ['DCAT_TP_PROFILE']=='isolated',
                                'TP_PROFILE_SCOPE')
                        from .service_tp_measurement import create
                        obj.live.watch.probe=create(x, obj.generation, obj.live.operation)
                        row['measurement_only']=True
                except Exception as exc:
                    if not enabling or (planned and isinstance(obj, TextSession) and obj.isolated):
                        raise
                    row.update(ok=False, error=str(exc)[:200],refused=True)
        elif stage=='rolled_back':
            require(enabling and obj is not None and obj.owns_target(runner), 'ROLLBACK_TARGET')
            if planned:
                require(isinstance(obj, TextSession), 'TEXT_PLAN_MISSING')
                row.update(obj.worker_step(stage, stamp, name, operation=data['operation']))
            else:
                row.update(obj.step(stage,stamp,name))
        elif stage=='no_write':
            require(enabling and (obj is None or obj.key is None), 'NOT_IDLE')
            if obj is not None:
                row.update(obj.audit())
            if journal:
                require(obj is None or obj._journal is None,'SNAPSHOT_NOT_RELEASED')
                row.update(snapshot_bytes_held=0)
            row.update(no_write_proven=True)
        else:
            row.update(report=ready(obj,runner))
            if obj is not None and obj.key is None:
                row.update(obj.audit())
            elif obj is not None:
                row.update(binding_verified=obj.matches())
            else:
                require(data['outcome']=='no_write', 'MISSING_BINDING')
        return _step_receipt(row, obj, runner, torch.npu.synchronize)
