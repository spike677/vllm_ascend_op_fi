"""Read-only census for the reviewed native DP2 layouts. No scheduling or write RPC."""
import asyncio
from hashlib import sha256
import json
import os
import re

from fault_injection.b3.service_profiles import group_members, replica_shape


def require(ok, reason):
    if not ok:
        raise ValueError('DP2_' + reason)


def natural(value):
    return type(value) is int and value >= 0


def launch():
    value = os.environ.get('DCAT_DISCOVERY_RUN_ID', '')
    require(re.fullmatch('[0-9a-f]{32}', value), 'RUN_ID')
    return value


def layout(pc):
    profile = os.environ.get('DCAT_SERVICE_PROFILE')
    width = pc.tensor_parallel_size
    require(replica_shape(profile, width)
            and pc.enable_expert_parallel is True and pc.data_parallel_size == 2
            and pc.pipeline_parallel_size == pc.prefill_context_parallel_size
            == pc.decode_context_parallel_size == 1 and pc.enable_dbo is False
            and pc.enable_elastic_ep is False, 'UNREVIEWED_GROUP')
    return profile, width


def observed_groups(worker_rank, pc, world, tp, dp, ep):
    """Keep the executor label separate from the distributed rank."""
    profile, width = layout(pc)
    rank = world.rank
    require(natural(worker_rank) and natural(rank) and natural(pc.data_parallel_rank)
            and pc.data_parallel_rank in (0, 1), 'RANK')
    groups = {}
    for name, group, size in (('world', world, 2*width), ('tp', tp, width),
                              ('dp', dp, 2), ('ep', ep, 2*width)):
        require(group.rank == rank and natural(group.rank) and group.world_size == size,
                'GROUP_COORDINATOR')
        groups[name] = group_members(group, rank, size)
    require(dp.rank_in_group == pc.data_parallel_rank and
            set(groups['ep']) == set(groups['world']), 'GROUP_OWNER')
    return dict(**groups, run=launch(), engine=pc.data_parallel_rank, rank=rank,
                worker_rank=worker_rank, profile=profile)


def observe(worker, stage, data):
    """Only ReadOnlyWorker calls this, after its environment and operation checks."""
    import torch
    from vllm.distributed.parallel_state import get_world_group, get_tp_group, get_dp_group, get_ep_group
    from fault_injection.b3 import service_worker as sw
    from .service_discovery import ALLOWED
    require(stage in ALLOWED and set(data) == ALLOWED[stage], 'OPERATION')
    runner = worker.model_runner
    pc = runner.vllm_config.parallel_config
    groups = observed_groups(worker.rank, pc, get_world_group(), get_tp_group(), get_dp_group(), get_ep_group())
    rank = groups['rank']
    with torch.inference_mode():
        if not hasattr(worker, '_dcat_service_identity'):
            require(stage == 'identity', 'NO_IDENTITY')
            identity = sw.worker_identity(runner, rank, groups['tp'], groups['ep'], False, False)
            identity['replica'] = groups
            from fault_injection.b3.service_model_manifest import service
            active=service(check_request=True)
            if active is not None:
                active.release.verify(runner)
                identity['model_release']=dict(active.receipt)
            worker._dcat_service_identity = identity
        identity = worker._dcat_service_identity
        require(identity.get('replica') == groups and identity['runtime'] == sw.deployment(runner),
                'GROUP_DRIFT')
        row = dict(ok=True, rank=rank, boot=identity['boot'], run=groups['run'],
                   engine=groups['engine'], stage=stage)
        if stage == 'identity':
            return dict(row, identity=identity)
        require(data['boots'][str(rank)] == identity['boot'], 'BOOT_DRIFT')
        if stage == 'resolve':
            sites = sw.resolve_sites(runner, sw.PROFILES[groups['profile']], data['names'],
                                     identity, data['boots'])
            return dict(row, sites=sites)
        return dict(row, binding=None, report=dict(idle=True, pins=0), trace=None)


def frontend(engine, args):
    pc = engine.vllm_config.parallel_config
    profile, width = layout(pc)
    client = engine.engine_core
    ids = tuple(client.engine_ranks_managed)
    require(len(ids) == 2 and all(natural(i) for i in ids) and set(ids) == {0, 1}
            and tuple(client.core_engines) == tuple(i.to_bytes(2, 'little') for i in ids)
            and callable(getattr(client, 'call_utility_all_async', None)), 'ENGINE_SET')
    count, index = client.client_count, client.client_index
    configured = getattr(args, 'api_server_count', None)
    require(natural(count) and natural(index) and index < count and
            (configured is None or natural(configured) and configured == count)
            and args.tensor_parallel_size == width and args.enable_expert_parallel is True
            and natural(args.port) and 0 < args.port < 65536, 'FRONTEND')
    flags = pc.data_parallel_external_lb, pc.data_parallel_hybrid_lb
    require(all(type(f) is bool for f in flags) and not all(flags), 'LB_MODE')
    return dict(profile=profile, width=width, run=launch(), port=args.port, api_count=count,
                api_index=index, engines=ids, client=type(client).__name__,
                lb='external' if flags[0] else 'hybrid' if flags[1] else 'internal')


def verify_identity(front, by_engine, package):
    """Check each measured ordered group, including the cross-replica DP columns."""
    size = front['width']
    require(replica_shape(front.get('profile'), size), 'UNREVIEWED_GROUP')
    ids = {}
    groups = {}
    require(set(by_engine) == {0, 1} and all(natural(e) and len(rows) == size
            for e, rows in by_engine.items()), 'ENGINE_SET')
    first = by_engine[0][0]['identity']
    for engine, rows in by_engine.items():
        tp = rows[0]['identity']['tp']
        require(len(tp) == size and set(tp) == {r['rank'] for r in rows}, 'TP')
        groups[engine] = tp
        labels = set()
        for row in rows:
            rank = row['rank']
            x = row['identity']
            r = x['replica']
            require(natural(rank) and type(row['boot']) is str and row['boot']
                    and natural(x['rank']) and natural(r['rank']) and rank == x['rank'] == r['rank']
                    and x['boot'] == row['boot'] and rank not in ids
                    and r['run'] == front['run'] and natural(r['engine']) and r['engine'] == engine
                    and natural(r['worker_rank']) and r['worker_rank'] not in labels, 'WORKER_ID')
            labels.add(r['worker_rank'])
            require(all(type(seq) is list and all(natural(i) for i in seq)
                        for seq in (r['tp'], r['ep'], r['world'], r['dp'], x['tp'], x['ep']))
                    and r['tp'] == x['tp'] == tp and r['ep'] == x['ep'] == first['ep']
                    and r['world'] == first['replica']['world'], 'GROUP_ORDER')
            require(x['software']['sha256'] == package and x['plugin'] is x['measure'] is False
                    and x['profile'] == r['profile'] == front['profile'] and x['eager'] is True
                    and type(x['prefix']) is bool and type(x['async_scheduling']) is bool
                    and x['runtime']['model_role'] == {'q4':'qkv', 'v41':'index_query'}[x['profile']]
                    and natural(x['runtime']['dp']) and natural(x['runtime']['tp_size'])
                    and x['runtime']['dp'] == 2 and x['runtime']['tp_size'] == size
                    and x['runtime']['ep_enabled'] is True
                    and isinstance(x['versions'],dict)
                    and (x['profile']=='q4' or x['versions']==first['versions'])
                    and all(x[k] == first[k] for k in
                    ('runtime', 'hardware', 'capacity', 'prefix', 'async_scheduling')),
                    'DEPLOYMENT')
            ids[rank] = x
    for seq in (first['ep'], first['replica']['world']):
        require(len(seq) == 2*size and set(seq) == set(ids), 'WORLD')
    from fault_injection.b3.service_model_manifest import check_members
    check_members(tuple(ids.values()))
    require(len({x['boot'] for x in ids.values()}) == 2*size, 'DUPLICATE_BOOT')
    for pair in zip(groups[0], groups[1]):
        require(all(ids[i]['replica']['dp'] == list(pair) for i in pair), 'DP_COLUMN')
    return groups


def ordered_workers(by_engine, groups, boots):
    """Validate a complete RPC result against the captured DP and TP rosters.

    Utility results are indexed by the client's engine order. Within one
    engine the executor's arrival order is independent of the TP group order.
    Never move a reply to another engine, or use a local worker number as rank.
    Negative acknowledgements must reach the caller for rollback.
    """
    require(len(groups) == len(by_engine) == 2 and set(by_engine) == {0, 1}
            and all(map(natural, by_engine)) and len(groups[0]) == len(groups[1]) > 0,
            'ENGINE_SET')
    members = tuple(groups[0]) + tuple(groups[1])
    require(all(map(natural, members)) and len(set(members)) == len(members)
            and set(boots) == set(map(str, members)) and all(type(b) is str and b for b in boots.values())
            and len(set(boots.values())) == len(members), 'MEMBERS_OR_BOOT')
    ordered = []
    for engine, group in enumerate(groups):
        rows = by_engine[engine]
        require(type(rows) in (tuple, list) and len(rows) == len(group), 'WORKER_COUNT')
        seen = {}
        for row in rows:
            require(type(row) is dict and natural(row.get('engine')) and row['engine'] == engine
                    and natural(row.get('rank')) and row['rank'] in group and row['rank'] not in seen
                    and row.get('boot') == boots[str(row['rank'])], 'MEMBERS_OR_BOOT')
            seen[row['rank']] = row
        ordered.extend((engine, r, seen[r]) for r in group)
    return ordered


class ReplicaDiscovery:
    """Uses the per-engine API exclusively. A missing engine is never a success."""
    def __init__(self, engine, args, timeout=45):
        self.engine, self.args, self.timeout = engine, args, timeout
        self.front = frontend(engine, args)
        self.api_pid = os.getpid()
        self.api_boot = os.urandom(16).hex()
        self.client = engine.engine_core
        self.groups = None

    async def _collect(self, stage, payload):
        require(self.client is self.engine.engine_core and self.front == frontend(self.engine, self.args),
                'CLIENT_DRIFT')
        result = await asyncio.wait_for(self.client.call_utility_all_async(
            'collective_rpc', 'dcat_service', self.timeout, (stage, payload), None), self.timeout)
        require(self.client is self.engine.engine_core and self.front == frontend(self.engine, self.args),
                'CLIENT_DRIFT')
        require(isinstance(result, (tuple, list)) and len(result) == 2, 'ENGINE_REPLY_COUNT')
        by_engine = dict(zip(self.front['engines'], result))
        for e, rows in by_engine.items():
            require(isinstance(rows, (tuple, list)) and len(rows) == self.front['width'],
                    'REPLY_COUNT_' + str(e))
            for x in rows:
                require(isinstance(x, dict) and x.get('ok') is True and x.get('stage') == stage
                        and x.get('run') == self.front['run'] and natural(x.get('engine'))
                        and x['engine'] == e and natural(x.get('rank')) and
                        type(x.get('boot')) is str and x['boot'], 'REPLY_' + str(e))
        return by_engine

    async def start(self):
        from fault_injection.b3.service_worker import software
        require(self.groups is None, 'ALREADY_STARTED')
        rows = await self._collect('identity', {})
        self.groups = verify_identity(self.front, rows, software()['sha256'])
        self.members = tuple(self.groups[0] + self.groups[1])
        identities = {x['rank']: x['identity'] for group in rows.values() for x in group}
        self.identity = [identities[i] for i in self.members]
        self.boots = {str(x['rank']): x['boot'] for x in self.identity}
        combined = {x['rank']: x.get('combined_startup') for group in rows.values() for x in group}
        if any(v is not None for v in combined.values()):
            self.combined_startup = tuple(combined[i] for i in self.members)
        pairs = {x['rank']: x.get('persistent_startup') for group in rows.values() for x in group}
        if any(v is not None for v in pairs.values()):
            self.persistent_startup = tuple(pairs[i] for i in self.members)

    async def rpc(self, stage, **payload):
        require(self.groups is not None and stage in ('resolve', 'status')
                and set(payload) == ({'names'} if stage == 'resolve' else set()), 'OPERATION')
        rows = await self._collect(stage, dict(payload, boots=self.boots))
        groups = (self.groups[0], self.groups[1])
        return [row for _, _, row in ordered_workers(rows, groups, self.boots)]

def inventory_receipt(identity, report):
    """Reconcile the reported physical references without inspecting user weights."""
    from fault_injection.b3.service_projection_binding import stamp
    from fault_injection.b3.environment import fingerprint

    records = report['records']
    require(report['profile'] == identity['profile'] and report['executable'] is False
            and report['calls_observed'] is False and report['qualification_granted'] is False
            and all(natural(report[k]) for k in ('declared', 'selected', 'referenced', 'modules'))
            and len(records) == report['selected'] == report['declared'] > 0, 'INVENTORY_SCOPE')
    roles = [(r['role'], r['layer']) for r in records]
    require(all(isinstance(k, str) and k and natural(layer) for k, layer in roles)
            and len(set(roles)) == len(records), 'INVENTORY_ROLES')
    selection = fingerprint(dict(plan=report['manifest'], profile=report['profile'],
                                 scope=report['artifact_scope'], roles=sorted(roles)))
    require(selection == report['selection'] and
            fingerprint(dict(epoch=identity['boot'], identity=stamp(identity),
                             selection=selection, records=records)) == report['binding'],
            'INVENTORY_BINDING')
    paths = [r['path'] for r in records if 'path' in r]
    require(all(isinstance(path, str) and path for path in paths)
            and all('path' in r or r.get('reason') for r in records)
            and len(paths) == report['referenced'] and len(set(paths)) == report['modules'],
            'INVENTORY_COUNTS')
    # One physical object can represent several logical readers. Do not
    # expand that into a claim about what any particular variant can write.
    keys = ('role','layer','logical','path','method','fused_widths','reason')
    return dict(selection=selection, manifest=report['manifest'], binding=report['binding'],
                referenced=len(paths), modules=len(set(paths)),
                declared=len(records), scope=report['artifact_scope'],
                records=[{k:r[k] for k in keys if k in r} for r in records])


def capture_id(front, phase):
    """One discovery per service launch and phase, shared by all visible APIs."""
    require(phase in ('startup','before_stop','shutdown'), 'PHASE')
    require(isinstance(front.get('run'),str) and re.fullmatch('[0-9a-f]{32}',front['run']), 'RUN_ID')
    scope=[front[k] for k in ('run','profile','port','api_count')]
    return sha256(json.dumps([*scope,phase],separators=(',',':')).encode()).hexdigest()


def merge_views(records, *, startup=None):
    """Join a single phase from all API processes. This grants no control."""
    require(type(records) is list and records, 'NO_API')
    first = records[0]
    front = first['frontend']
    count = front['api_count']
    require(natural(count) and count == len(records), 'API_COUNT')
    phase = first.get('phase')
    operation = capture_id(front,phase)
    previous = {}
    prior = {}
    if phase=='startup':
        require(startup is None, 'UNEXPECTED_STARTUP')
    else:
        require(type(startup) is list and startup and startup[0].get('phase')=='startup',
                'STARTUP_REQUIRED')
        prior = merge_views(startup)
        previous={x['frontend']['api_index']:x for x in startup}
    indexes = set()
    roster = {}
    by_engine = {}
    for record in records:
        other = record['frontend']
        index = other['api_index']
        require(natural(index) and index < count and index not in indexes and
                dict(other, api_index=front['api_index']) == front, 'API_IDENTITY')
        indexes.add(index)
        pid,boot=record.get('api_pid'),record.get('api_boot')
        require(natural(pid) and pid>0 and type(boot) is str and re.fullmatch('[0-9a-f]{32}',boot)
                and all(r['boot']!=boot and r['pid']!=pid for r in roster.values()), 'API_PROCESS')
        roster[index]=dict(pid=pid,boot=boot)
        require(record.get('phase')==phase and record.get('operation')==operation,'PHASE')
        if previous:
            start=previous.get(index)
            require(start and all(start[k]==record[k] for k in
                    ('frontend','api_boot','api_pid','identity','members','tp_groups')) and
                    record.get('startup_sha256')==sha256(json.dumps(start,sort_keys=True,
                                            ensure_ascii=False).encode()).hexdigest(), 'STARTUP_DRIFT')
        else:
            require('startup_sha256' not in record,'UNEXPECTED_STARTUP')
        require(
                all(record[k] is False for k in ('plugin','control_enabled','bindings',
                                                 'qualification_granted','calls_observed')) and
                all(record[k] == first[k] for k in ('members', 'identity', 'tp_groups')),
                'API_DRIFT')
        members = list(first['members'])
        require(all(map(natural, record['members'])) and all(natural(x['rank']) for x in record['identity'])
                and len(members) == len(first['identity']) == 2 * front['width']
                and [x['rank'] for x in first['identity']] == members, 'API_WORKERS')
        for stage, key in (('status', 'status'), ('resolve', 'sites')):
            require([row['rank'] for row in record[key]] == members, 'API_WORKERS')
            for x, row in zip(first['identity'], record[key]):
                require(natural(row['rank']) and natural(row['engine'])
                        and row['ok'] is True and row['boot'] == x['boot'] and row['stage'] == stage
                        and row['run'] == front['run'] and row['engine'] == x['replica']['engine'],
                        'API_RECEIPT')
                if stage == 'status':
                    require(row['binding'] is row['trace'] is None and
                            row['report'] == dict(idle=True, pins=0) and row['report']['idle'] is True
                            and natural(row['report']['pins']), 'WORKER_BUSY')
                else:
                    require(row['sites'] and all(site.get('reason') and 'permit' not in site
                            for site in row['sites'].values()), 'API_AUTHORITY')
        require(record['sites'] == first['sites'], 'API_SITE_DRIFT')
    for x in first['identity']:
        by_engine.setdefault(x['replica']['engine'], []).append(
            dict(identity=x, rank=x['rank'], boot=x['boot']))
    require(set(by_engine) == {0, 1}, 'ENGINE_SET')
    groups = verify_identity(front, by_engine, first['identity'][0]['software']['sha256'])
    require(len(first['tp_groups']) == 2 and all(all(map(natural,g)) for g in first['tp_groups'].values())
            and {str(k):v for k,v in first['tp_groups'].items()} == {str(k):v for k,v in groups.items()}
            and members == groups[0]+groups[1], 'TP_ORDER')
    result = dict(run=front['run'], port=front['port'], apis=sorted(indexes), tp=groups,
                api_roster=roster, phase=phase, operation=operation, api_count=count,
                profile=front['profile'], width=front['width'], lb=front['lb'],
                development_only=front['width']==1,
                ep=first['identity'][0]['ep'], boots={x['rank']:x['boot'] for x in first['identity']},
                async_scheduling=first['identity'][0]['async_scheduling'], prefix=first['identity'][0]['prefix'],
                qualification_granted=False, control_enabled=False)
    from fault_injection.b3.service_catalogue import TP_NAME
    if any(TP_NAME in row['sites'] for row in first['sites']):
        from .service_replica_target import tp_inventory
        try:
            result['tp_inventory'] = tp_inventory(result, first['identity'], first['sites'])
        except (KeyError, ValueError, TypeError, IndexError, RuntimeError) as exc:
            # A failed route proof is local to this role. The full roster,
            # launch, and idle checks above still apply to every role.
            result['tp_inventory'] = dict(candidate_only=False, control_enabled=False,
                                          qualification_granted=False, calls_observed=False,
                                          reason=type(exc).__name__ + ' ' + str(exc)[:160])
    if (any('expert_slots' in r.get('projection_inventory',{}) for r in first['sites'])
            or 'expert_inventory' in prior):
        from .service_replica_target import expert_inventory
        try:
            result['expert_inventory'] = expert_inventory(result,first['identity'],first['sites'],
                    prior=prior.get('expert_inventory') if previous else None)
        except (KeyError,ValueError,TypeError,IndexError,RuntimeError,AttributeError,ImportError,OSError) as exc:
            result['expert_inventory'] = dict(complete=False, control_enabled=False,
                    qualification_granted=False, consumption_proven=False, recovery_proven=False,
                    reason=type(exc).__name__+' '+str(exc)[:160])
    if front['profile']=='v41' and (any('projection_inventory' in r for r in first['sites'])
            or 'query_inventory' in prior):
        from .service_replica_target import query_inventory
        try:
            check = query_inventory(result, first['identity'], first['sites'])
            if previous:
                before = prior.get('query_inventory', {})
                require(before.get('workers') == check['workers'], 'V41_BINDING_DRIFT')
            result['query_inventory'] = check
        except (KeyError, ValueError, TypeError, IndexError, RuntimeError, AttributeError,
                ImportError, OSError) as exc:
            result['query_inventory'] = dict(candidate_only=False, complete=False,
                    control_enabled=False, qualification_granted=False, calls_observed=False,
                    reason=type(exc).__name__ + ' ' + str(exc)[:160])
    return result
