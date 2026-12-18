"""Cross-check replicated visual and communication targets in a measured DP2 census.

Read-only matching never supplies an activation grant. The complete launch and
ordered memberships must still agree at activation and on the pinned binding.
"""
from dataclasses import dataclass

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_admission import location_identity
from fault_injection.b3.service_catalogue import CONTRACTS, PATCH_NAMES
from .service_replicas import verify_identity
from .service_transition_evidence import _check as require


@dataclass(frozen=True)
class VisualTarget:
    name: str
    site: str
    model: str
    launch: str
    workers: tuple
    ep: tuple
    software: str
    digest: str

    def validate(self, census):
        roster = tuple((r, census['boots'][r], i) for i in (0, 1) for r in census['tp'][i])
        require(self.name in PATCH_NAMES and self.model == census['profile']
                and self.launch == census['operation'] and self.ep == tuple(census['ep'])
                and self.workers == roster, 'STALE_VISUAL_TARGET')


def visual_target(census, identity, sites, name, *, software):
    """Resolve the actual two groups independently before comparing both replicas."""
    from fault_injection.b3.service_visual_site import validate_group
    require(name in PATCH_NAMES and type(software) is str and len(software) == 64, 'VISUAL_SCOPE')
    spec = CONTRACTS[name]
    model = census['profile']
    tp = census['tp']
    ranks = tuple(tp[0]) + tuple(tp[1])
    require(type(identity) is dict and type(sites) is dict
            and all(type(k) is int for k in (*identity, *sites))
            and set(sites) == set(identity) == set(ranks), 'VISUAL_WORKERS')
    groups = {i: [dict(rank=r, identity=identity[r], boot=census['boots'][r]) for r in tp[i]]
              for i in (0, 1)}
    require(verify_identity(census, groups, software) == tp, 'VISUAL_TP')
    require(census['ep'] == identity[ranks[0]]['ep'], 'VISUAL_EP')
    site = ('visual' if model == 'q4' else 'vision') + '.patch_embed.proj'
    method = 'Q4Visual' if model == 'q4' else 'V41Visual'
    launch = census['operation']
    first = sites[ranks[0]]
    workers, witnesses = [], []
    for engine in (0, 1):
        validate_group([sites[r] for r in tp[engine]], tp[engine], spec)
        for r in tp[engine]:
            record, x = sites[r], identity[r]
            runtime = x['runtime']
            require(runtime['prefix'] is x['prefix'] is census['prefix']
                    and runtime['asynchronous'] is x['async_scheduling'] is census['async_scheduling']
                    and runtime['eager'] is True and runtime['runner'] == ('v2' if model=='q4' else 'v1')
                    and all(runtime[k] is False for k in ('dbo','external_kv','speculative','lora'))
                    and all(type(runtime[k]) is int and runtime[k] == 1 for k in ('pcp','dcp','pp')),
                    'VISUAL_RUNTIME')
            route = record['dispatch']
            require(record['site'] == site and record['method'] == method
                    and record['role'] == spec.role.key and route['model'] == model
                    and type(route['images']) is int and all(type(v) is int for v in route['group'])
                    and all(type(record['ownership'][k]) is int for k in ('rank','ordinal'))
                    and record['operands'] == first['operands']
                    and dict(route, group=[]) == dict(first['dispatch'], group=[]),
                    'VISUAL_REPLICA_DRIFT')
            expected = location_identity(x, site, method, record['ownership'],
                                         dict(operands=record['operands'], role=spec.role.version, dispatch=route))
            require(record.get('witness') == expected, 'VISUAL_WITNESS')
            workers.append((r, x['boot'], engine))
            witnesses.append(expected)
    digest = fingerprint(dict(launch=launch, workers=workers, witnesses=witnesses,
                              name=name, version=spec.version, gain=spec.gain, mode=spec.mode))
    return VisualTarget(name, site, model, launch, tuple(workers), tuple(census['ep']), software, digest)

def tp_inventory(census, identities, rows):
    """Validate each ordinary TP group after collecting the complete DP census.

    No activation adapter, operation ballot, cross-engine reduction or trial
    grant is created here. An idle engine must still report its full roster.
    """
    from fault_injection.b3.service_catalogue import TP_NAME
    from fault_injection.b3.service_tp_site import ordered_projection, validate_group
    spec = CONTRACTS[TP_NAME]
    model = census['profile']
    groups = census['tp']
    order = list(groups[0]) + list(groups[1])
    ids = {x['rank']: x for x in identities}
    require(len(ids) == len(identities) == len(order) and set(order) == set(ids)
            and [r['rank'] for r in rows] == order and set(census['boots']) == set(order),
            'TP_WORKERS')
    workers = {r['rank']:r for r in rows}
    software = ids[order[0]]['software']['sha256']
    require(verify_identity(census, {e:[dict(identity=ids[r],rank=r,boot=census['boots'][r])
                                       for r in groups[e]] for e in (0,1)}, software) == groups
            and ids[order[0]]['ep'] == census['ep'], 'TP_CENSUS')
    records, rejected = {}, []
    for r in order:
        row = workers[r]
        x = ids[r]
        require(row['engine'] == x['replica']['engine'] and row['run'] == census['run']
                and row['boot'] == x['boot'] and row['ok'] is True and row['stage'] == 'resolve',
                'TP_RESOLVE')
        record = row['sites'][TP_NAME]
        require('permit' not in record, 'TP_PERMISSION')
        if record.get('candidate_only') is not True:
            rejected.append(dict(engine=row['engine'],rank=r,reason=record['reason']))
        else:
            require(record['reason'] == 'DP2_READ_ONLY', 'TP_CANDIDATE')
            records[r] = record
    result = dict(engines=[dict(engine=e, members=groups[e]) for e in (0,1)],
                  rejected=rejected, control_enabled=False, calls_observed=False,
                  qualification_granted=False, candidate_only=False)
    if rejected:
        return result
    first = records[order[0]]
    witness = []
    for engine in (0,1):
        members = groups[engine]
        validate_group([records[r] for r in members], members, spec, discovery_model=model)
        for r in members:
            x, record = ids[r], records[r]
            route = record['dispatch']
            require(ordered_projection(x, model) == census['width']
                    and record['site'] == first['site'] and record['operands'] == first['operands']
                    and dict(route,group=[],group_name='') == dict(first['dispatch'],group=[],group_name=''),
                    'TP_REPLICA_DRIFT')
            expected = location_identity(x, record['site'], record['method'], record['ownership'],
                                         dict(operands=record['operands'],role=spec.role.version,
                                              dispatch=route))
            require(record['witness'] == expected, 'TP_WITNESS')
            witness.append([engine,r,x['boot'],expected])
        result['engines'][engine]['group_name'] = records[members[0]]['dispatch']['group_name']
    return dict(result, candidate_only=True, site=first['site'], target=fingerprint(dict(
        run=census['run'], profile=model, api_count=census['api_count'], ep=census['ep'],
        groups=[groups[0],groups[1]], witnesses=witness, name=TP_NAME, version=spec.version,
        mode=spec.mode, gain=spec.gain)))
