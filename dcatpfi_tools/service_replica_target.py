"""Cross-check replicated visual targets in a measured DP2 census.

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
