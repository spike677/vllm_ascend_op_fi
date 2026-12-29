"""Cross-rank admission for the two distinct readers of projection outputs."""
from .quant_squeeze_v2 import require
from .service_catalogue import NONFINITE


def validate_group(sites, members, spec):
    require(len(sites) == len(members) > 0 and len(set(members)) == len(members)
            and spec.role == NONFINITE, 'NONFINITE_MEMBERS')
    if sites[0]['method'] == 'Q4Nonfinite':
        from .service_reduction_site import validate_group as validate_head
        return validate_head(sites, members, spec)
    first = sites[0]
    for i, site in enumerate(sites):
        d, owner = site['dispatch'], site['ownership']
        require(site['method'] == 'V41Nonfinite' and site['role'] == spec.role.key
                and site['site'] == first['site'] == f"language_model.model.layers.{d['layer']}.mlp.shared_experts.down_proj"
                and owner['members'] == list(members) and owner['member'] == i
                and owner['layout'] == d['layout'] and d == first['dispatch']
                and d['consumer'] == spec.role.reader('v41') and d['columns'] == spec.gain == 1
                and d['layer'] + 1 == d['depth'] and d['path'] == 'A8_INT_FUSED'
                and d['layout'] in ('TENSOR_PARALLEL','SHARED_EXPERT_DATA_PARALLEL_ONLY'),
                'NONFINITE_SHARED_GROUP')
        if 'replay_source' in d:
            idx = d['layer'] - d['replay_start']
            require(0 <= idx < d['layer'] and d['replay_source'] ==
                    f"language_model.model.layers.{idx}.mlp.shared_experts.down_proj"
                    and d['replay_replica'].keys() == site['replica'].keys()
                    and all(v['shape'] == site['replica'][k]['shape'] and
                            v['dtype'] == site['replica'][k]['dtype']
                            for k,v in d['replay_replica'].items()),'NONFINITE_REPLAY_GROUP')
        w = site['operands']['weight']
        require(w['dtype'] == 'torch.int8' and all(n > 0 for n in w['shape'])
                and w['shape'] == [d['intermediate'], d['hidden']]
                and site['replica'] == first['replica'], 'NONFINITE_SHARED_WEIGHT')
        if d['layout'] == 'SHARED_EXPERT_DATA_PARALLEL_ONLY':
            require(site['operands'] == first['operands'], 'NONFINITE_SHARED_REPLICA')
