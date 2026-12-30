"""Pin the measured topology for one native precision service per process."""
from .config import settings, check
from ..service_snapshot_budget import Region, inventory, OBJECT, BUDGET

_layout = None


def pcp_declared():
    if not settings():
        return False
    from ..service_model_manifest import service
    rule = service().release.native_document['layer_roles']['roles']['residual_destination']
    return (rule or {}).get('adapters') == ['pcp_restore']


def geometry(plan, tp, ep_width):
    """Check declared physical splits. MLA index queries are replicated."""
    g = plan['geometry']
    q, kv = g['num_attention_heads'], g['num_key_value_heads']
    check(q % tp == 0 and (kv % tp == 0 or tp % kv == 0), 'TP_HEAD_PARTITION')
    for key in ('intermediate_size', 'moe_intermediate_size'):
        if key in g and not (key == 'moe_intermediate_size' and ep_width):
            check(g[key] % tp == 0, 'TP_PARTITION:' + key)
    experts = g.get('num_experts', g.get('n_routed_experts'))
    if ep_width and experts is not None:
        check(experts % ep_width == 0, 'EP_PARTITION')


def pin(pc):
    global _layout
    cfg = settings()
    if not cfg:
        return
    from ..service_model_manifest import service
    from .adapters import probe
    adapter = probe(service().release.native_document)
    dp, tp, ep = pc.data_parallel_size, pc.tensor_parallel_size, pc.enable_expert_parallel
    cp = pcp_declared()
    check(not cp or (adapter.cache == 'separate' and (dp,tp,ep) == (1,1,False)), 'PCP_LAYOUT')
    check(type(ep) is bool and all(type(i) is int and i > 0 for i in (dp, tp))
          and pc.pipeline_parallel_size == pc.decode_context_parallel_size == 1
          and (pc.prefill_context_parallel_size>1 if cp else pc.prefill_context_parallel_size==1), 'PARALLEL_AXES')
    geometry(service().release.native_document['projection'], tp, dp * tp if ep else None)
    across = adapter.cache == 'separate' and ep and dp > 1
    routes = adapter.cache == 'joint' and ep and dp > 1
    value = (cfg, dp, tp, ep, routes, across)
    check(_layout in (None, value), 'PARALLEL_DRIFT')
    _layout = value


def native_ep():
    return _layout is not None and settings() == _layout[0] and _layout[-1]


def joint_routes():
    return _layout is not None and settings() == _layout[0] and _layout[-2]


def expert_budget(layers):
    """Read-only lower bound from all locally owned packed expert allocations.

    A negative budget proof never supplies a witness or selects a writer. Even
    explicit restart consent cannot turn an unreviewed encoding into a target.
    """
    import torch
    regions = []
    for layer in layers:
        for key in ('w13_weight', 'w2_weight'):
            weight = getattr(layer.module, key)
            storage = weight.untyped_storage()
            size = storage.nbytes()
            check(weight.dtype == torch.int32 and weight.ndim == 3 and weight.storage_offset() == 0
                  and size >= weight.numel() * weight.element_size() > 0, 'EXPERT_PACKED_STORAGE')
            regions.append(Region(layer.path + '.' + key, storage.data_ptr(), size,
                                  'packed_w4_int32', 'weight', backing=size))
    facts = inventory(regions, 'weight', (OBJECT['weight'], BUDGET['weight']))
    check(facts['allocations'] == facts['logical'] and
          any(g['reason'] in ('OBJECT_LIMIT', 'SET_LIMIT') for g in facts['gaps']), 'EXPERT_BUDGET')
    return dict(reason='RESTART_AUTHORIZATION_REQUIRED', executable=False,
                budget=dict(facts, recovery='RESTART_REQUIRED'))
