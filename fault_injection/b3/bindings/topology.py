"""Pin the measured topology for one native precision service per process."""
from .config import settings, check
from ..service_snapshot_budget import Region, inventory, OBJECT, BUDGET

_layout = None


def restore_rule(doc):
    cfg=doc['layer_roles']
    role=cfg['roles']['residual_destination'] or {}
    return cfg.get('pcp') or (role if role.get('adapters')==['pcp_restore'] else None)


def pcp_size():
    # API and Workers pin the actual dimensions. CLI processes use only the
    # current service epoch, never the previous owner's deployment.
    cfg=settings()
    if not cfg:
        return 1
    if _layout is not None and _layout[0]==cfg:
        return _layout[4]
    if cfg.current.is_file():
        path=cfg.directory()/'pcp_size'
        if path.is_file():
            size=int(path.read_text(encoding='ascii'))
            check(size>0,'PCP_SIZE')
            return size
    return 1


def pcp_declared():
    if not settings():
        return False
    from ..service_model_manifest import service
    doc=service().release.native_document
    rule=restore_rule(doc)
    return bool(rule and (pcp_size()>1 or rule==doc['layer_roles']['roles']['residual_destination']))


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
    cp = pc.prefill_context_parallel_size
    doc=service().release.native_document
    rule=restore_rule(doc)
    check((cp==1 and not (rule and rule==doc['layer_roles']['roles']['residual_destination']))
          or (cp>1 and rule is not None), 'PCP_LAYOUT')
    check(type(ep) is bool and all(type(i) is int and i > 0 for i in (dp, tp, cp))
          and pc.pipeline_parallel_size == pc.decode_context_parallel_size == 1, 'PARALLEL_AXES')
    geometry(service().release.native_document['projection'], tp, dp * tp * cp if ep else None)
    across = adapter.cache == 'separate' and ep and dp > 1
    routes = adapter.cache == 'joint' and ep and dp > 1
    value = (cfg, dp, tp, ep, cp, routes, across)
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
