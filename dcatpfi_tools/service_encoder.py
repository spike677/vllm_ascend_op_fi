"""Local visual embedding invalidation while the ordinary service fence is held."""

from fault_injection.b3.service_catalogue import PATCH_NAMES
from fault_injection.b3.service_visual_cache import verify_drained, verify_empty
from .service_engine import boundary


async def encoder_fence(engine, rpc, ctx, token, stage, name, role):
    model = {'qkv':'q4','index_query':'v41'}.get(role)
    if name not in PATCH_NAMES or not model or stage not in ('drained','applied','rolled_back'):
        raise RuntimeError('PATCH_ENCODER_SCOPE')
    # This call checks the pause token, request drain and absence of external
    # encoder connectors on the EngineCore that owns the scheduler.
    before = await boundary(engine,'encoder_inspect',token)
    stamp = ctx.stamp()

    async def snapshot():
        rows = await rpc('encoder_state',stamp=stamp,name=name)
        if (not isinstance(rows,list) or tuple(r.get('rank') for r in rows)!=ctx.ranks or
                any(r.get('ok') is not True or r.get('stage')!='encoder_state'
                    or not isinstance(r.get('encoder'),dict)
                    or any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in stamp.items())
                    for r in rows)):
            raise RuntimeError('PATCH_STALE_ENCODER_PROOF')
        return rows

    prior = await snapshot()
    verify_drained(before, prior, ctx.ranks, model)
    if stage == 'drained':
        return dict(before=before,workers=prior,invalidated=False)
    # This is distinct from resetting prefix KV or purging MM processor data.
    # It is also required when the business service disables prefix caching.
    result = await engine.reset_encoder_cache()
    if result is not None and result is not True:
        raise RuntimeError('PATCH_ENCODER_RESET_REFUSED')
    rows = await snapshot()
    after = await boundary(engine,'encoder_inspect',token)
    verify_empty(after,rows,ctx.ranks,model)
    return dict(before=before,before_workers=prior,after=after,workers=rows,invalidated=True)
