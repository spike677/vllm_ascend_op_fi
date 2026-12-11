"""Host recovery of reviewed request caches; separate from output comparison."""
import asyncio
from .b3_inject_proof import by_rank, clean_audit


def for_engine(engine):
    async def recover(plan, control):
        if not control.gate.closing or control.gate.inflight or control.active is not None:
            raise RuntimeError('P3_STATE_EXCLUSIVE_CLEAN_BOUNDARY_REQUIRED')
        clean_audit(await control.bounded_rpc('audit', {}), control.members)
        # False is not presumed to mean active requests: remote transfers may
        # also hold blocks. Unknown causes go to whole-instance recovery.
        reset = await asyncio.wait_for(engine.reset_prefix_cache(
            reset_running_requests=False, reset_connector=True), 30)
        if reset is not True:
            raise RuntimeError('P3_PREFIX_RESET_UNPROVEN_REBUILD_REQUIRED')
        if plan['profile'] == 'vision':
            await asyncio.wait_for(engine.reset_encoder_cache(), 30)
        boots = {str(r['rank']):r['value']['boot_id'] for r in control.catalogue}
        payload = dict(boot_ids=boots, prefix_reset_confirmed=True, phase='prepare')
        prepared = by_rank(await control.bounded_rpc('request_state_reset',payload), control.members)
        if not all(v.get('prepared') is True and v.get('boot_id') == boots[str(r)]
            and v.get('token') for r,v in prepared.items()):
            raise RuntimeError('P3_STATE_ALL_WORKERS_NOT_PREPARED')
        payload.update(phase='commit', tokens={str(r):v['token'] for r,v in prepared.items()})
        rows = await control.bounded_rpc('request_state_reset',payload)
        by_rank(rows, control.members)
        clean_audit(await control.bounded_rpc('audit', {}), control.members)
        return dict(mode='STATE_RESET', workers=rows, prefix_cache_reset=True,
                    encoder_cache_reset=plan['profile']=='vision')
    return recover


def prefix_for_engine(engine):
    async def reset(control):
        if not control.gate.closing or control.gate.inflight:
            raise RuntimeError('C3_PREFIX_EXCLUSIVE_BOUNDARY_REQUIRED')
        await control.quiesce()
        result=await asyncio.wait_for(engine.reset_prefix_cache(
            reset_running_requests=False,reset_connector=True),30)
        if result is not True:
            raise RuntimeError('C3_PREFIX_RESET_UNPROVEN_REBUILD_REQUIRED')
        return dict(prefix_cache_reset=True,running_requests_reset=False)
    return reset
