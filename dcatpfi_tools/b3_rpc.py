"""Bounded worker control; mutations include full-tensor snapshots and proofs."""
import asyncio

def timeout_for(action):
    return 180 if action in ('bootstrap','enable','clean','rollback_if_owner') else 30

async def engine_rpc(engine, action, payload):
    seconds=timeout_for(action)
    try:
        return await asyncio.wait_for(engine.collective_rpc('demoncat_b3',args=(action,payload)),seconds)
    except asyncio.TimeoutError as error:
        raise TimeoutError('B3_WORKER_RPC_TIMEOUT:'+action+':'+str(seconds)+'s') from error
