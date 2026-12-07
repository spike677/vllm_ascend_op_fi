"""Ensure a bounded visual validation actually executes the image encoder."""
import asyncio

def has_image(data):
    return any(isinstance(m,dict) and isinstance(m.get('content'),list) and
        any(isinstance(c,dict) and c.get('type')=='image_url' for c in m['content'])
        for m in data.get('messages',[]))

async def prepare(engine,gate,data):
    if not has_image(data):return
    if not gate.closing or gate.inflight:raise ValueError('M2_VISUAL_EXCLUSIVE_GATE_REQUIRED')
    reset=getattr(engine,'reset_encoder_cache',None)
    if not callable(reset):raise ValueError('M2_ENCODER_CACHE_RESET_UNAVAILABLE')
    # Completion of this API is only a prerequisite. M2 still requires actual
    # visual target hit/consumption; cache-reset return alone grants nothing.
    await asyncio.wait_for(reset(),30)
