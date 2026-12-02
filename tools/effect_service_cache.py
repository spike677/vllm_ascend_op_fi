"""Test-only, bounded CPU baseline storage for one actual Worker lifetime.

No model tensor or fault lease is retained. Immutable CPU logits are shared by
reference with a single temporary observer and explicitly released at service end.
"""
import copy

MAXIMUM_BYTES=134217728


def save(worker,key,observer):
    if not isinstance(key,str) or not key:raise ValueError('SERVICE_CACHE_KEY_REQUIRED')
    cache=getattr(worker,'_effect_service_cache',{})
    if key in cache:raise ValueError('SERVICE_CACHE_ALREADY_EXISTS')
    if observer.phase is not None or observer.pending is not None:raise ValueError('SERVICE_CACHE_PHASE_ACTIVE')
    if not observer.statistics.saved or not observer.reference:raise ValueError('SERVICE_CACHE_BASELINE_REQUIRED')
    size=observer.statistics.bytes
    if sum(r['bytes'] for r in cache.values())+size>MAXIMUM_BYTES:raise ValueError('SERVICE_CACHE_RAM_BUDGET_EXCEEDED')
    for vector,_,_ in observer.statistics.saved.values():
        if vector.device.type!='cpu':raise ValueError('SERVICE_CACHE_CPU_ONLY')
    row=dict(runner=worker.model_runner,model=worker.model_runner.model,
        saved=observer.statistics.saved,bytes=size,references=copy.deepcopy(observer.reference),
        prompts=copy.deepcopy(observer.prompts),image_inputs=copy.deepcopy(observer.image_inputs))
    cache[key]=row;worker._effect_service_cache=cache
    observer.statistics.saved={};observer.statistics.bytes=0
    result=observer.close();result['service_cache_bytes']=sum(r['bytes'] for r in cache.values())
    return result


def restore(worker,key,observer):
    row=getattr(worker,'_effect_service_cache',{}).get(key)
    if row is None:raise ValueError('SERVICE_CACHE_NOT_FOUND')
    if row['runner'] is not worker.model_runner or row['model'] is not worker.model_runner.model:
        raise ValueError('SERVICE_CACHE_ACTUAL_MODEL_CHANGED')
    if observer.statistics.saved or observer.reference or observer.phase is not None:
        raise ValueError('SERVICE_CACHE_REQUIRES_FRESH_OBSERVER')
    observer.statistics.saved=dict(row['saved']);observer.statistics.bytes=row['bytes']
    observer.reference=copy.deepcopy(row['references']);observer.prompts=copy.deepcopy(row['prompts'])
    observer.image_inputs=copy.deepcopy(row['image_inputs'])
    return dict(rank=worker.rank,cache_key=key,service_cache_bytes=sum(r['bytes'] for r in worker._effect_service_cache.values()))


def release(worker):
    if hasattr(worker,'_effect_raw'):raise ValueError('SERVICE_CACHE_OBSERVER_STILL_ACTIVE')
    cache=getattr(worker,'_effect_service_cache',{})
    before=sum(r['bytes'] for r in cache.values())
    for row in cache.values():row['saved'].clear()
    cache.clear()
    if hasattr(worker,'_effect_service_cache'):del worker._effect_service_cache
    return dict(rank=worker.rank,released_cpu_bytes=before,service_cache_bytes=0)
