"""Join prepared-runner LM-head mutation to its real sample-stage consumers.

The execute frame is already closed. Only this frame's sampling delta is added;
no counters are synthesized, no operator replayed and no admission relaxed.
"""
def invoke(adapter, wrapped, *args, **kwargs):
    r=adapter.runtime
    if r.owner is None or r.recipe['kind']!='matmul' or getattr(r,'daily_suspended',False):
        return wrapped(*args,**kwargs)
    evidence=r.frame_evidence if getattr(r,'measurement',False) else None
    record=None
    if evidence is not None:
        if evidence.pending_sample is not None or not evidence.rows:
            raise ValueError('B3_MATMUL_SAMPLE_FRAME_REQUIRED')
        record=evidence.rows[-1]
        expected=dict(rank=r.rank,sequence=r.sequence,owner=r.owner,generation=r.generation,recipe_sha256=r.recipe_sha256)
        if any(record.get(k)!=v for k,v in expected.items()):
            raise ValueError('B3_MATMUL_SAMPLE_FRAME_IDENTITY_CHANGED')
        if set(record['scheduled'])!=set(r.request_ids) or record.get('consumer_boundary')=='sample_tokens':
            raise ValueError('B3_MATMUL_SAMPLE_FRAME_ALREADY_USED_OR_FOREIGN')
    before=r.counts.clone() if record is not None else None
    from .runtime import Consumption
    with Consumption(r):
        result=wrapped(*args,**kwargs)
    if r.pending:
        from .daily_recovery import unproven
        if not unproven(r,'B3_SAMPLER_CONSUMER_UNPROVEN'):
            r.failure=r.failure or 'B3_SAMPLER_CONSUMER_UNPROVEN'
        r._record_unconsumed();r._trace_unconsumed()
        r.pending.clear();r.pending_origins.clear()
    if record is not None:
        evidence.expect_sample(record)
        evidence.finish_sample(rank=r.rank,sequence=r.sequence,owner=r.owner,generation=r.generation,
            counts_before=before,counts=r.counts,failure=r.failure)
    return result
