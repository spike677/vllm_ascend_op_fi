"""Deterministic in-process arrival schedule, using real engine requests."""
def generate_mixed(llm,prompts,params,stage):
    engine=llm.llm_engine
    assert type(engine.engine_core).__name__=='InprocClient','MIXED_BATCH_REQUIRES_INPROC'
    ids=[];finished={};started=set()
    for i,prompt in enumerate(prompts[:7]):
        ids.append(engine.add_request(f'{stage}-r{i}',prompt,params))
    while len(started)<7:
        outputs=engine.step()
        for result in outputs:
            if result.outputs and len(result.outputs[0].token_ids)>=2:started.add(result.request_id)
            if result.finished:finished[result.request_id]=result
        assert engine.has_unfinished_requests(),'EARLY_REQUEST_COMPLETION'
    ids.append(engine.add_request(f'{stage}-r7',prompts[7],params))
    while engine.has_unfinished_requests():
        for result in engine.step():
            if result.finished:finished[result.request_id]=result
    assert set(ids)==set(finished),'REQUEST_OUTPUT_JOIN_FAILED'
    return [finished[rid] for rid in ids]
