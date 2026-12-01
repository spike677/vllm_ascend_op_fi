"""Deterministic in-process arrival schedule, using real engine requests."""
def generate_mixed(llm,prompts,params,stage):
    engine=llm.llm_engine
    assert type(engine.engine_core).__name__=='InprocClient','MIXED_BATCH_REQUIRES_INPROC'
    ids=[];finished={};started=set();mapping=[]
    def add(index):
        external=f'{stage}-r{index}'
        internal=engine.add_request(external,prompts[index],params)
        assert internal in engine.output_processor.external_req_ids[external],'ENGINE_ID_MAPPING_UNPROVEN'
        ids.append(external);mapping.append({'external':external,'internal':internal})
    for i,prompt in enumerate(prompts[:7]):
        add(i)
    while len(started)<7:
        outputs=engine.step()
        for result in outputs:
            if result.outputs and len(result.outputs[0].token_ids)>=2:started.add(result.request_id)
            if result.finished:finished[result.request_id]=result
        assert engine.has_unfinished_requests(),'EARLY_REQUEST_COMPLETION'
    add(7)
    while engine.has_unfinished_requests():
        for result in engine.step():
            if result.finished:finished[result.request_id]=result
    assert set(ids)==set(finished),f'REQUEST_OUTPUT_JOIN_FAILED:{ids}:{list(finished)}'
    return [finished[rid] for rid in ids],mapping
