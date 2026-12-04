"""Bounded capture of actual processed canary tokens during trusted startup."""

def control(worker, action, payload):
    if payload:raise ValueError('DEPLOYMENT_CAPTURE_NO_OPTIONS')
    runner=worker.model_runner
    if action=='capture_start':
        from .qwen38.bootstrap import idle
        idle(worker)
        if hasattr(worker,'_dcat_startup_capture'):raise ValueError('DEPLOYMENT_CAPTURE_ALREADY_INSTALLED')
        original=runner.execute_model;rows=[];overflow=[False]
        def execute(scheduler,*args,**kwargs):
            for request in scheduler.scheduled_new_reqs:
                if len(rows)>=8:
                    overflow[0]=True
                    continue
                rows.append(dict(id=request.req_id,tokens=list(request.prompt_token_ids)))
            return original(scheduler,*args,**kwargs)
        runner.execute_model=execute
        worker._dcat_startup_capture=(runner,execute,rows,overflow)
        return dict(status='CAPTURE_ARMED')
    if action=='capture_stop':
        state=getattr(worker,'_dcat_startup_capture',None)
        if state is None:raise ValueError('DEPLOYMENT_CAPTURE_NOT_INSTALLED')
        saved,wrapper,rows,overflow=state
        if runner is not saved or vars(runner).get('execute_model') is not wrapper:
            raise ValueError('DEPLOYMENT_CAPTURE_OWNER_CHANGED')
        del runner.execute_model
        del worker._dcat_startup_capture
        if overflow[0]:raise ValueError('DEPLOYMENT_CAPTURE_REQUEST_BUDGET')
        if not rows:raise ValueError('DEPLOYMENT_CAPTURE_NO_REQUEST')
        return rows
    raise ValueError('DEPLOYMENT_CAPTURE_ACTION_UNKNOWN')
