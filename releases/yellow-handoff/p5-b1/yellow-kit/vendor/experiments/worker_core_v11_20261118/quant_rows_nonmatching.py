"""Development-only nonmatching shape proof through the existing product facade."""

def bootstrap(wrapper, action, mechanism, options):
    from vllm.v1.worker.worker_base import WorkerWrapperBase
    worker=wrapper.worker if isinstance(wrapper,WorkerWrapperBase) else wrapper
    runner=worker.model_runner;model=runner.model
    from demoncat.runtime.vllm_ascend.worker_extension.deployment_authorization import authority_for,configure_deployment_acceptance,remove_deployment_acceptance_permit
    if action=='profile':
        authority=authority_for(worker)
        if authority is None:
            authority=configure_deployment_acceptance(worker,source='BLUE_COMBINATION',authorize_operator=lambda principal,operation:principal=='rc3-acceptance-harness')
        from demoncat.runtime.vllm_ascend.worker_extension.product_binding import configure_product_profiles
        configure_product_profiles(worker,profiles={mechanism:dict(mechanism=mechanism,mode='PRODUCT_ACCEPTANCE_ONLY',canary_prompts=options)},authority=authority,operator='rc3-acceptance-harness')
        return dict(configured=True,qualification_granted=False)
    if action=='observe_start':
        import torch
        from fault_injection.sites.mla28 import fingerprint
        assert not hasattr(worker,'_rows3134_readonly_hooks')
        worker._rows3134_readonly_rows=[]
        def hook(kind):
            def capture(module,args,out):
                assert isinstance(out,torch.Tensor)
                worker._rows3134_readonly_rows.append(dict(kind=kind,sha256=fingerprint(out),finite=bool(torch.isfinite(out).all().item())))
            return capture
        worker._rows3134_readonly_hooks=[model.register_forward_hook(hook('hidden')),(getattr(model,'language_model',model)).logits_processor.register_forward_hook(hook('logits'))]
        return dict(readonly=True,hooks=2)
    if action=='observe_clear':
        worker._rows3134_readonly_rows=[];return dict(cleared=True)
    if action=='observe_read':return list(worker._rows3134_readonly_rows)
    if action=='observe_stop':
        for h in worker._rows3134_readonly_hooks:h.remove()
        del worker._rows3134_readonly_hooks;del worker._rows3134_readonly_rows
        return dict(readonly_hooks=0)
    if action=='remove_permit':
        remove_deployment_acceptance_permit(worker,authority=authority_for(worker),operator='rc3-acceptance-harness')
        r=worker._demoncat_worker_fault_runtime
        return dict(leases=len(r._leases),owners=len(r._tenants),bindings=len(getattr(worker,'_demoncat_continuous_bindings',{})),permit_remaining=hasattr(worker,'_demoncat_blue_acceptance_permit'))
    raise ValueError(action)


def run(llm,mechanism,tokens,source_sha,rpc,enqueue,infer,report,save):
    from demoncat.runtime.vllm_ascend.worker_extension.product_host import ProductClient
    from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
    def control(action,options=None):return llm.collective_rpc(bootstrap,args=(action,mechanism,options),timeout=120)
    control('profile',tokens);control('observe_start')
    report['acceptance_scope']='PRODUCT_FACADE_NONMATCHING_REAL_REQUEST'
    report['scopes']=[]
    def request():
        ids,mapping=enqueue();return infer(mapping,warmup=True)
    for scope in range(2):
        control('observe_clear');baseline=request();baseline_rows=control('observe_read')
        assert all(len(r)==8 and all(x['finite'] for x in r) for r in baseline_rows)
        number,variant=mechanism.split('.',1)
        client=ProductClient(llm,FaultConfig(int(number),variant),profile=mechanism,operator='rc3-acceptance-harness',run_canary=request,drain=lambda:None,timeout=120)
        row=dict(owner=client.identity.owner,baseline=baseline,baseline_outputs=baseline_rows)
        report['scopes'].append(row);save()
        rpc('permit',dict(attempt='nonmatching-'+str(scope),source_manifest_sha256=source_sha,source='BLUE_COMBINATION'))
        row['attach']=client.attach();row['members']=client.members
        if scope:assert row['members']==report['scopes'][0]['members'],'NONMATCHING_WORKER_CHANGED'
        row['enable']=client.enable()
        control('observe_clear');row['user_request']=request();row['enabled_outputs']=control('observe_read');row['status']=client.status()
        assert row['status']['enabled'] and len(row['status']['requests'])==1
        for r in row['status']['requests'][0]['ranks']:
            c=r['coverage'];assert c['observed']>0 and all(c[k]==0 for k in ('eligible','attempted','applied','changed','consumed','restored','failed'))
            assert r['resources']==dict(leases=0,hooks=0,inflight=0)
        assert row['enabled_outputs']==baseline_rows
        assert row['user_request']['logprobs']==baseline['logprobs']
        row['disable']=client.disable();row['detach']=client.detach()
        control('observe_clear');row['health']=request();row['health_outputs']=control('observe_read')
        assert row['health_outputs']==baseline_rows and client.recovery['restored']
        row['cleanup']=control('remove_permit')
        assert all(r==dict(leases=0,owners=0,bindings=0,permit_remaining=False) for r in row['cleanup'])
        row['passed']=True;save()
    report['observer_cleanup']=control('observe_stop')
    report['status']='PRODUCT_NONMATCHING_TWO_SCOPES_PASSED';save()
    return 0
