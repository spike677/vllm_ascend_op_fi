"""Compressed B8 profile; separate real single-request exclusion control."""
import os


def missing_permit(factory,audit,inference):
    """Serial canary prevents the Batch precondition masking permit refusal."""
    from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply
    client=factory();attached=client.attach();reply=product_control_reply(client.enable)
    if (reply.get('exit_code')!=4 or reply.get('error_type')!='ProductContractRefused'
            or sorted(r.get('rank',-1) for r in reply.get('refusals',[]))!=[0,1]
            or any(r.get('code')!='ORDINARY_ROUTE_NOT_ACCEPTED_FOR_DEPLOYMENT' for r in reply['refusals'])
            or client.bound or not (client.recovery or {}).get('resources_zero')):
        raise ValueError('B8_MISSING_PERMIT_REFUSAL_MASKED_OR_UNCLEAN')
    rows=audit()
    if (sorted(r.get('rank',-1) for r in rows)!=[0,1]
            or any(any(r.get(k)!=0 for k in ('leases','owners','bindings','wrappers')) for r in rows)):
        raise ValueError('B8_MISSING_PERMIT_AUDIT_NOT_ZERO')
    return dict(attachment=attached,missing_permit_cli=reply,rollback=client.cleanup_evidence,
                audit=rows,healthy_inference_after_refusal=inference())


def actual_deployment(rows):
    common=lambda row:{k:v for k,v in row['deployment'].items() if k!='hardware_logical_device'}
    if (sorted(r.get('rank',-1) for r in rows)!=[0,1] or common(rows[0])!=common(rows[1])
            or len({r['deployment'].get('hardware_logical_device') for r in rows})!=2
            or any(r['deployment'].get('hardware_logical_device') is None for r in rows)):
        raise ValueError('B8_ACTUAL_DEPLOYMENT_RANK_MISMATCH')
    return rows[0]['deployment']


def validate_single(negative):
    normal,fault,status=(negative[k] for k in ('normal','fault','status'))
    if normal['choices']!=fault['choices']:raise ValueError('B8_SINGLE_REQUEST_CHANGED')
    requests=status.get('requests',[])
    if len(requests)!=1 or sorted(r.get('rank',-1) for r in requests[0].get('ranks',[]))!=[0,1]:
        raise ValueError('B8_SINGLE_REQUEST_TWO_RANKS_REQUIRED')
    for row in requests[0]['ranks']:
        if row.get('status')!='NOT_INJECTED' or row.get('coverage',{}).get('applied')!=0 or not row.get('reasons'):
            raise ValueError('B8_SINGLE_REQUEST_NOT_INJECTED_UNPROVEN')
    if any(r['leases'] or r['owners'] or r['bindings'] or r['wrappers'] for r in negative['audit']):
        raise ValueError('B8_SINGLE_REQUEST_CONTROL_NOT_CLEAN')
    if sorted(r.get('rank',-1) for r in negative['audit'])!=[0,1]:raise ValueError('B8_SINGLE_CONTROL_AUDIT_RANKS')
    return True


def prepare(ex,root,factory,inference,sender,questions):
    from frozen_snapshot import verify_source
    from tools.effect_service_session import ServiceCapture
    from demoncat.runtime.vllm_ascend.worker_extension.host import HostAdapter
    def boot(action,**options):return ex.collective_rpc('demoncat_acceptance_bootstrap',args=(action,options))
    prompt='What is seven plus six?'
    normal=inference(prompt);client=factory();client.attach();client.enable()
    try:fault=inference(prompt);status=client.status()
    finally:disabled=client.disable();client.detach()
    negative=dict(normal=normal,fault=fault,status=status,disable=disabled,audit=boot('audit'))
    validate_single(negative)
    members=sorted([r['worker'] for r in HostAdapter(ex,timeout=120).discover_workers()],key=lambda r:r['rank'])
    service=ServiceCapture(boot,root=root,identities=verify_source('/source'),worker_identity=members,
        profile='text_1024_batch8_tokens4',cross_process_only=os.environ.get('DCAT_JOB_CASE','').startswith('cross_'))
    service.prepare([dict(questions=questions,sampling=dict(temperature=0,seed=42,logprobs=5,max_tokens=4),
        sender=sender,batched=True,max_context=1024,prompt_sender=lambda payload:ex.post('/v1/completions',payload))])
    return service,negative
