"""Test-only public C fallback after B8 acceptance and service closing.

Run the real backend once, then deliberately withhold its completion proof.
No fault provider, permit, tensor, or Worker callback is changed. The trusted
HTTP ingress must quarantine and the service is ended after this final test.
"""
import json

from forced_quarantine_check import ingress
from demoncat.runtime.vllm_ascend.worker_extension.product_errors import product_control_reply


def run(client, send, audit, output, *, authority):
    if (not isinstance(authority,list) or sorted(r.get('rank',-1) for r in authority)!=[0,1]
            or any(r.get('authorized') is not True or r.get('source')!='BLUE_COMBINATION' for r in authority)):
        raise PermissionError('PUBLIC_C_DEDICATED_ALL_RANK_TEST_AUTHORITY_REQUIRED')
    record=dict(status='STARTED',scope='TEST_ONLY_PUBLIC_C_NOT_INJECTION_QUALIFICATION',
        backend_private=True,service_reuse_forbidden=True,
        forced_failure='WITHHELD_COMPLETION_PROOF_AFTER_REAL_BACKEND_RESPONSE',authority=authority)
    def save():output.write_text(json.dumps(record,indent=2)+'\n')
    save()
    try:
        record['attachment']=client.attach();record['workers']=client.members
        if sorted(m['rank'] for m in client.members)!=[0,1]:
            raise ValueError('PUBLIC_C_ACTUAL_TP2_WORKERS_REQUIRED')
        def submit():
            record['actual_response']=send();save()
            raise RuntimeError('FORCED_SUBMISSION_PROOF_UNAVAILABLE_TEST_ONLY')
        with ingress(client,submit,request_context=client.request) as (request,calls):
            record['first_request']=request('/infer',True)
            record['readiness']=request('/ready')
            record['next_request']=request('/infer',True)
            record['new_enable']=product_control_reply(client.enable)
            record['status_reply']=client.status()
            record['failure_audit']=client.failure_audit()
            record['backend_submissions']=len(calls)
            if (any(record[name]['http_status']!=503 for name in ('first_request','readiness','next_request'))
                    or record['new_enable']['exit_code']!=4 or len(calls)!=1
                    or record['status_reply'].get('recovery_required') is not True
                    or record['failure_audit'].get('recovery_required') is not True
                    or not record.get('actual_response')):
                raise ValueError('PUBLIC_C_HTTP_QUARANTINE_NOT_PROVEN')
        record['actual_worker_audit']=audit()
        if (sorted(r.get('rank',-1) for r in record['actual_worker_audit'])!=[0,1]
                or any(any(r.get(k)!=0 for k in ('leases','owners','bindings','wrappers'))
                    for r in record['actual_worker_audit'])):
            raise ValueError('PUBLIC_C_TEST_UNEXPECTED_RUNTIME_RESOURCES')
        record['status']='PUBLIC_C_QUARANTINE_PASSED_SERVICE_MUST_END';save()
        return record
    except BaseException as error:
        record.update(status='FAILED',error=repr(error));save();raise
