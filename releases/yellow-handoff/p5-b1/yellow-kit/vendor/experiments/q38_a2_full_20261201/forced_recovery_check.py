"""Run inside an existing repair/profile service, before its planned item.

No model startup, replacement Worker, tensor mutation, or fake recovery proof.
The caller must subsequently run the planned three-cycle item on these Workers.
"""
import hashlib,json
from pathlib import Path
from demoncat.runtime.vllm_ascend.worker_extension.persistent_ingress import PersistentIngress
from demoncat.runtime.vllm_ascend.worker_extension.persistent_product_host import PersistentProductClient
from demoncat.runtime.vllm_ascend.worker_extension.external_persistent_runtime import PersistentFaultConfig


def selected_cases(value):
    cases=('external.row2_faulty_requant','external.row14_int8_token_post')
    if value is None:return ()
    if value=='both_persistent':return cases
    if value not in cases:raise ValueError('FORCED_RECOVERY_CASE_NOT_REVIEWED')
    return (value,)


def finish(record,item,output):
    """Link the immediately following planned item, never a later substitute."""
    kind=record.get('expected_classification','B')
    if kind not in ('A','B') or record['status']!=kind+'_RECOVERY_PASSED_NEXT_PLANNED_THREE_CYCLES_REQUIRED':
        raise ValueError('FORCED_RECOVERY_NOT_PENDING_NEXT_ITEM')
    record['next_item']=dict(mechanism=item['mechanism'],status=item['status'])
    if item['status']!='ITEM_CLOSED':
        record['status']=kind+'_RECOVERED_NEXT_ITEM_NOT_PASSED'
    else:
        if item['worker_group']!=record['workers']:
            raise ValueError('FORCED_RECOVERY_NEXT_ITEM_WORKERS_CHANGED')
        ref=item['effect']['raw'];raw=Path(ref['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=ref['sha256']:
            raise ValueError('FORCED_RECOVERY_NEXT_ITEM_SHA_MISMATCH')
        result=json.loads(raw)
        scopes=result.get('scopes',[])
        reopened=result.get('reopen_scope')
        if (len(scopes)!=2 or not isinstance(reopened,dict)
                or result.get('consistency_review',{}).get('status')!='PASSED'):
            raise ValueError('FORCED_RECOVERY_NEXT_ITEM_THREE_CYCLES_REQUIRED')
        cycles=scopes+[reopened]
        owners=[s.get('owner') for s in cycles]
        if (not all(isinstance(o,str) and o for o in owners)
                or owners[0]==owners[1] or owners[1]!=owners[2]):
            raise ValueError('FORCED_RECOVERY_NEXT_ITEM_A_B_B_REQUIRED')
        if any(s.get('worker_identity')!=record['workers'] for s in cycles):
            raise ValueError('FORCED_RECOVERY_NEXT_ITEM_WORKERS_CHANGED')
        record['next_item']['original']=ref
        record['status']=kind+'_RECOVERY_AND_NEXT_PLANNED_THREE_CYCLES_PASSED'
    output.write_text(json.dumps(record,indent=2)+'\n')


def run(*,mechanism,ex,suite,boot,persistent,send,canary,http_state,source_sha,output,point='after_consumer'):
    if mechanism not in ('external.row2_faulty_requant','external.row14_int8_token_post'):
        raise ValueError('FORCED_RECOVERY_CASE_NOT_REVIEWED')
    if point not in ('after_consumer','before_kv_write') or (point=='before_kv_write' and mechanism!='external.row14_int8_token_post'):
        raise ValueError('FORCED_RECOVERY_POINT_NOT_REVIEWED')
    kind='A' if point=='before_kv_write' else 'B'
    record=dict(mechanism=mechanism,status='STARTED',point=point,expected_classification=kind,
        scope='TEST_ONLY_NOT_QUALIFICATION',source_manifest_sha256=source_sha)
    def save():output.write_text(json.dumps(record,indent=2)+'\n')
    save()
    record['selection']=suite('select',mechanism=mechanism)
    record['permit']=boot('permit',mechanisms=[mechanism],attempt='forced-recovery-'+mechanism,source_manifest_sha256=source_sha)
    gate=PersistentIngress(validate_request=lambda request:None if request=={'tokens':4} else 'TEST_REQUEST_RANGE',
        drain_backend=lambda **unused:dict(inflight=http_state['pending']+http_state['uncertain'],
            pending_submissions=http_state['pending'],aborts_completed=http_state['uncertain']==0))
    def probe():
        persistent('canary_start');send(canary);return persistent('canary_end')
    client=PersistentProductClient(ex,PersistentFaultConfig('external',mechanism.removeprefix('external.')),
        operator='v2-example',ingress=gate,run_canary=probe,canary_request={'tokens':4},
        control_boundary=lambda owner,snapshot:persistent('boundary',dict(owner=owner,snapshot=snapshot)),timeout=120)
    def force(action,options):return ex.collective_rpc('forced_model_failure',args=(action,options))
    try:
        record['attachment']=client.attach();record['workers']=client.members
        record['enabled']=client.enable();save()
        record['armed']=force('arm',dict(mechanism=mechanism,ranks=[0,1] if kind=='A' else [1],point=point));save()
        if len(record['armed'])!=2 or any(r.get('status')!='ARMED' for r in record['armed']):
            raise ValueError('FORCED_RECOVERY_ARM_ALL_RANKS_REQUIRED')
        with client.request({'tokens':4}):record['request']=send(canary)
        record['after_request']=force('query',{})
        record['settled']=client.status();save()
        settled=record['settled'];failure=settled.get('model_failure') or {}
        rows=failure.get('ranks',[])
        if (failure.get('item_status')!='FAILED' or len(rows)!=2
                or any(r.get('classification')!=kind for r in rows)
                or settled.get('enabled') is not False or not settled.get('readiness',{}).get('ready')):
            raise ValueError('FORCED_RECOVERY_ALL_RANK_'+kind+'_REQUIRED')
        observed=sorted(record['after_request'],key=lambda r:r['rank'])
        if kind=='A' and (any(r.get('fired') is not True or r.get('region_write_started') is not False for r in observed)
                or any(r.get('writes') or r.get('writes_accounted') is not True for r in rows)):
            raise ValueError('FORCED_RECOVERY_UNWRITTEN_ALL_RANK_REQUIRED')
        if kind=='B' and ([r.get('fired') for r in observed]!=[False,True] or observed[1].get('real_consumer_completed') is not True):
            raise ValueError('FORCED_RECOVERY_SINGLE_RANK_REAL_CONSUMER_REQUIRED')
        record['removed']=force('remove',{})
        if any(r.get('status')!='REMOVED' for r in record['removed']):
            raise ValueError('FORCED_RECOVERY_TEST_WRAPPER_NOT_REMOVED')
        record['permit_removed']=boot('remove_permit')
        record['audit']=suite('audit')
        if len(record['audit'])!=2 or any(any(r.get(k)!=0 for k in ('leases','owners','bindings','wrappers')) for r in record['audit']):
            raise ValueError('FORCED_RECOVERY_RESOURCES_NOT_ZERO')
        record['status']=kind+'_RECOVERY_PASSED_NEXT_PLANNED_THREE_CYCLES_REQUIRED';save()
        return record
    except Exception as error:
        record.update(status='FAILED',error=repr(error));save()
        # Retain first failure and quarantine. Do not force release or rewrite
        # a disputed region to make the next item run.
        raise
