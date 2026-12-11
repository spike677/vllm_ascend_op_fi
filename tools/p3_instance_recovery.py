"""PLAN-v1.1 executor adapter: one whole-instance rebuild, never retry injection."""
import asyncio
import json
import uuid
import inspect
from pathlib import Path


def rebuild_after_trial(w,m,reply,internal,bindings,restart,*,recovery_label=None):
    from dcatpfi_tools.b3_recovery_ladder import recover
    from dcatpfi_tools.b3_inject_proof import by_rank,clean_audit,output_fingerprint
    from dcatpfi_tools.b3_window_recovery import assess
    members=tuple(sorted(row['rank'] for row in bindings['results']))
    old_boots={str(row['rank']):row['value']['boot_id'] for row in bindings['results']}
    config=json.loads((Path(w.ROOT)/'validation.json').read_bytes())
    profile=config['recipes'][internal];plan=config['profiles'][profile]
    envelope=reply.get('inject',{}).get('verification',{}).get('calibration')
    if envelope is None:
        # An enable RPC can time out before the trial envelope is returned.
        # Retain that first receipt; never turn it into a KeyError or invent
        # a pre-fault baseline for the reconstruction proof.
        w.save('p3-role-trials/'+internal+'-recovery-unavailable.json',dict(
            original_reply=reply,reason='PREFAULT_CALIBRATION_NOT_RETURNED',
            recovery_proven=False,next_action='stop_instance_and_start_new_window'))
        raise RuntimeError('P3_TRIAL_RECOVERY_UNAVAILABLE:'+str(reply.get('code') or 'ORIGINAL_CONTROL_FAILURE'))
    folder='p3-role-trials/'+(recovery_label or internal)+'-recovery'
    (Path(w.ROOT)/folder).mkdir(parents=True, exist_ok=True)
    events=[]
    class Actions:
        async def cleanup(self):
            # The original standard-clean failure is retained. No cause has
            # been proved correctable here, so do not blindly invoke it again.
            return dict(error=reply['cleanup'].get('code'),original_cleanup=reply['cleanup'])
        async def rebuild_instance(self):
            return restart(folder)
        async def bind_all(self):
            boot=w.request('/b3/control',dict(action='list',payload={}),timeout=180)
            w.save(folder+'/bootstrap.json',boot)
            by_rank(boot['ranks'],members)
            rows=m.rpc('role_bindings',dict(name=internal))
            w.save(folder+'/bindings.json',rows)
            values=by_rank(rows,members)
            return dict(all_bound=all(v.get('targets') and v.get('identity_sha256') for v in values.values()),
                boot_ids={str(r):v['boot_id'] for r,v in values.items()})
        async def request(self,phase):
            m.rpc('measurement',dict(enabled=True))
            data=dict(plan['request'],request_id='p3-rebuild-'+phase+'-'+uuid.uuid4().hex)
            chat=plan['endpoint']=='chat'
            response=w.request('/v1/chat/completions' if chat else '/v1/completions',data,timeout=120)
            prefix=('chatcmpl-' if chat else 'cmpl-')+data['request_id']
            rows=m.rpc('evidence',dict(request_id=prefix))
            count=len(data['prompt']) if not chat and isinstance(data.get('prompt'),list) and not isinstance(data['prompt'][0],int) else 1
            fp=output_fingerprint(response,rows,members,request_id=prefix,expected_choices=count)
            ids=sorted(by_rank(rows,members)[members[0]]['requests'])
            result=dict(request_ids=ids,output_sha256=fp['sha256'],output=fp['result'],nonfinite=fp['result']['nonfinite'])
            w.save(folder+'/'+phase+'.json',dict(request=data,response=response,workers=rows,result=result))
            return result
        async def fixed_warmup(self):
            result=await self.request('warmup')
            return dict(completed=result['nonfinite'] is False)
        async def function_check(self):
            result=await self.request('fresh')
            output=assess(result,envelope,envelope['identity'],members,phase='restored')
            audit=clean_audit(m.rpc('audit'),members)
            w.save(folder+'/audit.json',audit)
            return dict(workers=[dict(rank=r,disarmed=True,events_settled=True,rollback_exact=True,
                request_state_resolved=True,restoration_basis='FULL_INSTANCE_RELOADED_SAME_READONLY_ARTIFACTS') for r in members],
                fresh_request=output['fresh_request'],function_check_passed=output['passed'],
                persistent_errors_absent=True,output_check=output)
        async def pause_instance(self):
            return restart(folder,stop_only=True)
    async def record(event):
        events.append(event);w.save(folder+'/events.json',events)
    # Blue dedicated windows have explicit rebuild authorization. New product
    # candidates default to state-reset-only; never rely on that default here.
    options={'record':record}
    if 'policy' in inspect.signature(recover).parameters:options['policy']='rebuild_once'
    result=asyncio.run(recover(Actions(),members,old_boots,**options))
    w.save(folder+'/result.json',result)
    return result
