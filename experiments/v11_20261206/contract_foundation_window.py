"""A2 pre-write refusals through the installed v1.1 entry, no fault enabled."""
import json
import pathlib
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import contract_readonly_window as window


def zero(rows):
    assert sorted(r['rank'] for r in rows) == [0, 1], 'AUDIT_RANK_SET'
    for row in rows:
        audit = row.get('audit', row.get('value', {}).get('audit', row.get('value', {})))
        assert audit['owner'] is None and not audit['recovery_required'], audit
        assert all(audit[k] == 0 for k in ('active_hooks','kv_leases','method_pins','snapshots',
                                          'native_regions','hccl_state','hccl_buffer_bytes','pending')), audit


def run():
    w=window
    w.CANDIDATE=w.BASE/'v11-contracts-20261207/ca06'
    w.ROOT=w.BASE/'v11-contracts-20261207/ca06-foundation-w06'
    w.CONTAINER='dcat-contract-ca06-foundation-w06';w.PORT=18974
    w.STATE.update(read_only=False,injection_allowed=False,scope='pre-write refusal only',container=w.CONTAINER)
    w.ROOT.mkdir(exist_ok=False)
    w.state('PRECHECK')
    assert shutil.disk_usage('/home').free >= 10*1024**3, 'HOME_FREE_BELOW_10_GIB'
    npu=w.command(['npu-smi','info'],'npu-before.txt')
    assert all('No running processes found in NPU %s'%i in npu for i in (2,5)), 'NPU_NOT_IDLE_NO_OTHERS_STOPPED'
    with socket.socket() as check:check.bind(('127.0.0.1',w.PORT))
    receipt=json.loads((w.CANDIDATE/'no-device.json').read_bytes())
    assert receipt['status']=='PASSED' and receipt['skipped']==0
    old=w.BASE/'v11-contracts-20261207/ca05-readonly-w05'
    launch=json.loads((old/'launch.json').read_bytes())
    launch=[s.replace(str(w.BASE/'v11-contracts-20261207/ca05'),str(w.CANDIDATE))
             .replace('ca06-readonly-w05','ca06-foundation-w06')
             .replace('dcat-contract-ca05-readonly-w05',w.CONTAINER) for s in launch]
    script=(old/'launch.sh').read_text()
    script=script.replace('export PYTHONPATH=/candidate/readonly-kit:${PYTHONPATH:-}',
        'export DCAT_B3_AUTHORITY=dedicated-candidate DCAT_V11_CONTRACT_AUTHORITY=dedicated-contract-candidate DCAT_B3_MODE=daily DCAT_B3_PORT=18974')
    script=script.replace('python -P /candidate/readonly-kit/check.py','true')
    script=script.replace('exec python -P /candidate/readonly-kit/serve.py','exec python -P -m dcatpfi_tools.b3_serve')
    script=script.replace('--port 18973','--port 18974').replace('dcatpfi_contract_survey.worker.V11SurveyExtension',
        'demoncat.runtime.vllm_ascend.worker_extension.v11_contract_extension.V11ContractExtension')
    (w.ROOT/'launch.sh').write_text(script)
    w.save('launch.json',launch)
    w.state('STARTING',source_manifest_sha256=receipt['source_manifest_sha256'])
    with (w.ROOT/'server.log').open('w') as log:
        process=subprocess.Popen(launch,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                if process.poll() is not None:raise RuntimeError('SERVER_EXITED:'+str(process.returncode))
                try:
                    with urllib.request.urlopen('http://127.0.0.1:18974/health',timeout=5) as response:
                        if response.status==200:break
                except (urllib.error.URLError,TimeoutError):pass
                w.state('STARTING');time.sleep(5)
            else:raise RuntimeError('SERVER_START_TIMEOUT')
            bootstrap=w.request('/b3/control',dict(action='list'),timeout=180);w.save('bootstrap.json',bootstrap)
            assert bootstrap['exit_code']==0 and len(bootstrap['ranks'])==2
            for row in bootstrap['ranks']:
                assert len(row['value']['recipes'])==67
                assert row['value']['shared_contracts']['bound_contracts']==0
                assert not any(v['supported'] for v in row['value']['recipes'].values())
            name='b3.row18.norm_output'
            params=dict(model='acceptance',prompt='The sum of 12 and 19 is',max_tokens=4,temperature=0,seed=42,logprobs=5)
            w.save('request.json',params);w.save('warmup.json',w.request('/v1/completions',params))
            baseline=w.request('/v1/completions',params);w.save('baseline.json',baseline)
            host=w.request('/b3/control',dict(action='enable',payload={'name':name}))
            w.save('host-refusal.json',host);assert host['exit_code']==4 and host['state_unchanged']
            contract=dict(call_id=uuid.uuid4().hex,mode='daily',
                recipe_sha256=bootstrap['ranks'][0]['value']['recipes'][name]['recipe_sha256'],members=[0,1],
                boot_ids={str(r['rank']):r['value']['boot_id'] for r in bootstrap['ranks']})
            def rpc(action,payload):
                return w.request('/collective_rpc',dict(method='demoncat_b3',args=[action,payload],timeout=30),timeout=40)['results']
            for label, selected, wrong_boot in (('missing-contracts',name,False),('one-rank-stale-boot',name,True),
                                               ('malformed-name',{'bad':'json-value'},False)):
                control=json.loads(json.dumps(contract));control['call_id']=uuid.uuid4().hex
                if wrong_boot:control['boot_ids']['1']='stale'
                w.state('REFUSAL_CHECK',case=label)
                rows=rpc('enable',dict(name=selected,owner='foundation-negative',generation=1,contract=control))
                w.save(label+'.json',rows)
                assert len(rows)==2 and all(not r['ok'] and 'V11_SHARED_CONTRACT_NOT_READY' in r['code'] for r in rows), rows
                zero(rows)
                restored=w.request('/v1/completions',params);w.save(label+'-restored.json',restored)
                assert w.output_identity(restored)==w.output_identity(baseline), 'REFUSAL_CHANGED_INFERENCE'
            rollback=rpc('rollback_if_owner',dict(name=name,owner='foundation-negative',generation=1,contract=contract))
            w.save('rollback-noop.json',rollback)
            assert all(r['ok'] and r['value']['unchanged'] and not r['value']['foreign_owner'] for r in rollback)
            zero(rollback)
            audits=rpc('audit',{});w.save('audit-final.json',audits);zero(audits)
            w.state('PASSED',cases=3,host_refusal_exit=4,all_ranks_unchanged=True,exact_completions_restored=True,
                    complete_bindings=0,qualification_granted=False)
        except BaseException as error:
            w.state('FAILED',error=type(error).__name__+':'+str(error))
        finally:
            w.command(['docker','stop','--time','30',w.CONTAINER],'stop.txt',timeout=60)
            process.wait(timeout=30);w.state(w.STATE['status'],window_closed=True,isolation_removed=True)
            w.command(['npu-smi','info'],'npu-after.txt')
            w.save('SHA256SUMS.json',{p.name:w.hashlib.sha256(p.read_bytes()).hexdigest() for p in w.ROOT.iterdir()
                                    if p.is_file() and p.name!='SHA256SUMS.json'})


if __name__=='__main__':run()
