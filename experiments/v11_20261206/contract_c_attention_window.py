"""C12 actual FIA output, full copy and numeric consumer with c22 regression."""
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import contract_readonly_window as w
from contract_b_module_window import NAMES as MODULE_NAMES,load,sha,rpc,control,cli,stop_capture as module_stop
from contract_c_attention_cases import NAMES,originals,generate,stop_capture,checks
from contract_foundation_window import zero
NAME=NAMES[0]


def main(candidate='ca39',window='ca39-attention-w31'):
    w.CANDIDATE=w.BASE/'v11-contracts-20261207'/candidate
    w.ROOT=w.BASE/'v11-contracts-20261207'/window
    w.CONTAINER='dcat-contract-'+window;w.PORT=18974
    w.STATE.update(read_only=False,injection_allowed=True,container=w.CONTAINER,completed=[],fault_active=False)
    w.ROOT.mkdir(exist_ok=False);w.state('PRECHECK')
    assert shutil.disk_usage('/home').free>=10*1024**3,'HOME_FREE_BELOW_10_GIB'
    npu=w.command(['npu-smi','info'],'npu-before.txt')
    assert all('No running processes found in NPU %s'%i in npu for i in (2,5)),'NPU_NOT_IDLE'
    with socket.socket() as check:check.bind(('127.0.0.1',w.PORT))
    receipt=load(w.CANDIDATE/'no-device.json');assert receipt['status']=='PASSED' and receipt['skipped']==0
    old=w.BASE/'v11-contracts-20261207/ca14-binding-w11'
    launch=[s.replace(str(old),str(w.ROOT)).replace(str(old.parent/'ca14'),str(w.CANDIDATE))
        .replace('dcat-contract-ca14-binding-w11',w.CONTAINER) for s in load(old/'launch.json')]
    script=(old/'launch.sh').read_text()
    records=originals();w.save('c22-originals.json',records)
    first=records[NAME]['requests'][0]
    assert all(r['requests'][0]==first for r in records.values()),'VALIDATION_FIRST_REQUEST_DIVERGED'
    internal=dict(first);internal.pop('return_token_ids',None)
    # return_token_ids is an output presentation field; model inputs unchanged.
    sys.path.insert(0,str(w.CANDIDATE/'source'))
    from fault_injection.b3.entry_contract_catalog import REGISTRY
    selected={r['public_name']:n for n,r in REGISTRY['recipes'].items() if r['public_name'] == NAME}
    validation=dict(schema='dcat.inject-validation.v1',profiles={'text':dict(endpoint='completion',timeout_seconds=120,request=internal)},
        recipes={selected[NAME]:'text'})
    digest=w.save('validation.json',validation)
    script=script.replace('cd /tmp\n','export DCAT_B3_VALIDATION_CONFIG=/evidence/validation.json\nexport DCAT_B3_VALIDATION_SHA256='+digest+'\ncd /tmp\n')
    (w.ROOT/'launch.sh').write_text(script);w.save('launch.json',launch)
    w.state('STARTING',source_manifest_sha256=receipt['source_manifest_sha256'])
    with (w.ROOT/'server.log').open('w') as log:
        process=subprocess.Popen(launch,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                assert process.poll() is None,'SERVER_EXITED'
                try:
                    if w.request('/health',timeout=5) is not None:break
                except json.JSONDecodeError:
                    break  # vLLM healthy endpoint returns an empty HTTP200 body.
                except (urllib.error.URLError,TimeoutError):pass
                w.state('STARTING');time.sleep(5)
            else:raise RuntimeError('SERVER_START_TIMEOUT')
            w.save('bootstrap.json',control('list'))
            generate(w.ROOT/'startup','warmup',first)
            foundation=control('foundation_check');w.save('foundation-check.json',foundation)
            assert foundation['binding_granted']
            rpc('module_contract_start',{'phase':'baseline'})
            generate(w.ROOT/'startup','module-baseline',first)
            module_stop('module-baseline')
            w.save('module-bind.json',control('module_contract_bind'))
            w.state('ATTENTION_BASELINE_CAPTURE')
            rpc('attention_contract_start',{'phase':'baseline'})
            generate(w.ROOT/'startup','attention-baseline',first)
            stop_capture('attention-baseline')
            w.save('attention-bind.json',control('attention_contract_bind'))
            catalogue=cli(w.ROOT,'list');w.save('catalogue-after-binding.json',catalogue)
            for row in catalogue['ranks']:
                shared=row['value']['shared_contracts']
                assert shared['bound_contracts']==7
                allowed={name for name,value in shared['public_names'].items() if value['allowed']}
                assert allowed==set(MODULE_NAMES)|set(NAMES),('UNEXPECTED_ATTENTION_UNLOCK',allowed)
            w.state('ATTENTION_BOUND',bound_contracts=7,open_names=14,name_states=shared['name_states'])
            checks(NAME,records[NAME])
            audit=rpc('audit');zero(audit);w.save('audit-final.json',audit)
            w.save('readiness.json',w.request('/b3/readiness'))
            w.state('PASSED',bound_contracts=7,open_names=14,c22_bitwise_equal=True,actual_fault_recovery=True,C11_bound=False)
        except BaseException as error:
            w.state('FAILED',error=type(error).__name__+':'+str(error))
            try:w.save('failure-status.json',rpc('status',timeout=35))
            except Exception as failure:w.save('failure-status-error.json',dict(error=repr(failure)))
            if w.STATE.get('fault_active'):
                try:
                    w.save('failure-clean.json',control('clean'))
                    w.STATE['fault_active']=False
                    zero(rpc('audit'))
                except Exception as failure:w.save('failure-clean-error.json',dict(error=repr(failure),recovery_required=True))
        finally:
            w.command(['docker','stop','--time','30',w.CONTAINER],'stop.txt',timeout=60)
            process.wait(timeout=30)
            w.state(w.STATE['status'],window_closed=True,isolation_removed=True)
            w.command(['npu-smi','info'],'npu-after.txt')
    w.save('SHA256SUMS.json',{str(p.relative_to(w.ROOT)):sha(p) for p in w.ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'})
    if w.STATE['status']!='PASSED':raise SystemExit(1)


if __name__=='__main__':main(*sys.argv[1:])
