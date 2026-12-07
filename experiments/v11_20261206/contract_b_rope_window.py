"""Dedicated C13 fused RoPE and real 4096-threshold validation."""
import json
import pathlib
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import contract_readonly_window as w
from contract_b_module_window import load, sha, rpc, control, cli, stop_capture as module_stop_capture, NAMES as MODULE_NAMES
from contract_b_quant_cases import NAMES as QUANT_NAMES, stop_capture as quant_stop_capture
from contract_b_parameter_cases import NAMES as PARAMETER_NAMES, stop_capture as parameter_stop_capture
from contract_b_logits_cases import NAMES as LOGITS_NAMES, originals as logits_originals, generate as text_generate, stop_capture as logits_stop_capture
from contract_b_vision_cases import NAMES as VISION_NAMES, originals as vision_originals, generate as vision_generate, stop_capture as vision_stop_capture
from contract_b_rope_cases import NAMES, originals, generate, stop_capture, checks
from contract_foundation_window import zero

def main(candidate='ca27',window='ca27-rope-w21'):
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
    text_first=logits_originals()[LOGITS_NAMES[0]]['requests'][0]
    image_first=vision_originals()[VISION_NAMES[0]]['requests'][0]
    records=originals();w.save('c22-originals.json',records)
    first=records[NAMES[0]]['requests'][0]
    sys.path.insert(0,str(w.CANDIDATE/'source'))
    from fault_injection.b3.entry_contract_catalog import REGISTRY
    selected={r['public_name']:n for n,r in REGISTRY['recipes'].items() if r['public_name'] in NAMES}
    token_dir=w.BASE/'v11-contracts-20261207/rope-preparation'
    token_request=load(token_dir/'tokenize-request.json');token_reply=load(token_dir/'tokenize-response.json')
    assert sha(token_dir/'tokenize-response.json')=='0f94b041fd3cc4240568c9891e626c8bdec62963a160beb68782817ff999c551'
    long=records['rope.position_clip']['requests'][0]
    assert token_request==dict(model=long['model'],prompt=long['prompt'],add_special_tokens=True)
    assert token_reply['count']==len(token_reply['tokens']) and 4096<token_reply['count']<=8184
    w.save('tokenize-request.json',token_request);w.save('tokenize-response.json',token_reply)
    profiles={};selected_profiles={}
    for name,profile in (('rope.position_row_swap','text'),('rope.position_clip','8k')):
        internal=dict(records[name]['requests'][0]);internal.pop('return_token_ids',None)
        if profile=='8k':internal['prompt']=token_reply['tokens']
        profiles[profile]=dict(endpoint='completion',timeout_seconds=120,request=internal)
        selected_profiles[selected[name]]=profile
    validation=dict(schema='dcat.inject-validation.v1',profiles=profiles,recipes=selected_profiles)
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
            text_generate(w.ROOT/'startup','warmup',text_first)
            w.state('FOUNDATION_CHECK')
            foundation=control('foundation_check');w.save('foundation-check.json',foundation)
            assert foundation['binding_granted']
            w.state('MODULE_BASELINE_CAPTURE')
            rpc('module_contract_start',{'phase':'baseline'})
            text_generate(w.ROOT/'startup','module-baseline',text_first)
            module_stop_capture('module-baseline')
            w.save('module-bind.json',control('module_contract_bind'))
            w.state('QUANT_BASELINE_CAPTURE')
            rpc('quant_contract_start',{'phase':'baseline'})
            text_generate(w.ROOT/'startup','quant-baseline',text_first)
            quant_stop_capture('quant-baseline')
            w.save('quant-bind.json',control('quant_contract_bind'))
            w.state('PARAMETER_BASELINE_CAPTURE')
            rpc('parameter_contract_start',{'phase':'baseline'})
            text_generate(w.ROOT/'startup','parameter-baseline',text_first)
            parameter_stop_capture('parameter-baseline')
            w.save('parameter-probe.json',control('parameter_contract_probe'))
            w.save('parameter-bind.json',control('parameter_contract_bind'))
            w.state('LOGITS_BASELINE_CAPTURE')
            rpc('logits_contract_start',{'phase':'baseline'})
            text_generate(w.ROOT/'startup','logits-baseline',text_first)
            logits_stop_capture('logits-baseline')
            w.save('logits-bind.json',control('logits_contract_bind'))
            w.state('VISION_BASELINE_CAPTURE')
            rpc('vision_contract_start',{'phase':'baseline'})
            vision_generate(w.ROOT/'startup','vision-baseline',image_first)
            vision_stop_capture('vision-baseline')
            w.save('vision-bind.json',control('vision_contract_bind'))
            w.state('ROPE_BASELINE_CAPTURE')
            rpc('rope_contract_start',{'phase':'baseline'})
            generate(w.ROOT/'startup','rope-baseline',first)
            stop_capture('rope-baseline')
            w.save('rope-bind.json',control('rope_contract_bind'))
            catalogue=cli(w.ROOT,'list');w.save('catalogue-after-binding.json',catalogue)
            for row in catalogue['ranks']:
                shared=row['value']['shared_contracts']
                assert shared['bound_contracts']==17
                allowed={name for name,value in shared['public_names'].items() if value['allowed']}
                assert allowed==set(NAMES)|set(MODULE_NAMES)|set(QUANT_NAMES)|set(PARAMETER_NAMES)|set(LOGITS_NAMES)|set(VISION_NAMES),('UNEXPECTED_UNLOCK',allowed)
            w.state('ROPE_BOUND',bound_contracts=17,open_names=40,name_states=shared['name_states'])
            for name in NAMES:checks(name,records[name])
            w.state('SAMPLING_READONLY_PREPARATION')
            from contract_sampling_readonly import capture as sample_readonly
            sample_readonly()
            audit=rpc('audit');zero(audit);w.save('audit-final.json',audit)
            w.save('readiness.json',w.request('/b3/readiness'))
            w.state('PASSED',bound_contracts=17,open_names=40,c22_bitwise_equal=True,actual_fault_recovery=True)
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
