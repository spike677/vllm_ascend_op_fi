"""Observe actual KV writer, reader and Engine tickets. Never binds or injects."""
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import contract_readonly_window as w
from contract_b_module_window import load, sha, rpc, control, generate
from contract_b_quant_cases import originals
from contract_foundation_window import zero

NAME='activation.swiglu_precision'


def main(candidate='ca41',window='ca41-kv-survey-w33'):
    w.CANDIDATE=w.BASE/'v11-contracts-20261207'/candidate
    w.ROOT=w.BASE/'v11-contracts-20261207'/window
    w.CONTAINER='dcat-contract-'+window;w.PORT=18974
    w.STATE.update(read_only=True,injection_allowed=False,container=w.CONTAINER,completed=[],fault_active=False)
    w.ROOT.mkdir(exist_ok=False);w.state('PRECHECK')
    assert shutil.disk_usage('/home').free>=10*1024**3,'HOME_FREE_BELOW_10_GIB'
    npu=w.command(['npu-smi','info'],'npu-before.txt')
    assert all('No running processes found in NPU %s'%i in npu for i in (2,5)),'NPU_NOT_IDLE'
    with socket.socket() as check:check.bind(('127.0.0.1',w.PORT))
    receipt=load(w.CANDIDATE/'no-device.json');assert receipt['status']=='PASSED' and receipt['skipped']==0
    old=w.BASE/'v11-contracts-20261207/ca14-binding-w11'
    launch=[s.replace(str(old),str(w.ROOT)).replace(str(old.parent/'ca14'),str(w.CANDIDATE))
        .replace('dcat-contract-ca14-binding-w11',w.CONTAINER) for s in load(old/'launch.json')]
    script=(old/'launch.sh').read_text().replace('cd /tmp\n','export DCAT_B3_KV_ENGINE=1\ncd /tmp\n')
    records=originals((NAME,),{NAME});w.save('c22-originals.json',records)
    first=records[NAME]['requests'][0]
    (w.ROOT/'launch.sh').write_text(script);w.save('launch.json',launch)
    w.state('STARTING',source_manifest_sha256=receipt['source_manifest_sha256'])
    with (w.ROOT/'server.log').open('w') as log:
        process=subprocess.Popen(launch,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                assert process.poll() is None,'SERVER_EXITED'
                try:
                    if w.request('/health',timeout=5) is not None:break
                except json.JSONDecodeError:break
                except (urllib.error.URLError,TimeoutError):pass
                w.state('STARTING');time.sleep(5)
            else:raise RuntimeError('SERVER_START_TIMEOUT')
            w.save('bootstrap.json',control('list'))
            generate(w.ROOT/'startup','warmup',first)
            foundation=control('foundation_check');w.save('foundation-check.json',foundation)
            assert foundation['binding_granted']
            w.state('KV_BASELINE_CAPTURE')
            rpc('kv_release_contract_start',{'phase':'baseline'})
            w.save('capture-start.json',rpc('kv_backend_contract_start',{'phase':'baseline'}))
            selected=[next(i for i,b in enumerate(records[NAME]['requests']) if b['max_tokens']==tokens) for tokens in (4,8)]
            for i in selected:
                value=generate(w.ROOT/'baseline',str(i),records[NAME]['requests'][i])
                assert value==records[NAME]['stages']['baseline'][i],'C22_BASELINE_DIFFER'
            rows=rpc('kv_backend_contract_stop');w.save('capture-summary.json',rows)
            for i in range(max(r['value']['page_count'] for r in rows)):
                w.save('capture-page-%05d.json'%i,rpc('kv_backend_contract_page',dict(index=i)))
            assert all(r['value']['complete'] and not r['value']['errors'] for r in rows),'KV_CAPTURE_INCOMPLETE'
            release=rpc('kv_release_contract_stop');w.save('release-capture-summary.json',release)
            for i in range(max(r['value']['page_count'] for r in release)):
                w.save('release-capture-page-%05d.json'%i,rpc('kv_release_contract_page',dict(index=i)))
            assert all(r['value']['review']['status']=='OBSERVED' for r in release),'KV_RELEASE_INCOMPLETE'
            audit=rpc('audit');zero(audit);w.save('audit-final.json',audit)
            w.save('readiness.json',w.request('/b3/readiness'))
            w.state('CAPTURED',binding_granted=False,qualification_granted=False,
                c22_baseline_bitwise_equal=True,review='RAW_KV_WRITER_READER_AND_RELEASE_CAPTURED')
        except BaseException as error:
            w.state('FAILED',error=type(error).__name__+':'+str(error))
            try:w.save('failure-status.json',rpc('status',timeout=35))
            except Exception as failure:w.save('failure-status-error.json',dict(error=repr(failure)))
        finally:
            w.command(['docker','stop','--time','30',w.CONTAINER],'stop.txt',timeout=60)
            process.wait(timeout=30)
            w.state(w.STATE['status'],window_closed=True,isolation_removed=True)
            w.command(['npu-smi','info'],'npu-after.txt')
    w.save('SHA256SUMS.json',{str(p.relative_to(w.ROOT)):sha(p) for p in w.ROOT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'})
    if w.STATE['status']!='CAPTURED':raise SystemExit(1)


if __name__=='__main__':main(*sys.argv[1:])
