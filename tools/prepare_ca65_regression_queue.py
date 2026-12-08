"""Pin the external 61-name queue after both no-device checks; do not launch NPU."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'docs/v1.1-20261206/entry-audit-20261207'
CANDIDATE = ROOT/'.codex-tmp/contracts-candidates/ca65'
REMOTE = '/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207'


def main():
    prepare = json.loads((CANDIDATE/'prepare.json').read_bytes())
    for version in ('026', '030'):
        folder = CANDIDATE/('no-device-'+version)
        receipt = json.loads((folder/'no-device.json').read_bytes())
        host = json.loads((folder/'host-entry.json').read_bytes())
        assert receipt['status'] == host['status'] == 'PASSED'
        assert receipt['tests'] == 675 and receipt['skipped'] == 0
        assert receipt['source_manifest_sha256'] == prepare['source_manifest_sha256']
        assert receipt['source_imports'] == {}
        assert json.loads((folder/'docker-exit.json').read_bytes())['exit_code'] == 0
        inspect = json.loads((folder/'container-inspect.json').read_bytes())[0]
        assert inspect['State']['Status'] == 'exited' and inspect['State']['ExitCode'] == 0
        assert inspect['HostConfig']['NetworkMode'] == 'none'
        assert not inspect['HostConfig']['Devices'] and not inspect['HostConfig']['Privileged']
        assert not any('/model' in value for value in inspect['HostConfig']['Binds'])
        for source, dest in [('no-device.json', 'ca65-no-device-'+version+'.json'), ('host-entry.json', 'ca65-host-entry-'+version+'.json'), ('SHA256SUMS.json', 'ca65-no-device-'+version+'-raw-sha256.json')]:
            shutil.copyfile(folder/source, DOCS/dest)
    shutil.copyfile(DOCS/'ca65-no-device-026.json', DOCS/'ca65-no-device.json')
    # Frozen group setup reads this receipt from the candidate root; it is
    # evidence, not a source-manifest member or an installed product file.
    subprocess.run(['scp', str(DOCS/'ca65-no-device.json'), 'npu-dual:'+REMOTE+'/ca65/no-device.json'], check=True)
    target = REMOTE+'/ca65-regression-preflight'
    subprocess.run(['ssh', 'npu-dual', 'mkdir '+shlex.quote(target)], check=True)
    for source, name in [(ROOT/'tools/run_ca65_regression_window.py', 'run_ca65_regression_window.py'),
                         (ROOT/'tools/ca65_regression_bounded.py', 'bounded.py'),
                         (DOCS/'ca65-no-device.json', 'no-device.json')]:
        subprocess.run(['scp', str(source), 'npu-dual:'+target+'/'+name], check=True)
    code = '''import pathlib,json,subprocess
p=pathlib.Path(@REMOTE@);o=p/'ca65-regression-preflight'
groups=('R1','R2','logits','vision','rope','sampling','collective','attention','kv','pre_rope','native_hccl','native26','native20','native41')
rows=[]
for group in groups:
 raw=subprocess.check_output(['python3',str(o/'run_ca65_regression_window.py'),str(p/'ca65'),group,'ca65-plan-'+group.lower(),'--plan-only'])
 rows.append(json.loads(raw))
names=[n for row in rows for n in row['names']]
assert len(names)==len(set(names))==61
assert all(row['candidate_files']==467 for row in rows)
(o/'plans.json').write_text(json.dumps(rows,indent=2)+'\\n')
print(json.dumps(dict(status='PLAN_ONLY_PASSED',groups=len(rows),names=len(names))))
'''.replace('@REMOTE@', repr(REMOTE))
    result = subprocess.check_output(['ssh', 'npu-dual', 'python3 -c '+shlex.quote(code)]).decode()
    local = CANDIDATE/'plans.json'
    subprocess.run(['scp', 'npu-dual:'+target+'/plans.json', str(local)], check=True)
    preflight = json.loads((DOCS/'ca65-external-queue-preflight.json').read_bytes())
    preflight.update(status='BOTH_NO_DEVICE_AND_14_GROUP_PLAN_PASSED', plans=json.loads(local.read_bytes()),
        plan_receipt_sha256=hashlib.sha256(local.read_bytes()).hexdigest(), remote_window_started=False)
    (DOCS/'ca65-external-queue-preflight.json').write_text(json.dumps(preflight,indent=2)+'\n')
    state = json.loads((DOCS/'implementation-state.json').read_bytes())
    state['ca65_candidate'].update(no_device_status='BOTH_IMAGES_PASSED_675_ZERO_SKIP',
        host_entry_status='BOTH_REAL_FACTORIES_AND_PROTOCOLS_PASSED', a2_regression_status='WAIT_CA63_COMPLETION')
    (DOCS/'implementation-state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
