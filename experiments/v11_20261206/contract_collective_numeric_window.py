"""Bounded, model-free diagnostic after the preceding A2 window has closed."""
import hashlib
import json
import pathlib
import shutil
import subprocess
import time

BASE = pathlib.Path('/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207')


def main():
    previous = json.loads((BASE/'ca35-release-w27/state.json').read_bytes())
    assert previous.get('window_closed') and not previous.get('fault_active'), 'PREVIOUS_WINDOW_NOT_CLOSED'
    assert shutil.disk_usage('/home').free >= 10 * 1024**3, 'HOME_FREE_BELOW_10_GIB'
    before = subprocess.check_output(['npu-smi', 'info'], text=True)
    assert all('No running processes found in NPU %s' % i in before for i in (2, 5)), 'NPU_NOT_IDLE'
    root = BASE/'ca35-collective-numeric-w28'
    root.mkdir(exist_ok=False)
    (root/'npu-before.txt').write_text(before)
    helper = BASE/'diagnose_collective_quant2.py'
    shutil.copyfile(helper, root/helper.name)
    old = BASE/'ca35-collective-w26'
    launch = json.loads((old/'launch.json').read_bytes())
    container = 'dcat-contract-ca35-collective-numeric-w28'
    launch = [v.replace('dcat-contract-ca35-collective-w26', container)
              .replace(str(old)+':/evidence:rw', str(root)+':/evidence:rw') for v in launch]
    model_index = next(i for i, v in enumerate(launch) if v.endswith(':/model:ro'))
    assert launch[model_index-1] == '-v'
    del launch[model_index-1:model_index+1]
    prefix = (old/'launch.sh').read_text().split('export DCAT_CONTRACT_SURVEY_AUTHORITY=', 1)[0]
    script = prefix + '\ncd /tmp\nexec python -P /evidence/diagnose_collective_quant2.py /evidence/numeric.json\n'
    (root/'launch.sh').write_text(script)
    (root/'launch.json').write_text(json.dumps(launch, indent=2)+'\n')
    started = time.monotonic()
    state = dict(status='RUNNING', model_loaded=False, fault_injection=False,
        isolation_policy='NEVER_STOP_OTHERS', deadline_seconds=600,
        helper_sha256=hashlib.sha256(helper.read_bytes()).hexdigest())
    (root/'state.json').write_text(json.dumps(state, indent=2)+'\n')
    try:
        with (root/'run.log').open('wb') as log:
            result = subprocess.run(launch, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        assert result.returncode == 0, 'DIAGNOSTIC_EXIT:' + str(result.returncode)
        assert (root/'numeric.json').is_file(), 'DIAGNOSTIC_RESULT_MISSING'
        state['status'] = 'COMPLETED_DIAGNOSTIC_ONLY'
    except BaseException as error:
        state.update(status='FAILED', error=repr(error))
        raise
    finally:
        subprocess.run(['docker', 'stop', '--time', '10', container], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=30)
        state.update(window_closed=True, isolation_removed=True, seconds=time.monotonic()-started)
        (root/'state.json').write_text(json.dumps(state, indent=2)+'\n')
        (root/'SHA256SUMS.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.iterdir() if p.is_file() and p.name!='SHA256SUMS.json'}, indent=2)+'\n')


if __name__ == '__main__':
    main()
