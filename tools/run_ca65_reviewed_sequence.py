"""Sequence fixed windows and independent reviewers; never repair or retry failures."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'docs/v1.1-20261206/entry-audit-20261207'
SHA = '92ee8198d83f3396c7519fe337ac2a2c2e8c5dfe45bac666cab7cd9ff6029b6c'
GROUPS = ('R1', 'R2', 'logits', 'vision', 'rope', 'sampling', 'collective', 'attention',
          'kv', 'pre_rope', 'native_hccl', 'native26', 'native20', 'native41')


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    preflight = read(DOCS/'ca65-external-queue-preflight.json')
    assert preflight['status'] == 'BOTH_NO_DEVICE_AND_14_GROUP_PLAN_PASSED'
    assert tuple(row['group'] for row in preflight['plans']) == GROUPS
    assert sum(len(row['names']) for row in preflight['plans']) == 61
    if args.plan_only:
        print(json.dumps(dict(groups=GROUPS, names=61, retries=0, product_edits=False)))
        return
    state = read(DOCS/'implementation-state.json')
    assert state['single_candidate_regression']['passed'] == 61
    assert state['ca65_regression']['source_manifest_sha256'] == SHA
    run = ROOT/'.codex-tmp/ca65-reviewed-sequence'; run.mkdir(exist_ok=True)
    scripts = tuple(ROOT/'tools'/name for name in ('start_ca65_regression_window.py',
        'watch_ca65_regression_window.py', 'sync_ca65_regression_state.py',
        'collect_ca65_regression_window.py', 'review_ca65_r1_window.py'))
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts}
    manifest = run/'tools.json'
    if manifest.exists():
        assert read(manifest) == hashes, 'QUEUE_TOOLS_CHANGED'
    else:
        manifest.write_text(json.dumps(hashes, indent=2)+'\n')
    def status(**kwargs):
        value = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), **kwargs)
        (run/'state.json').write_text(json.dumps(value, indent=2)+'\n')
        print(json.dumps(value), flush=True)
    def command(name, arguments, group):
        for file, digest in hashes.items():
            assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest() == digest
        log_path = run/(group.lower()+'-'+name+'.log')
        with log_path.open('ab') as log:
            child = subprocess.Popen([sys.executable, '-X', 'utf8', '-m', 'tools.'+name, *arguments], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            while child.poll() is None:
                time.sleep(5)
            assert child.returncode == 0, str(log_path)+':exit='+str(child.returncode)
    try:
        for index, group in enumerate(GROUPS, 1):
            window = 'ca65-regression-'+group.lower()+'-w'+format(index, '02')
            state = read(DOCS/'implementation-state.json')
            prior = [row for row in state['ca65_regression']['windows'] if row['group'] == group]
            if prior:
                assert len(prior) == 1 and prior[0]['status'] == 'INDEPENDENTLY_PASSED' and prior[0]['source_manifest_sha256'] == SHA
                assert hashlib.sha256((DOCS/prior[0]['review']).read_bytes()).hexdigest() == prior[0]['review_sha256']
                status(group=group, status='ALREADY_INDEPENDENTLY_PASSED', passed=state['ca65_regression']['passed'])
                continue
            status(group=group, window=window, status='START_OR_RESUME', source_manifest_sha256=SHA)
            current = state['current_window']
            if current.get('window') != window:
                command('start_ca65_regression_window', [group, window], group)
            command('watch_ca65_regression_window', [window], group)
            command('collect_ca65_regression_window', [group, window], group)
            state = read(DOCS/'implementation-state.json')
            assert state['current_window']['closed'] and state['current_window']['status'] == 'INDEPENDENTLY_PASSED'
            status(group=group, window=window, status='INDEPENDENTLY_PASSED', passed=state['ca65_regression']['passed'], total=61)
        assert read(DOCS/'implementation-state.json')['ca65_regression']['passed'] == 61
        status(status='COMPLETE', passed=61, total=61)
    except BaseException as error:
        status(status='STOPPED_NO_RETRY', error=repr(error), inspect_current_window=True)
        raise


if __name__ == '__main__':
    main()
