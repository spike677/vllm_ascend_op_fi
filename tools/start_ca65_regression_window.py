"""Launch one approved bounded window only after preceding independent reviews."""
import argparse
import json
import pathlib
import re
import shlex
import subprocess
from tools.collect_ca65_regression_window import DOCS, REMOTE, REVIEWERS, SHA, read, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('group', choices=REVIEWERS)
    parser.add_argument('window')
    args = parser.parse_args()
    assert re.fullmatch(r'ca65-regression-[a-z0-9-]+', args.window)
    state = read(DOCS / 'implementation-state.json')
    assert state.get('execution_directive', {}).get('start_following_ca65_windows') is not False, 'OWNER_PAUSED_FOLLOWING_CA65_WINDOWS'
    assert state['ca65_candidate']['source_manifest_sha256'] == SHA
    assert state['ca65_regression']['source_manifest_sha256'] == SHA
    assert state['current_window']['closed'], 'PREVIOUS_WINDOW_NOT_CLOSED'
    assert state['current_window']['status'] == 'INDEPENDENTLY_PASSED', 'PREVIOUS_REVIEW_REQUIRED'
    assert state['single_candidate_regression']['passed'] == 61, 'CA63_STAGE4_NOT_COMPLETE'
    prerequisites = [] if args.group == 'R1' else ['r1'] if args.group == 'R2' else ['r1', 'r2']
    for group in prerequisites:
        proof = read(DOCS / ('ca65-regression-' + group + '-independent-review.json'))
        assert proof['status'] == 'PASSED' and proof['source_manifest_sha256'] == SHA
    code = '''import hashlib,json,pathlib,shutil,socket,subprocess
p=pathlib.Path(@REMOTE@);o=p/'ca65-regression-preflight';window=@WINDOW@;group=@GROUP@
assert not (p/window).exists(),'WINDOW_ALREADY_EXISTS'
free=shutil.disk_usage('/home').free;assert free>=10*1024**3,'HOME_FREE_BELOW_10_GIB'
npu=subprocess.check_output(['npu-smi','info'],text=True)
assert all('No running processes found in NPU %s'%i in npu for i in (2,5)),'NPU_NOT_IDLE_NO_OTHER_PROCESS_STOPPED'
with socket.socket() as s:s.bind(('127.0.0.1',18974))
assert hashlib.sha256((p/'ca65/source-manifest.json').read_bytes()).hexdigest()==@SHA@
assert hashlib.sha256((o/'run_ca65_regression_window.py').read_bytes()).hexdigest()=='6f27ea14076799825d3aae7f0a837b98bb4c811e5f9bc3859d326cb4c90b7b7b'
with (o/(window+'-controller.log')).open('x') as log:
 child=subprocess.Popen(['python3',str(o/'bounded.py'),group,window],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
r=dict(window=window,group=group,controller_pid=child.pid,home_free_bytes=free,source_manifest_sha256=@SHA@,deadline_seconds=7200,isolation_policy='NEVER_STOP_OTHERS')
(o/(window+'-pid.json')).write_text(json.dumps(r))
print(json.dumps(r))
'''.replace('@REMOTE@', repr(REMOTE)).replace('@WINDOW@', repr(args.window)).replace('@GROUP@', repr(args.group)).replace('@SHA@', repr(SHA))
    result = subprocess.run(['ssh', 'npu-dual', 'python3 -c ' + shlex.quote(code)], capture_output=True, timeout=45)
    assert result.returncode == 0, result.stderr.decode(errors='replace') + result.stdout.decode(errors='replace')
    launched = json.loads(result.stdout)
    state['current_window'] = dict(launched, closed=False, status='STARTING', open_names=0,
                                   fault_active=False, independent_review_pending=True)
    state['ca65_regression']['status'] = args.group + '_STARTING'
    state['status'] = 'CA65_SINGLE_CANDIDATE_REGRESSION_' + args.group + '_STARTING'
    state['reporting_counts'].update(current_deployment=args.window, current_deployment_open_names=0,
                                     current_deployment_bound_contracts=0)
    write(DOCS / 'implementation-state.json', state)
    progress = read(DOCS / 'a2-ca65-progress.json')
    progress.update(current_window=args.window, current_open_names=0)
    write(DOCS / 'a2-ca65-progress.json', progress)
    print(json.dumps(launched))


if __name__ == '__main__':
    main()
