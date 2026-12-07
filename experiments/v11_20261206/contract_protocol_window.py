"""Actual foundation frame/idle-clean checks; no recipe is enabled."""
import json
import base64
import hashlib
import pathlib
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import contract_readonly_window as w
from contract_foundation_window import zero


def profiles(base=None):
    base = base or w.BASE
    plans = json.loads((base / 'm-a2-20261207/m06/validation.json').read_bytes())['profiles']
    old = json.loads((base / 'v11-a2-20261206/q03/plan.json').read_bytes())
    for name in ('8k',):
        item = next(i for i in old['items'] if i['profile'] == name)
        source = pathlib.Path(item['source_request'])
        raw = source.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == item['source_request_sha256'], 'REQUEST_ORIGINAL_SHA'
        body = json.loads(raw)['request']
        body.pop('request_id', None)
        body.update(max_tokens=4, temperature=0, seed=42, ignore_eos=True)
        plans[name] = dict(endpoint='chat' if name == 'vision' else 'completion', request=body,
            source_request=str(source), source_sha256=item['source_request_sha256'])
    image = pathlib.Path(old['image']['path']).read_bytes()
    assert hashlib.sha256(image).hexdigest() == old['image']['sha256'], 'IMAGE_ORIGINAL_SHA'
    assert image.startswith(b'\x89PNG\r\n\x1a\n'), 'IMAGE_PNG_REQUIRED'
    plans['vision'] = dict(endpoint='chat', image_sha256=old['image']['sha256'], request=dict(
        model='acceptance', max_tokens=4, temperature=0, seed=42, ignore_eos=True,
        chat_template_kwargs={'enable_thinking': False}, messages=[dict(role='user', content=[
            dict(type='image_url', image_url=dict(url='data:image/png;base64,' + base64.b64encode(image).decode())),
            dict(type='text', text='Describe the image in one sentence.')])]))
    assert set(plans) == {'text', 'b8', '8k', 'vision', 'communication'}
    return plans


def rpc(action, payload=None):
    rows = w.request('/collective_rpc', dict(method='demoncat_b3', args=[action, payload or {}], timeout=60), timeout=75)['results']
    assert sorted(r['rank'] for r in rows) == [0, 1] and all(r['ok'] for r in rows), rows
    return rows


def normalized_result(response, evidence, prefix, expected_choices, max_tokens):
    from dcatpfi_tools.b3_inject_proof import output_fingerprint
    proof = output_fingerprint(response, evidence, [0, 1], request_id=prefix, expected_choices=expected_choices)
    ranks = proof['result']['logits']
    assert ranks[0]['requests'] == ranks[1]['requests'], 'LOGITS_RANK_DIVERGED'
    choices = {c['index']: c for c in response['choices']}
    count = 0
    for item in ranks[0]['requests']:
        index = item['index'][0]; steps = item['steps']; count += len(steps)
        assert 0 < len(steps) <= max_tokens, 'INVALID_LOGITS_STEP_COUNT'
        assert choices[index]['finish_reason'] == 'stop' or (
            choices[index]['finish_reason'] == 'length' and len(steps) == max_tokens), 'FINISH_STEP_COUNT'
        assert all(not any(s[k] for k in ('nan', 'posinf', 'neginf')) for s in steps), 'NONFINITE_BASELINE'
    assert count == response['usage']['completion_tokens'], 'TOTAL_LOGITS_TOKEN_COUNT'
    return proof['result']['logits']


def execute_profile(name, plan, phase):
    rpc('measurement', {'enabled': True})  # discard only this tool's previous retained logits
    body = dict(plan['request'], request_id='foundation-' + name + '-' + phase + '-' + uuid.uuid4().hex)
    endpoint = '/v1/chat/completions' if plan['endpoint'] == 'chat' else '/v1/completions'
    w.save(name + '-' + phase + '-request.json', body)
    started = time.monotonic()
    response = w.request(endpoint, body, timeout=300)
    w.save(name + '-' + phase + '-response.json', response)
    prefix = ('chatcmpl-' if plan['endpoint'] == 'chat' else 'cmpl-') + body['request_id']
    evidence = rpc('evidence', {'request_id': prefix})
    w.save(name + '-' + phase + '-logits.json', evidence)
    expected = 8 if name == 'b8' else 1
    logits = normalized_result(response, evidence, prefix, expected, body['max_tokens'])
    result = dict(seconds=time.monotonic() - started, logits=logits, choices=response['choices'], usage=response['usage'])
    w.save(name + '-' + phase + '-review.json', result)
    return result


def main():
    w.CANDIDATE = w.BASE / 'v11-contracts-20261207/ca14'
    w.ROOT = w.BASE / 'v11-contracts-20261207/ca14-binding-w11'
    w.CONTAINER = 'dcat-contract-ca14-binding-w11'
    sys.path.insert(0, str(w.CANDIDATE / 'source'))  # host-only pure evidence normalizer; service imports its wheel
    w.PORT = 18974
    w.STATE.update(read_only=False, injection_allowed=False, scope='real frame and idle clean only', container=w.CONTAINER)
    w.ROOT.mkdir(exist_ok=False)
    w.state('PRECHECK')
    assert shutil.disk_usage('/home').free >= 10 * 1024**3, 'HOME_FREE_BELOW_10_GIB'
    npu = w.command(['npu-smi', 'info'], 'npu-before.txt')
    assert all('No running processes found in NPU %s' % i in npu for i in (2, 5)), 'NPU_NOT_IDLE'
    with socket.socket() as check:
        check.bind(('127.0.0.1', w.PORT))
    receipt = json.loads((w.CANDIDATE / 'no-device.json').read_bytes())
    assert receipt['status'] == 'PASSED' and receipt['skipped'] == 0
    old = w.BASE / 'v11-contracts-20261207/ca06-foundation-w06'
    launch = json.loads((old / 'launch.json').read_bytes())
    launch = [s.replace(str(w.BASE / 'v11-contracts-20261207/ca06'), str(w.CANDIDATE))
               .replace('ca14-foundation-w06', 'ca14-binding-w11')
               .replace('dcat-contract-ca06-foundation-w06', w.CONTAINER) for s in launch]
    script = (old / 'launch.sh').read_text().replace('source /usr/local/Ascend/cann/set_env.sh',
        'export PYTHONPATH=${PYTHONPATH:-}\nsource /usr/local/Ascend/cann/set_env.sh')
    identity = '''python -P /candidate/source/experiments/v11_20261206/rc1_identity.py /candidate /model /evidence/installed-identity.json
export DCAT_ENVIRONMENT_IDENTITY=/evidence/installed-identity.json
export DCAT_ENVIRONMENT_IDENTITY_SHA256=$(sha256sum "$DCAT_ENVIRONMENT_IDENTITY" | cut -d' ' -f1)
export DCAT_MODEL_ARTIFACT_MANIFEST_SHA256=$(python -P -c 'import json; print(json.load(open("/evidence/installed-identity.json"))["model_artifact_manifest_sha256"])')
'''
    script = script.replace('cd /tmp\n', identity + 'cd /tmp\n')
    (w.ROOT / 'launch.sh').write_text(script)
    w.save('launch.json', launch)
    plans = profiles()
    w.save('profiles.json', plans)
    w.state('STARTING', source_manifest_sha256=receipt['source_manifest_sha256'])
    with (w.ROOT / 'server.log').open('w') as log:
        process = subprocess.Popen(launch, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError('SERVER_EXITED:' + str(process.returncode))
                try:
                    with urllib.request.urlopen('http://127.0.0.1:18974/health', timeout=5) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    pass
                w.state('STARTING'); time.sleep(5)
            else:
                raise RuntimeError('SERVER_START_TIMEOUT')
            bootstrap = w.request('/b3/control', dict(action='list'), timeout=180)
            w.save('bootstrap.json', bootstrap)
            assert bootstrap['exit_code'] == 0
            assert all(r['value']['model_step_observer'] and
                       r['value']['shared_contracts']['bound_contracts'] == 0 for r in bootstrap['ranks'])
            rejected = w.request('/collective_rpc',dict(method='demoncat_b3',args=[
                'foundation_finalize',{'PASS':True}],timeout=60),timeout=75)['results']
            w.save('untrusted-pass-refused.json',rejected)
            assert len(rejected)==2 and all(not r['ok'] and 'FOUNDATION_ALL_RANK_BINDING_REFUSED' in r['code'] for r in rejected)
            zero(rejected)
            w.save('foundation-before.json', rpc('foundation_report'))
            results = {}
            for name in ('text', 'b8', '8k', 'vision'):
                w.state('PROFILE_RUNNING', profile=name)
                plan = plans[name]
                # A warmup is excluded from the exact pair, retained separately.
                rpc('measurement', {'enabled': False})
                endpoint = '/v1/chat/completions' if plan['endpoint'] == 'chat' else '/v1/completions'
                w.save(name + '-warmup.json', w.request(endpoint, plan['request'], timeout=300))
                before = execute_profile(name, plan, 'before')
                assert not w.request('/is_paused')['is_paused'], 'FOREIGN_PAUSE'
                host = w.request('/b3/control', dict(action='foundation_check'), timeout=90)
                w.save(name + '-host-check.json', host)
                assert host['exit_code'] == 0 and host['ingress_drained'] and host['own_pause_resumed'], host
                assert host['binding_granted'] and all(r['value']['foundation']['status']=='PASS' for r in host['bindings'])
                assert not host['scheduler_paused'] and not host['mutation_recovery_tested']
                cleaned = host['clean']
                w.save(name + '-clean.json', cleaned); zero(cleaned)
                assert not w.request('/is_paused')['is_paused']
                after = execute_profile(name, plan, 'after')
                assert all(before[k] == after[k] for k in ('logits', 'choices', 'usage')), 'IDLE_CLEAN_OUTPUT_CHANGED'
                results[name] = dict(before_seconds=before['seconds'], after_seconds=after['seconds'],
                                     exact_response_and_full_logits=True, mutation_recovery_tested=False)
                w.save('profile-results.json', results)
            report = rpc('foundation_report'); w.save('foundation-after.json', report)
            assert all(r['value']['complete'] and not r['value']['dropped'] for r in report)
            audit = rpc('audit'); w.save('audit-final.json', audit); zero(audit)
            final_bootstrap = w.request('/b3/control',dict(action='list'),timeout=180)
            w.save('bootstrap-final.json',final_bootstrap)
            assert all(r['value']['shared_contracts']['bound_contracts']==4 for r in final_bootstrap['ranks'])
            assert all(not item['supported'] for r in final_bootstrap['ranks'] for item in r['value']['recipes'].values())
            w.save('readiness.json', w.request('/b3/readiness'))
            w.state('PASSED', profiles=list(results), exact_full_logits=True, audit_zero=True,
                    complete_bindings=4, mutation_recovery_tested=False, qualification_granted=False)
        except BaseException as error:
            w.state('FAILED', error=type(error).__name__ + ':' + str(error))
        finally:
            w.command(['docker', 'stop', '--time', '30', w.CONTAINER], 'stop.txt', timeout=60)
            process.wait(timeout=30)
            w.state(w.STATE['status'], window_closed=True, isolation_removed=True)
            w.command(['npu-smi', 'info'], 'npu-after.txt')
            w.save('SHA256SUMS.json', {p.name: w.hashlib.sha256(p.read_bytes()).hexdigest()
                for p in w.ROOT.iterdir() if p.is_file() and p.name != 'SHA256SUMS.json'})
    if w.STATE['status'] != 'PASSED':
        raise SystemExit(1)


if __name__ == '__main__':
    main()


