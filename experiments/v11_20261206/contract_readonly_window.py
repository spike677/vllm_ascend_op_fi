"""Bounded A2 readonly census controller. Stops only its own named container."""
import datetime
import hashlib
import json
import pathlib
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request

BASE = pathlib.Path('/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205')
CANDIDATE = BASE / 'v11-contracts-20261207/ca04'
ROOT = BASE / 'v11-contracts-20261207/ca04-readonly-w04'
OLD = BASE / 'm-a2-20261207/m06'
CONTAINER = 'dcat-contract-ca04-readonly-w04'
PORT = 18973
IMAGE = 'sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702'
START = time.monotonic()
STATE = dict(status='PRECHECK', read_only=True, injection_allowed=False, container=CONTAINER,
             deadline_seconds=7200, isolation_policy='NEVER_STOP_OTHERS', isolation_installed=False)

def save(name, value):
    path = ROOT / name
    data = json.dumps(value, ensure_ascii=False, indent=2).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()

def state(status, **details):
    STATE.update(status=status, updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 elapsed_seconds=time.monotonic() - START, **details)
    save('state.json', STATE)

def command(args, path, timeout=60):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    (ROOT / path).write_bytes(result.stdout)
    if result.returncode:
        raise RuntimeError('COMMAND_FAILED:' + args[0] + ':' + path)
    return result.stdout.decode(errors='replace')

def request(path, payload=None, timeout=180):
    if time.monotonic() - START > 6900:
        raise RuntimeError('READONLY_WINDOW_DEADLINE_REACHED')
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request('http://127.0.0.1:%s%s' % (PORT, path), data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())

def output_identity(response):
    return {k: response[k] for k in ('choices', 'usage')}

def main():
    ROOT.mkdir(exist_ok=False)
    state('PRECHECK')
    disk = shutil.disk_usage('/home')
    if disk.free < 10 * 1024 ** 3:
        raise RuntimeError('HOME_FREE_BELOW_10_GIB')
    STATE['home_free_bytes'] = disk.free
    npu = command(['npu-smi', 'info'], 'npu-before.txt')
    if not all('No running processes found in NPU %s' % rank in npu for rank in (2, 5)):
        raise RuntimeError('NPU_NOT_IDLE_NO_OTHER_PROCESS_STOPPED')
    with socket.socket() as port_check:
        port_check.bind(('127.0.0.1', PORT))
    no_device = json.loads((CANDIDATE / 'no-device.json').read_bytes())
    assert no_device['status'] == 'PASSED' and no_device['skipped'] == 0
    launch = json.loads((OLD / 'launch.json').read_bytes())
    launch = [item.replace(str(BASE / 'v11-candidates/m05'), str(CANDIDATE))
              .replace(str(OLD), str(ROOT)).replace('dcat-v11-m-m06', CONTAINER)
              .replace('DCAT_B3_URL=http://127.0.0.1:18971', 'DCAT_CONTRACT_SURVEY_AUTHORITY=dedicated-readonly-only')
              for item in launch]
    save('launch.json', launch)
    # Keep the original, image-matching CANN mounts; install no injection engine,
    # Native preload, permit, host or Runtime. Only the dedicated readonly extension.
    script = '''set -euo pipefail
unset PYTHONPATH LD_PRELOAD DCAT_B3_KV_ENGINE DCAT_B3_PILOT_AUTHORITY
source /usr/local/Ascend/cann/set_env.sh
unset ASCEND_RT_VISIBLE_DEVICES
export PYTHONDONTWRITEBYTECODE=1
python -m pip install --no-index --no-deps --no-compile /baseline/wheels/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
export DCAT_CONTRACT_SURVEY_AUTHORITY=dedicated-readonly-only DCAT_CONTRACT_SURVEY_MEMBERS='[0,1]'
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 OMP_NUM_THREADS=4 TASK_QUEUE_ENABLE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export DCAT_IMAGE_DIGEST=IMAGE_VALUE
python -P -c 'import acl; import vllm_ascend.worker.worker; import fault_injection.b3.contract_survey as s; assert "/candidate/" not in s.__file__; print("CONTRACT_WORKER_INSTALLED_IMPORT_OK", s.__file__)'
export PYTHONPATH=/candidate/readonly-kit:${PYTHONPATH:-}
python -P /candidate/readonly-kit/check.py
cd /tmp
exec python -P /candidate/readonly-kit/serve.py --model /model --served-model-name acceptance --host 127.0.0.1 --port PORT_VALUE --dtype bfloat16 --quantization ascend --tensor-parallel-size 2 --distributed-executor-backend mp --enforce-eager --no-enable-prefix-caching --no-async-scheduling --enable-chunked-prefill --max-num-batched-tokens 8192 --max-model-len 8192 --max-num-seqs 8 --mm-processor-cache-gb 0 --block-size 128 --gpu-memory-utilization 0.8 --seed 42 --trust-remote-code --worker-extension-cls dcatpfi_contract_survey.worker.V11SurveyExtension --limit-mm-per-prompt '{"image":1,"video":0}'
'''.replace('IMAGE_VALUE', IMAGE).replace('PORT_VALUE', str(PORT))
    (ROOT / 'launch.sh').write_text(script)
    state('STARTING', source_manifest_sha256=no_device['source_manifest_sha256'])
    with (ROOT / 'server.log').open('w') as log:
        process = subprocess.Popen(launch, stdout=log, stderr=subprocess.STDOUT)
        STATE['docker_client_pid'] = process.pid
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError('SERVER_EXITED:' + str(process.returncode))
                try:
                    with urllib.request.urlopen('http://127.0.0.1:%s/health' % PORT, timeout=5) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    pass
                state('STARTING')
                time.sleep(5)
            else:
                raise RuntimeError('SERVER_START_TIMEOUT')
            state('SURVEY')
            survey = request('/v11/contracts')
            save('survey-before.json', survey)
            assert survey['status'] == 'READONLY_COMPLETE', survey
            params = dict(model='acceptance', prompt='The sum of 12 and 19 is', max_tokens=4,
                          temperature=0, seed=42, logprobs=5)
            save('request.json', params)
            state('BASELINE')
            save('warmup.json', request('/v1/completions', params))
            baseline = request('/v1/completions', params)
            save('baseline.json', baseline)
            state('CAPTURE')
            start = request('/v11/contracts/capture/start', dict(max_events=100000, max_bytes=128 * 1024 * 1024))
            save('capture-start.json', start)
            observed = request('/v1/completions', params, timeout=300)
            save('observed.json', observed)
            stop = request('/v11/contracts/capture/stop', {})
            save('capture-stop.json', stop)
            totals = {r['rank']: r['total_events'] for r in stop['ranks']}
            assert all(r['complete'] for r in stop['ranks']), 'CAPTURE_INCOMPLETE'
            state('PAGING', total_events=totals)
            for cursor in range(0, max(totals.values()), 128):
                save('capture-page-%06d.json' % cursor,
                     request('/v11/contracts/capture/page', dict(rank_cursors={str(r): min(cursor, n)
                             for r, n in totals.items()}, limit=128)))
                if cursor % 1024 == 0:
                    state('PAGING', paged_cursor=cursor, total_events=totals)
            state('RESTORE_CHECK')
            restored = request('/v1/completions', params)
            save('restored.json', restored)
            after = request('/v11/contracts')
            save('survey-after.json', after)
            assert output_identity(baseline) == output_identity(observed) == output_identity(restored), 'READONLY_OUTPUT_CHANGED'
            for before, later in zip(survey['ranks'], after['ranks']):
                assert before['model_capabilities'] == later['model_capabilities'], 'METHOD_OR_MODEL_IDENTITY_CHANGED'
            state('PASSED', bound_contracts=survey['bound_contracts'], name_states=survey['name_states'],
                  capture_events=totals, exact_completions_restored=True, method_identity_restored=True)
        except BaseException as error:
            state('FAILED', error=type(error).__name__ + ':' + str(error))
        finally:
            command(['docker', 'stop', '--time', '30', CONTAINER], 'stop.txt', timeout=60)
            process.wait(timeout=30)
            state(STATE['status'], window_closed=True, isolation_removed=True)
            command(['npu-smi', 'info'], 'npu-after.txt')
            hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in ROOT.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.json'}
            save('SHA256SUMS.json', hashes)

if __name__ == '__main__':
    main()
