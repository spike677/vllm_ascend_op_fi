"""Prepared-only .86 launcher; live use requires the owner's explicit approval.

Uses a private container, physical cards 4/5 only and a 7200-second bound.
Never stops other jobs and never writes under the model directory.
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

IMAGE = 'sha256:74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('group', choices=('baseline', 'R1', 'R2'))
    parser.add_argument('--root', type=pathlib.Path, required=True)
    parser.add_argument('--model', type=pathlib.Path, required=True)
    parser.add_argument('--evidence', type=pathlib.Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--approved-by-owner', action='store_true')
    args = parser.parse_args()
    root, model, out = args.root.resolve(), args.model.resolve(), args.evidence.resolve()
    assert not out.is_relative_to(model), 'OUTPUT_MUST_BE_OUTSIDE_MODEL'
    assert args.prepare_only or args.approved_by_owner, 'OWNER_APPROVAL_REQUIRED'
    assert not out.exists(), 'EVIDENCE_DIRECTORY_ALREADY_EXISTS'
    out.mkdir(parents=True)
    container = 'dcat-ca63-yellow-' + args.group.lower() + '-' + datetime.datetime.now().strftime('%Y%m%d%H%M%S')
    candidate = root / 'candidate'
    python_client = root / 'tools/yellow86_ca63_client.py'
    product = args.group != 'baseline'
    if product:
        subprocess.run([sys.executable, str(python_client), 'prepare', '--candidate', str(candidate),
            '--records', str(root / 'references' / (args.group + '-c22.json')), '--evidence', str(out),
            '--group', args.group, '--container', container], check=True)
    common = ['--served-model-name', 'acceptance', '--host', '127.0.0.1', '--port', '19374',
        '--dtype', 'bfloat16', '--quantization', 'ascend', '--tensor-parallel-size', '2',
        '--distributed-executor-backend', 'mp', '--enforce-eager', '--no-enable-prefix-caching',
        '--no-async-scheduling', '--enable-chunked-prefill', '--max-num-batched-tokens', '8192',
        '--max-model-len', '8192', '--max-num-seqs', '8' if product else '1',
        '--mm-processor-cache-gb', '0', '--block-size', '128', '--gpu-memory-utilization', '0.8',
        '--seed', '42', '--trust-remote-code', '--limit-mm-per-prompt', '{"image":1,"video":0}']
    serve = ['python', '-P', '-m', 'dcatpfi_tools.b3_serve' if product else 'vllm.entrypoints.openai.api_server',
             '--model', '/model', *common]
    if product:
        serve += ['--worker-extension-cls', 'demoncat.runtime.vllm_ascend.worker_extension.v11_contract_extension.V11ContractExtension']
    script = '''set -euo pipefail
unset PYTHONPATH LD_PRELOAD DCAT_B3_KV_ENGINE DCAT_B3_PILOT_AUTHORITY DCAT_B3_AUTHORITY DCAT_V11_CONTRACT_AUTHORITY
export PYTHONPATH=
if [ -f /usr/local/Ascend/cann/set_env.sh ]; then source /usr/local/Ascend/cann/set_env.sh
elif [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then source /usr/local/Ascend/ascend-toolkit/set_env.sh
else echo CANN_ENV_NOT_FOUND; exit 4; fi
export ASCEND_RT_VISIBLE_DEVICES=0,1 PYTHONDONTWRITEBYTECODE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 OMP_NUM_THREADS=4 TASK_QUEUE_ENABLE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
'''
    if product:
        script += '''python -m pip install --no-index --no-deps --no-compile /bundle/base-wheels/*.whl
python -m pip install --no-index --no-deps --no-compile /candidate/*.whl
export DCAT_CONTRACT_SURVEY_AUTHORITY=dedicated-readonly-only DCAT_CONTRACT_SURVEY_MEMBERS='[0,1]'
export DCAT_B3_AUTHORITY=dedicated-candidate DCAT_V11_CONTRACT_AUTHORITY=dedicated-contract-candidate DCAT_B3_MODE=daily DCAT_B3_PORT=19374
export DCAT_IMAGE_DIGEST=IMAGE_VALUE
python -P /candidate/source/experiments/v11_20261206/rc1_identity.py /candidate /model /evidence/installed-identity.json
python -P -c 'import json; expected=json.load(open("/evidence/model-precheck.json")); actual=json.load(open("/evidence/installed-identity.json")); assert expected["status"]=="PASSED" and expected["files"]==actual["model_artifacts"], "MODEL_CHANGED_SINCE_PRECHECK"'
export DCAT_ENVIRONMENT_IDENTITY=/evidence/installed-identity.json
export DCAT_ENVIRONMENT_IDENTITY_SHA256=$(sha256sum "$DCAT_ENVIRONMENT_IDENTITY" | cut -d' ' -f1)
export DCAT_MODEL_ARTIFACT_MANIFEST_SHA256=$(python -P -c 'import json; print(json.load(open("/evidence/installed-identity.json"))["model_artifact_manifest_sha256"])')
export DCAT_B3_VALIDATION_CONFIG=/evidence/validation.json
export DCAT_B3_VALIDATION_SHA256=$(sha256sum /evidence/validation.json | cut -d' ' -f1)
python -P -c 'import fault_injection.b3.contract_survey as s; from demoncat.runtime.vllm_ascend.worker_extension.v11_contract_extension import V11ContractExtension; assert "/candidate/" not in s.__file__; print("INSTALLED_IMPORT_OK",s.__file__)'
'''.replace('IMAGE_VALUE', IMAGE)
    script += 'cd /tmp\nexec ' + shlex.join(serve) + '\n'
    (out / 'launch.sh').write_bytes(script.encode('utf-8'))
    launch = ['docker', 'run', '--runtime', 'runc', '--name', container, '--network', 'host',
        '--cpus', '12', '--memory', '64g', '--shm-size', '4g',
        '--device', '/dev/davinci4', '--device', '/dev/davinci5', '--device', '/dev/davinci_manager',
        '--device', '/dev/devmm_svm', '--device', '/dev/hisi_hdc',
        '-v', str(model) + ':/model:ro', '-v', str(out) + ':/evidence:rw',
        '-v', '/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
        '-v', '/usr/local/dcmi:/usr/local/dcmi:ro', '-v', '/dev/null:/etc/ld.so.preload:ro']
    if product:
        launch += ['-v', str(root) + ':/bundle:ro', '-v', str(candidate) + ':/candidate:ro']
    launch += ['--entrypoint', 'bash', IMAGE, '/evidence/launch.sh']
    # Private launch metadata contains actual host paths; omit it from the
    # deidentified return and provide a separately hashed normalized copy.
    (out / 'launch-private.json').write_text(json.dumps(launch, indent=2) + '\n')
    (out / 'launch-public.json').write_text(json.dumps([
        v.replace(str(model), '<MODEL>').replace(str(out), '<EVIDENCE>').replace(str(root), '<BUNDLE>')
        for v in launch], indent=2) + '\n')
    if args.prepare_only:
        print(json.dumps(dict(status='PREPARED_NOT_STARTED', group=args.group, container=container)))
        return
    assert model.is_dir()
    precheck = out.parent.parent / 'precheck/model-all-files.json'
    checked_model = json.loads(precheck.read_bytes())
    assert checked_model['status'] == 'PASSED', 'FULL_MODEL_PRECHECK_REQUIRED'
    shutil.copyfile(precheck, out / 'model-precheck.json')
    assert shutil.disk_usage('/home').free >= 10 * 1024**3, 'HOME_FREE_BELOW_10_GIB'
    npu = subprocess.check_output(['npu-smi', 'info'], text=True)
    (out / 'npu-before-private.txt').write_text(npu)
    assert all('No running processes found in NPU %s' % i in npu for i in (4, 5)), 'NPU_NOT_IDLE_NO_OTHER_JOB_STOPPED'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 19374))
    actual_image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', IMAGE], text=True).strip()
    assert actual_image == IMAGE, 'IMAGE_ID_MISMATCH'
    if product:
        ordinary = json.loads((out.parent / 'baseline/window-result.json').read_bytes())
        assert ordinary['status'] == 'ORDINARY_BASELINE_PASSED' and ordinary['window_closed'], 'ORDINARY_BASELINE_REQUIRED'
        # R2 is gated on the completed R1 report, never on A2 qualification.
        if args.group == 'R2':
            prior = json.loads((out.parent / 'R1/state.json').read_bytes())
            assert prior['status'] == 'EXECUTED_PENDING_INDEPENDENT_REVIEW'
            assert not prior.get('recovery_required') and not prior['fault_active']
            closed = json.loads((out.parent / 'R1/window-result.json').read_bytes())
            assert closed['window_closed'] and closed['status'] == 'EXECUTED_PENDING_INDEPENDENT_REVIEW'
    started = time.monotonic()
    result = dict(group=args.group, status='STARTING', deadline_seconds=7200)
    with (out / 'server-private.log').open('w') as log:
        process = subprocess.Popen(launch, stdout=log, stderr=subprocess.STDOUT)
        try:
            while time.monotonic() - started < 1800:
                assert process.poll() is None, 'SERVER_EXITED'
                try:
                    with urllib.request.urlopen('http://127.0.0.1:19374/health', timeout=5) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(5)
            else:
                raise TimeoutError('STARTUP_TIMEOUT')
            if product:
                command = [sys.executable, str(python_client), 'run', '--candidate', str(candidate),
                    '--records', str(root / 'references' / (args.group + '-c22.json')), '--evidence', str(out),
                    '--group', args.group, '--container', container, '--approved-by-owner']
                subprocess.run(command, check=True, timeout=max(1, 7000 - (time.monotonic() - started)))
                result['status'] = 'EXECUTED_PENDING_INDEPENDENT_REVIEW'
            else:
                body = dict(model='acceptance', prompt='Reply with the word OK.', max_tokens=4, temperature=0, stream=False)
                (out / 'request.json').write_text(json.dumps(body) + '\n')
                request = urllib.request.Request('http://127.0.0.1:19374/v1/completions',
                    data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(request, timeout=300) as response:
                    raw = response.read()
                (out / 'response.json').write_bytes(raw)
                parsed = json.loads(raw)
                assert parsed['model'] == 'acceptance' and parsed['choices'][0]['text'] == '\n\nOK', 'ORDINARY_BASELINE_DIFFERS_FROM_RECEIPT'
                result['status'] = 'ORDINARY_BASELINE_PASSED'
        except BaseException as error:
            result.update(status='STOPPED_REQUIRES_REVIEW', reason=repr(error), recovery_required=product)
            if product:
                try:
                    request = urllib.request.Request('http://127.0.0.1:19374/b3/control',
                        data=json.dumps(dict(action='clean', payload={})).encode(), headers={'Content-Type': 'application/json'})
                    with urllib.request.urlopen(request, timeout=30) as response:
                        (out / 'bounded-clean.json').write_bytes(response.read())
                except Exception as cleanup_error:
                    (out / 'bounded-clean-error.json').write_text(json.dumps(dict(reason=repr(cleanup_error))))
        finally:
            stopped = subprocess.run(['docker', 'stop', '--time', '30', container], capture_output=True, timeout=45)
            (out / 'stop.txt').write_bytes(stopped.stdout + stopped.stderr)
            process.wait(timeout=30)
            (out / 'npu-after-private.txt').write_text(subprocess.check_output(['npu-smi', 'info'], text=True))
            result.update(window_closed=True, seconds=time.monotonic() - started, current_open_names=0)
            (out / 'window-result.json').write_text(json.dumps(result, indent=2) + '\n')
            (out / 'SHA256SUMS.json').write_text(json.dumps({str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.json'}, sort_keys=True) + '\n')
    print(json.dumps(result))
    if result['status'] == 'STOPPED_REQUIRES_REVIEW':
        raise SystemExit(5)


if __name__ == '__main__':
    main()
