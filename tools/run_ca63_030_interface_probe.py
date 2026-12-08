"""124: real driver libraries, no device nodes, no model or group construction."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path('/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207/ca63-regression-preflight')
IMAGE='sha256:74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db'
NAME='dcat-ca63-v030-interface-only'


def main():
    output=ROOT/'v030-interface-probe';output.mkdir(exist_ok=False)
    code='''import inspect,json
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from vllm.distributed.parallel_state import get_tp_group
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
objects=[('execute_model',NPUModelRunner.execute_model),('sample_tokens',NPUModelRunner.sample_tokens),
         ('compute_logits',Qwen3_5ForConditionalGeneration.compute_logits),('get_tp_group',get_tp_group)]
result={n:dict(callable=callable(f),signature=str(inspect.signature(f)),module=f.__module__,qualname=f.__qualname__) for n,f in objects}
result['quantization_class']=AscendW8A8DynamicLinearMethod.__module__+'.'+AscendW8A8DynamicLinearMethod.__qualname__
print('INTERFACE_JSON='+json.dumps(result))
'''
    (output/'probe.py').write_text(code)
    script='''set -euo pipefail
unset PYTHONPATH LD_PRELOAD
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
python -I /output/probe.py
'''
    (output/'run.sh').write_text(script)
    args=['docker','run','--name',NAME,'--network','none','--cpus','2','--memory','4g',
          '--entrypoint','bash','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
          '-v',str(output)+':/output',IMAGE,'/output/run.sh']
    (output/'launch.json').write_text(json.dumps(dict(command=args,image_id=IMAGE,devices=[],
        driver_mount_readonly=True,model_constructed=False,group_initialized=False,
        started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    try:
        with (output/'probe.log').open('w') as log:
            run=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=180)
        code=run.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','stop','-t','10',NAME],timeout=30);code=124
    info=json.loads(subprocess.check_output(['docker','inspect',NAME]))[0]
    assert not info['HostConfig']['Devices'] and not info['HostConfig']['Privileged']
    assert info['Image']==IMAGE
    (output/'container-inspect.json').write_text(json.dumps(info,indent=2)+'\n')
    (output/'driver-version.info').write_bytes(Path('/usr/local/Ascend/driver/version.info').read_bytes())
    receipt=dict(exit_code=code,closed=not info['State']['Running'],device_access=False,
                 completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (output/'SHA256SUMS.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(output.iterdir()) if p.is_file()},indent=2)+'\n')
    print(json.dumps(receipt));raise SystemExit(code)


if __name__=='__main__':main()
