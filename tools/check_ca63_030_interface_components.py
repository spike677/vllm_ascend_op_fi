"""Independent import results: a runner failure must not hide other interfaces."""
import json
import subprocess
import sys
from pathlib import Path

CASES={
    'tp_group': 'from vllm.distributed.parallel_state import get_tp_group as value',
    'quantization_class': 'from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod as value',
    'compute_logits': 'from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration\nvalue=Qwen3_5ForConditionalGeneration.compute_logits',
}
results={}
for name,statement in CASES.items():
    code=statement+'\nimport json,inspect\nprint("INTERFACE_JSON="+json.dumps(dict(module=value.__module__,qualname=value.__qualname__,signature=str(inspect.signature(value)),callable=callable(value))))'
    try:
        run=subprocess.run([sys.executable,'-I','-c',code],capture_output=True,text=True,timeout=120)
        results[name]=dict(exit_code=run.returncode,stdout=run.stdout,stderr=run.stderr,
                          status='IMPORTED_NOT_EXECUTED' if run.returncode==0 else 'IMPORT_UNPROVEN')
    except subprocess.TimeoutExpired:
        results[name]=dict(status='IMPORT_TIMEOUT')
    print(json.dumps(dict(name=name,status=results[name]['status'])),flush=True)
Path('/output/components.json').write_text(json.dumps(dict(results=results,model_constructed=False,
    group_initialized=False,methods_called=False,device_nodes_mounted=False),indent=2)+'\n')
