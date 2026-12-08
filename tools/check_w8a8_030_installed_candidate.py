"""CPU fixture with the real 0.30 scheme class; no model forward or NPU calls."""
import hashlib
import inspect
import json
from pathlib import Path
import sys
import types

import torch
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from fault_injection.b3 import capability_inventory
from fault_injection.b3.stack import StackAdapter

candidate, expected, output = sys.argv[1:]
manifest=json.loads(Path('/'+candidate+'/source-manifest.json').read_bytes())
installed=Path(capability_inventory.__file__).resolve()
assert '/site-packages/' in str(installed)
assert hashlib.sha256(installed.read_bytes()).hexdigest()==manifest['fault_injection/b3/capability_inventory.py']
model=torch.nn.Module();model.config=types.SimpleNamespace(hidden_size=4)
linear=torch.nn.Module();linear.weight=torch.nn.Parameter(torch.ones((4,4),dtype=torch.int8,device='cpu'),requires_grad=False)
scheme=AscendW8A8DynamicLinearMethod()
linear.quant_method=types.SimpleNamespace(quant_method=scheme);model.add_module('projection',linear)
before=linear.weight.clone()
inventory=capability_inventory.build_inventory(model,environment={'launch':{'enforce_eager':True}})
guard=StackAdapter().check_source('quant.dynamic',Path(inspect.getsourcefile(type(scheme))))
assert guard['admissible']
assert inventory['features']['w8a8']['status']==expected
assert torch.equal(linear.weight,before) and not linear._forward_hooks
Path(output).write_text(json.dumps(dict(candidate=candidate,installed_path=str(installed),
    source_manifest_sha256=hashlib.sha256(Path('/'+candidate+'/source-manifest.json').read_bytes()).hexdigest(),
    w8a8=inventory['features']['w8a8'],scheme=inventory['modules'][1]['quantization']['scheme'],
    apply_binding=inventory['modules'][1]['quantization']['apply'],source_guard=guard,
    fixture_only=True,actual_qwen_model_loaded=False,forward_executed=False,device_access=False),indent=2)+'\n')
print(json.dumps(dict(candidate=candidate,w8a8=expected,source_guard_admissible=True)))
