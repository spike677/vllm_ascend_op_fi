"""CPU checkpoint for the incomplete full candidate; no qualification claim."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(HERE)]
if os.name=='nt':
    path=Path(r'C:\Users\admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\jxrlib\jxrlib\bin')
    dll_handle=os.add_dll_directory(str(path)) if path.exists() else None
start=time.monotonic()
result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(HERE),pattern='test_*.py'))
paths=[p for directory in (HERE,ROOT/'fault_injection/b3') for p in sorted(directory.iterdir())
       if p.suffix in ('.py','.cpp','.h')]
paths+=list((ROOT/'dcatpfi_tools').glob('b3_*.py'))
paths+=list((ROOT/'src/demoncat/runtime/vllm_ascend/worker_extension').glob('b3_*.py'))
files={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
receipt=dict(status='PASSED' if result.wasSuccessful() else 'FAILED',tests=result.testsRun,
    errors=len(result.errors),failures=len(result.failures),seconds=time.monotonic()-start,
    files=files,source_manifest_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
    scope='implemented candidate paths only; pending handlers refuse enable',npu_validation=False)
if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps(receipt,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))
raise SystemExit(not result.wasSuccessful())
