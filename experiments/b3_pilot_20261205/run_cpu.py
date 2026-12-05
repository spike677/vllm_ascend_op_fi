"""CPU tests plus a receipt tied to the candidate Python file manifest."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(HERE)]
if os.name == 'nt':
    runtime = Path(r'C:\Users\admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\jxrlib\jxrlib\bin')
    dll_directory = os.add_dll_directory(str(runtime)) if runtime.exists() else None

start = time.monotonic()
suite = unittest.defaultTestLoader.discover(str(HERE), pattern='test_*.py')
result = unittest.TextTestRunner(verbosity=2).run(suite)
files = {str(p.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(HERE.glob('*.py'))}
manifest_sha = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
receipt = dict(status='PASSED' if result.wasSuccessful() else 'FAILED',
               tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
               seconds=time.monotonic()-start, source_manifest_sha256=manifest_sha,
               files=files, npu_validation=False)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(receipt, indent=2), encoding='utf8')
print(json.dumps(receipt))
raise SystemExit(0 if result.wasSuccessful() else 1)
