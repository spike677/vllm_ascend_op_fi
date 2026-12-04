#!/bin/bash
set -euo pipefail
curl --fail --silent --show-error --unix-socket /opt/dcatpfi-r2/evidence/text-20261204-01/sockets/inference.sock http://localhost/health > /opt/dcatpfi-r2/ops/pre-stop-health.json
/opt/dcatpfi-r2/venv/bin/python -c 'import json; assert json.load(open("/opt/dcatpfi-r2/ops/pre-stop-health.json"))["ready"] is True'
curl --fail --silent --show-error --unix-socket /opt/dcatpfi-r2/evidence/text-20261204-01/sockets/inference.sock http://localhost/audit > /opt/dcatpfi-r2/ops/pre-stop-audit.json
/opt/dcatpfi-r2/venv/bin/python - <<'PY'
import json,pathlib
r=json.loads(pathlib.Path('/opt/dcatpfi-r2/ops/pre-stop-audit.json').read_bytes())['ranks']
assert len(r)==2 and all(x[k]==0 for x in r for k in ('leases','owners','bindings','wrappers')),'CLEAN_CURRENT_MECHANISM_FIRST'
p=pathlib.Path('/opt/dcatpfi-r2/evidence/text-20261204-01/host-complete.json')
with p.open('x') as f:f.write('{"status":"PASSED"}\n')
PY
/opt/dcatpfi-r2/venv/bin/python - <<'PY'
import time,pathlib,json
root=pathlib.Path('/opt/dcatpfi-r2/evidence/text-20261204-01');end=time.monotonic()+90
while not (root/'final-audit.json').exists() or pathlib.Path('/run/dcatpfi/current/index.json').exists():
 assert time.monotonic()<end,'HOST_DID_NOT_COMPLETE_CLEAN_SHUTDOWN'
 time.sleep(1)
x=json.loads((root/'final-audit.json').read_bytes());assert len(x)==2 and all(r[k]==0 for r in x for k in ('leases','owners','bindings','wrappers'))
PY
docker stop --time 45 dcat-r2-manual-text-20261204-01
date -Is > /opt/dcatpfi-r2/ops/release
