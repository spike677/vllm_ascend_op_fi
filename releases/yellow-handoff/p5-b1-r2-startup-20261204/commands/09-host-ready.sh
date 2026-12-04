#!/bin/bash
set -euo pipefail
/opt/dcatpfi-r2/venv/bin/python - <<'PY'
import pathlib,time,json,os
r=pathlib.Path('/opt/dcatpfi-r2/evidence/text-20261204-01/ready.json');pid=int(pathlib.Path('/opt/dcatpfi-r2/ops/host.pid').read_text())
end=time.monotonic()+600
while not r.exists():
 os.kill(pid,0)
 assert time.monotonic()<end,'HOST_READINESS_TIMEOUT'
 time.sleep(2)
x=json.loads(r.read_bytes());print(json.dumps({'mechanisms':len(x['capabilities']),'socket_root':x['socket_root'],'ready':True}))
PY
curl --fail --silent --show-error --unix-socket /opt/dcatpfi-r2/evidence/text-20261204-01/sockets/inference.sock http://localhost/health
curl --fail --silent --show-error --unix-socket /opt/dcatpfi-r2/evidence/text-20261204-01/sockets/inference.sock http://localhost/audit
