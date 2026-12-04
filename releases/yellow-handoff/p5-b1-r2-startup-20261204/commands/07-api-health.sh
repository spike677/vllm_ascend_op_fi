#!/bin/bash
set -euo pipefail
curl --fail --silent --show-error --retry 90 --retry-connrefused --retry-delay 5 --retry-max-time 600 --max-time 5 http://127.0.0.1:18947/health
docker top dcat-r2-manual-text-20261204-01 -eo pid,ppid,args > /opt/dcatpfi-r2/ops/api-processes.txt
ss -ltnp 'sport = :18947' > /opt/dcatpfi-r2/ops/api-listener.txt
cat /opt/dcatpfi-r2/ops/api-listener.txt
