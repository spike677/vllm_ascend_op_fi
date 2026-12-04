#!/bin/bash
set -euo pipefail
unset PYTHONPATH DCAT_L3 DCAT_SOCKET DCAT_SESSION DEMONCAT_RUNTIME_DIR
nohup /opt/dcatpfi-r2/venv/bin/dcatpfi-host \
 --config /opt/dcatpfi-r2/config/text/host-config.json \
 --config-sha256 "$(sha256sum /opt/dcatpfi-r2/config/text/host-config.json | cut -d ' ' -f 1)" \
 --evidence-root /opt/dcatpfi-r2/evidence/text-20261204-01 \
 > /opt/dcatpfi-r2/ops/logs/host.log 2>&1 < /dev/null &
printf '%s\n' "$!" > /opt/dcatpfi-r2/ops/host.pid
cat /opt/dcatpfi-r2/ops/host.pid
