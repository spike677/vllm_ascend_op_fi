#!/bin/bash
set -euo pipefail
cp /home/dcat-q38-full-20261201/r2-text3-1796369462617520703/source/exclusive_window.py /opt/dcatpfi-r2/ops/exclusive_window.py
echo 'e91dead838c53dfe0799e438e29be074e6480835d027ba5d885f58faf7b7b964  /opt/dcatpfi-r2/ops/exclusive_window.py' | sha256sum --check
nohup /root/miniconda3/bin/python -S /opt/dcatpfi-r2/ops/exclusive_window.py /opt/dcatpfi-r2/ops 7200 > /opt/dcatpfi-r2/ops/logs/isolation.log 2>&1 < /dev/null &
printf '%s\n' "$!" > /opt/dcatpfi-r2/ops/isolation.pid
date -Is > /opt/dcatpfi-r2/ops/isolation-started.txt
date -Is -d '+2 hours' > /opt/dcatpfi-r2/ops/isolation-until.txt
cat /opt/dcatpfi-r2/ops/isolation-until.txt
