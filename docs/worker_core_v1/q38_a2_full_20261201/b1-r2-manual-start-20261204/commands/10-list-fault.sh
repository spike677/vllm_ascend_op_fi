#!/bin/bash
set -euo pipefail
export PATH=/opt/tool_0113_r2/dcat:/opt/dcatpfi-r2/venv/bin:$PATH
unset PYTHONPATH DCAT_L3 DCAT_SOCKET DCAT_SESSION DEMONCAT_RUNTIME_DIR
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8
dcat "list fault"
