#!/bin/bash
set -euo pipefail
KIT_PYTHON=/root/miniconda3/bin/python sh /opt/dcatpfi-r2/release/tools/host_setup.sh \
 --release /opt/dcatpfi-r2/release \
 --manifest-sha256 8597d087bd810bfa4392c87032e97dd22761c42cbf5c6cf962ce0cbc3a52df54 \
 --dcat-dir /opt/tool_0113_r2/dcat \
 --dcat-sha256 79bec9db4d1ee69df3631cef8ec897149c8146a71f2211cddaef5bf8c88ac8d0 \
 --venv /opt/dcatpfi-r2/venv --record /opt/dcatpfi-r2/install-record
