#!/bin/bash
set -euo pipefail
/opt/dcatpfi-r2/venv/bin/python /opt/dcatpfi-r2/release/tools/prepare_deployment.py \
 --release /opt/dcatpfi-r2/release --output /opt/dcatpfi-r2/config/text \
 --profile text_1024_tokens4 --cards 2,5 --source BLUE_COMBINATION --port 18947
sha256sum /opt/dcatpfi-r2/config/text/startup-policy.json /opt/dcatpfi-r2/config/text/host-config.json
