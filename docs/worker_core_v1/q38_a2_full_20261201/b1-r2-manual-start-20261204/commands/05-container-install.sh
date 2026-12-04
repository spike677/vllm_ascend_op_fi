#!/bin/bash
set -euo pipefail
docker exec dcat-r2-manual-text-20261204-01 bash -c 'set -eu
unset PYTHONPATH
source /usr/local/Ascend/cann/set_env.sh
python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-r2 /release/wheels/*.whl /release/optional/*.whl
sha256sum /usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libascendcl.so /usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libruntime.so'
