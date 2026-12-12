#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -m) == aarch64 && $# == 1 && $1 == /* ]] || exit 2
root=$(pwd -P)
evidence=$1
mkdir "$evidence"
sha256sum --strict -c SHA256SUMS > "$evidence/verified.txt"
export PYTHONDONTWRITEBYTECODE=1 VLLM_USE_V2_MODEL_RUNNER=0
export DCAT_IMAGE_DIGEST=sha256:77aea90962507771cfaf5304c926ee3f3539907eb59d37edb560177e7e7b4033
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
python -m pip install --no-index --no-deps --no-compile "$root"/base/*.whl
python -m pip install --no-index --no-deps --no-compile "$root"/candidate/*.whl
python -P "$root"/check-installed.py "$evidence"
python -B "$root"/test_control_v4.py
python -B "$root"/test_trial_v4.py
