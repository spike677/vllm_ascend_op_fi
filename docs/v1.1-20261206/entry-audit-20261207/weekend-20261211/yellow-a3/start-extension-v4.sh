#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd -P)
[[ $# == 1 && $1 == /* ]] || exit 2
out=$1
python -P check-stage.py "$out/plain"
bash install-v4.sh "$out/extension"
export DCAT_IMAGE_DIGEST=sha256:77aea90962507771cfaf5304c926ee3f3539907eb59d37edb560177e7e7b4033
export DCAT_B3_VALIDATION_CONFIG=$root/validation.json
export DCAT_B3_VALIDATION_SHA256=$(sha256sum "$DCAT_B3_VALIDATION_CONFIG" | cut -d' ' -f1)
export DCAT_ENVIRONMENT_IDENTITY=$out/extension/installed-identity.json
export PYTHONDONTWRITEBYTECODE=1 VLLM_USE_V2_MODEL_RUNNER=0
python -P candidate/rc1_identity.py "$root/candidate" /AIdata/JW/Eco-Tech/DeepSeek-V4-Flash-0731-w8a8 "$DCAT_ENVIRONMENT_IDENTITY"
export DCAT_ENVIRONMENT_IDENTITY_SHA256=$(sha256sum "$DCAT_ENVIRONMENT_IDENTITY" | cut -d' ' -f1)
export DCAT_MODEL_ARTIFACT_MANIFEST_SHA256=$(python -P -c 'import os,json; print(json.load(open(os.environ["DCAT_ENVIRONMENT_IDENTITY"]))["model_artifact_manifest_sha256"])')
exec bash start-v4.sh tools
