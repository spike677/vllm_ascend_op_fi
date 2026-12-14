#!/usr/bin/env bash
set -euo pipefail
test -f /evidence/qkv-site.json
test ! -e /evidence/installed-identity.json
cd /kit
sha256sum --quiet -c SHA256SUMS
unset LD_PRELOAD ASCEND_RT_VISIBLE_DEVICES VLLM_BATCH_INVARIANT DCAT_V11_CONTRACT_AUTHORITY
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HOST_IP=127.0.0.1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 GLOO_SOCKET_IFNAME=lo
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_SERVER_DEV_MODE=1 VLLM_USE_V2_MODEL_RUNNER=1 DCAT_POSITION_ADMIN=qkv17
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
cd /tmp
python -m pip install --no-index --no-deps --no-compile /kit/wheels/demoncat*.whl
python -m pip install --no-index --no-deps --no-compile /kit/wheels/dcatpfi*.whl
python -P /kit/candidate/rc1_identity.py /kit/candidate /model /evidence/installed-identity.json
export DCAT_ENVIRONMENT_IDENTITY=/evidence/installed-identity.json
DCAT_ENVIRONMENT_IDENTITY_SHA256=$(sha256sum "$DCAT_ENVIRONMENT_IDENTITY" | cut -d' ' -f1)
export DCAT_ENVIRONMENT_IDENTITY_SHA256
export PYTHONPATH=/evidence:${PYTHONPATH:-}
export DCAT_QWEN4_STATE_TRIAL=single-request-v1
exec python -P /kit/q4_start17.py
