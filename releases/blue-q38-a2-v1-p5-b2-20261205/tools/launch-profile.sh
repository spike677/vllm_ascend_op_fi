#!/bin/bash
# Manual container-side launch after owner approval; never installs a permit.
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: launch-profile.sh <profile>' >&2; exit 2; }
PROFILE=$1
SEQS=1
MM=0
case "$PROFILE" in
  text_1024_tokens4|text_8192_tokens4) ;;
  text_1024_batch8_tokens4) SEQS=8 ;;
  vision_deterministic_64_tokens4) MM=1 ;;
  text_1024_tokens16) ;;
  *) echo "UNKNOWN_PROFILE:$PROFILE" >&2; exit 4 ;;
esac
test -r /startup-policy.json
test -d /opt/dcat-b2
export PYTHONPATH=/opt/dcat-b2
export DCAT_DEPLOYMENT_POLICY=/startup-policy.json
export DCAT_DEPLOYMENT_POLICY_SHA256
DCAT_DEPLOYMENT_POLICY_SHA256=$(sha256sum /startup-policy.json | cut -d' ' -f1)
export DCAT_V2_KV_PAGE_PROBE=1 DCAT_V2_KV_PRODUCT=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_SERVER_DEV_MODE=1
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 OMP_NUM_THREADS=4 TASK_QUEUE_ENABLE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ $PROFILE == text_1024_tokens16 ]]; then
  python - <<'PY'
import hashlib,json
from pathlib import Path
d=json.loads(Path('/release/registration/formal-registry.json').read_bytes())
for role,name in [('hccl_quant','libblue_hccl_quant.so'),('hccl_observe','libhccl_observe.so')]:
    if hashlib.sha256((Path('/release/native')/name).read_bytes()).hexdigest()!=d['native_sha256'][role]:
        raise SystemExit('NATIVE_SHA_MISMATCH:'+role)
PY
  export BLUE_NATIVE_LIBRARY=/release/native/libblue_hccl_quant.so
  export BLUE_NATIVE_SHA256
  BLUE_NATIVE_SHA256=$(sha256sum "$BLUE_NATIVE_LIBRARY" | cut -d' ' -f1)
  export LD_PRELOAD=/release/native/libhccl_observe.so:/release/native/libblue_hccl_quant.so
fi
ARGS=(vllm serve /model --served-model-name acceptance --host 127.0.0.1 --port 18947
  --dtype bfloat16 --quantization ascend --tensor-parallel-size 2 --distributed-executor-backend mp
  --enforce-eager --no-enable-prefix-caching --no-async-scheduling --enable-chunked-prefill
  --max-num-batched-tokens 8192 --max-model-len 8192 --max-num-seqs "$SEQS"
  --block-size 128 --gpu-memory-utilization 0.8 --seed 42 --trust-remote-code
  --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension
  --limit-mm-per-prompt "{\"image\":$MM,\"video\":0}")
if [[ $MM == 1 ]]; then
  ARGS+=(--mm-processor-cache-gb 0 --mm-encoder-tp-mode weights
    --mm-processor-kwargs '{"min_pixels":4096,"max_pixels":16384}')
fi
exec "${ARGS[@]}"
