#!/bin/bash
set -euo pipefail
cat > /opt/dcatpfi-r2/ops/vllm-start.sh <<'SH'
set -eu
unset PYTHONPATH
source /usr/local/Ascend/cann/set_env.sh
unset ASCEND_RT_VISIBLE_DEVICES
export PYTHONPATH=/opt/dcat-r2:${PYTHONPATH:-}
export DCAT_DEPLOYMENT_POLICY=/startup-policy.json
export DCAT_DEPLOYMENT_POLICY_SHA256="$(sha256sum /startup-policy.json | cut -d ' ' -f 1)"
export DCAT_V2_KV_PAGE_PROBE=1 DCAT_V2_KV_PRODUCT=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 OMP_NUM_THREADS=4
export TASK_QUEUE_ENABLE=0 VLLM_SERVER_DEV_MODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec vllm serve /model --served-model-name acceptance --host 127.0.0.1 --port 18947 \
 --dtype bfloat16 --quantization ascend --tensor-parallel-size 2 \
 --distributed-executor-backend mp --enforce-eager --no-enable-prefix-caching \
 --no-async-scheduling --enable-chunked-prefill --max-model-len 8192 \
 --max-num-batched-tokens 8192 --max-num-seqs 1 --block-size 128 \
 --gpu-memory-utilization 0.8 --seed 42 --trust-remote-code \
 --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension \
 --limit-mm-per-prompt '{"image":0,"video":0}'
SH
sha256sum /opt/dcatpfi-r2/ops/vllm-start.sh
docker exec -d dcat-r2-manual-text-20261204-01 bash -c 'exec bash /manual/vllm-start.sh > /service-logs/vllm.log 2>&1'
