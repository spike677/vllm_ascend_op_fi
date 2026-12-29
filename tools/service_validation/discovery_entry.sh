#!/usr/bin/env bash
set -euo pipefail
cd /trial
sha256sum --quiet -c SHA256SUMS
[[ "$3" == image-discovery && ( "$2" == q4 || "$2" == v41 ) ]]
[[ ! -e service_trial20.sh && ! -e service_executor20.py ]]
case "$1" in
  --imports) test ! -e /dev/davinci_manager ;;
  --offline) test -f /model/config.json && test -e /dev/davinci2 && test -e /dev/davinci5 ;;
  *) exit 2 ;;
esac
unset DCAT_DISCOVERY_EP DCAT_DISCOVERY_TP LD_PRELOAD ASCEND_RT_VISIBLE_DEVICES VLLM_BATCH_INVARIANT VLLM_SERVER_DEV_MODE
unset DCAT_SERVICE_ENABLED DCAT_SERVICE_TRIAL_FILE DCAT_SERVICE_SOCKET DCAT_B3_URL
unset DCAT_SERVICE_MEASURE DCAT_SERVICE_INDEX_TRACE DCAT_SERVICE_PROJECTION_SURVEY
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling,lora_filesystem_resolver,lora_hf_hub_resolver
export DCAT_SERVICE_PROFILE=q4-tp2 DCAT_DISCOVERY_DIR=/evidence DCAT_DISCOVERY_SCOPE=image DCAT_DISCOVERY_FINAL=before_stop
export OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=127.0.0.1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 GLOO_SOCKET_IFNAME=lo
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:"$LD_LIBRARY_PATH"
export PYTHONPATH="${PYTHONPATH%:}"
IFS=: read -ra paths <<< "$PYTHONPATH"
for path in "${paths[@]}"; do
  [[ "$path" == /usr/local/Ascend/* && "$path" != *..* ]] || exit 3
done
if [[ "$2" == v41 ]]; then
  export DCAT_SERVICE_PROFILE=v41-tp2-ep2 VLLM_USE_V2_MODEL_RUNNER=0
fi
cd /tmp
python -P -B -m pip install --no-index --no-deps --no-compile /trial/*.whl
if [[ -f /trial/tp-observation ]]; then
  [[ ! -e /trial/replica_cold.py && ! -e /trial/ep-scales && ! -e /trial/ep-codes && ! -e /trial/ep-observation && "$(cat /trial/tp-observation)" == tp2-attention-sum ]]
  export DCAT_DISCOVERY_TP=tp2-attention-sum
fi
if [[ -f /trial/replica_cold.py ]]; then
  [[ "$2" == q4 && -f /trial/images.json ]]
  export DCAT_SERVICE_PROFILE=q4 DCAT_DISCOVERY_SCOPE=catalogue
  if [[ -f /trial/ep-codes ]]; then
    [[ ! -e /trial/ep-observation && ! -e /trial/ep-scales && "$(cat /trial/ep-codes)" == q4-ep-code-preflight ]]
    export DCAT_DISCOVERY_EP=q4-ep-code-preflight
  elif [[ -f /trial/ep-scales ]]; then
    [[ ! -e /trial/ep-observation && "$(cat /trial/ep-scales)" == q4-ep-scale-preflight ]]
    export DCAT_DISCOVERY_EP=q4-ep-scale-preflight
  elif [[ -f /trial/ep-observation ]]; then
    [[ "$(cat /trial/ep-observation)" == q4-dp2-tp1-ep2 ]]
    export DCAT_DISCOVERY_EP=q4-dp2-tp1-ep2
  fi
  exec timeout -k 45s 3350s python -B /trial/replica_cold.py "$1"
fi
exec timeout -k 45s 3350s python -B /trial/visual_discovery.py "$1"
