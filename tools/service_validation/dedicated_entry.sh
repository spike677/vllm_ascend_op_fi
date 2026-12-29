#!/usr/bin/env bash
set -euo pipefail
cd /trial
sha256sum --quiet -c SHA256SUMS
[[ ( "$2" == q4 || "$2" == v41 ) && "$3" == dedicated-visual && ! -e ep-observation ]]
case "$1" in
  --imports) test ! -e /dev/davinci_manager ;;
  --offline) test -f /model/config.json && test -e /dev/davinci2 && test -e /dev/davinci5 ;;
  *) exit 2 ;;
esac
unset DCAT_HEAD_DELIVERY_SAMPLE DCAT_MODEL_FILE DCAT_MODEL_SHA256 DCAT_QUANT_SAMPLE DCAT_DP_WEIGHT_LAYERS DCAT_TP_PROFILE DCAT_DEDICATED_TASK DCAT_DISCOVERY_TP DCAT_DISCOVERY_EP LD_PRELOAD ASCEND_RT_VISIBLE_DEVICES VLLM_BATCH_INVARIANT VLLM_SERVER_DEV_MODE
unset DCAT_SERVICE_ENABLED DCAT_SERVICE_TRIAL_FILE DCAT_SERVICE_SOCKET DCAT_B3_URL DCAT_CAPABILITY_DEPLOYMENT
unset DCAT_SERVICE_MEASURE DCAT_SERVICE_INDEX_TRACE DCAT_SERVICE_PROJECTION_SURVEY
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling,lora_filesystem_resolver,lora_hf_hub_resolver
export DCAT_SERVICE_PROFILE=q4 DCAT_DEDICATED_DP=isolated-q4-2x1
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
protocol="$(python -I -c "import json;print(json.load(open('/trial/profile.json')).get('protocol','visual'))")"
# Legacy image exercises and their no-grant control use the visual inventory.
if [[ "$2" == q4 && ( "$protocol" == visual || "$protocol" == paired-control ) ]]; then
  export DCAT_DEDICATED_TASK=visual
fi
if [[ "$protocol" == qsa-plain || "$protocol" == q4-grouped-plain || "$protocol" == q4-address-plain || "$protocol" == q4-dp-attention-plain ]]; then
  [[ "$2" == q4 ]]
  unset DCAT_SERVICE_PROFILE DCAT_DEDICATED_DP
  cd /tmp
  export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=22
  exec timeout -k 45s 3350s python -B /trial/qsa_plain.py "$1"
fi
if [[ "$protocol" == q4-ep-w13-snapshots || "$protocol" == q4-ep-inputs || "$protocol" == q4-ep-shared || "$protocol" == q4-ep-all || "$protocol" == q4-ep-previous || "$protocol" == q4-ep-routes || "$protocol" == q4-dp-text || "$protocol" == q4-dp-cache || "$protocol" == q4-dp-roles || "$protocol" == q4-dp-attention || "$protocol" == q4-dp-queries || "$protocol" == q4-ep-stack || "$protocol" == q4-combined || "$protocol" == q4-dp-scales || "$protocol" == q4-dp-persistent ]]; then
  if [[ "$protocol" == q4-dp-persistent ]]; then
    layers="$(python -I -c "import json;print(json.load(open('/trial/profile.json'))['weight_layers'])")"
    [[ "$layers" =~ ^[0-9]+(,[0-9]+)*$ ]]
    export DCAT_DP_WEIGHT_LAYERS="$layers"
  fi
  [[ "$2" == q4 ]]
  # The new fixture exercises the installed service default. The explicit
  # combined continuity exercise retains its single-name task.
  if [[ "$protocol" == q4-combined ]]; then
    exercise="$(python -I -c "import json;print(json.load(open('/trial/profile.json'))['exercise'])")"
    case "$exercise" in
      q4-saturation-continuity-v1) export DCAT_DEDICATED_TASK="$protocol" ;;
      q4-bound-visual-v1|q4-bound-attention-v1|q4-bound-roles-v1|q4-bound-tail-v1|q4-bound-routes-v1|q4-bound-cache-v1|q4-bound-text-v1|q4-bound-quant-v2|q4-bound-scale-edge-v1|q4-bound-cycles-v1)
        [[ -z "${DCAT_DEDICATED_TASK+x}" ]]
        if [[ -e model.sha256 || -e q4.model.json ]]; then
          read -r DCAT_MODEL_SHA256 < model.sha256
          [[ "$DCAT_MODEL_SHA256" =~ ^[0-9a-f]{64}$ && -f q4.model.json ]]
          export DCAT_MODEL_SHA256 DCAT_MODEL_FILE=/trial/q4.model.json
        fi ;;
      *) exit 2 ;;
    esac
  else
    export DCAT_DEDICATED_TASK="$protocol"
  fi
fi
if [[ "$protocol" == q4-tp-head || "$protocol" == kv-address || "$protocol" == tp-sum || "$protocol" == projection-reload || "$protocol" == qsa-snapshots || "$protocol" == qsa-production || "$protocol" == qsa-readers || "$protocol" == qsa-boundary || "$protocol" == q4-w13-snapshots || "$protocol" == q4-grouped-scale || "$protocol" == q4-grouped-activation || "$protocol" == q4-grouped-reference ]]; then
  [[ "$protocol" == kv-address || "$protocol" == tp-sum || "$2" == q4 ]]
  export DCAT_DEDICATED_TASK="$protocol" DCAT_SERVICE_PROFILE=q4-tp2 DCAT_DEDICATED_DP=isolated-q4-1x2
fi
if [[ "$protocol" == v41-queries || "$protocol" == v41-batched-queries || "$protocol" == v41-batched-shared || "$protocol" == v41-snapshots || "$protocol" == v41-shared-reference || "$protocol" == v41-shared-snapshots || "$protocol" == v41-shared-inputs || "$protocol" == v41-ep-inputs || "$protocol" == v41-batched-routed ]]; then
  [[ "$2" == v41 ]]
  export DCAT_DEDICATED_TASK="$protocol"
fi
if [[ "$2" == v41 ]]; then
  export DCAT_SERVICE_PROFILE=v41-tp2-ep2 VLLM_USE_V2_MODEL_RUNNER=0 DCAT_DEDICATED_DP=isolated-v41-1x2
fi
cd /tmp
python -P -B -m pip install --no-index --no-deps --no-compile /trial/*.whl
if [[ "$protocol" == qsa-readers && -f /trial/dcat_qsa_observer.py ]]; then
  target="$(python -I -c "import sysconfig;print(sysconfig.get_path('purelib'))")/dcat_qsa_observer.py"
  test ! -e "$target"
  install -m 0444 /trial/dcat_qsa_observer.py "$target"
fi
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=22
exec timeout -k 45s 3350s python -B /trial/dedicated_trial.py "$1"
