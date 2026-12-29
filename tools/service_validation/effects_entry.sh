#!/usr/bin/env bash
set -euo pipefail
cd /trial
sha256sum --quiet -c SHA256SUMS
case "$1" in
  --imports) test ! -e /dev/davinci_manager ;;
  --offline) test -e /dev/davinci2 && test -e /dev/davinci5 ;;
  *) exit 2 ;;
esac
test -f /model/config.json
test "$(ls /sys/class/net)" = lo
unset LD_PRELOAD ASCEND_RT_VISIBLE_DEVICES VLLM_BATCH_INVARIANT
if env | grep -q '^DCAT_'; then exit 3; fi
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling,lora_filesystem_resolver,lora_hf_hub_resolver
export VLLM_SERVER_DEV_MODE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4
export VLLM_HOST_IP=127.0.0.1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 GLOO_SOCKET_IFNAME=lo
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:"$LD_LIBRARY_PATH"
export PYTHONPATH="${PYTHONPATH%:}"
IFS=: read -ra paths <<< "$PYTHONPATH"
for path in "${paths[@]}"; do
  [[ "$path" == /usr/local/Ascend/* && "$path" != *..* ]] || exit 4
done
if python -I -B -c 'import json;raise SystemExit(json.load(open("/trial/manifest.json"))["scope"]!=["effect.nan"])'; then
  # The optional diagnostic and the native statistics trial run separately.
  export VLLM_COMPUTE_NANS_IN_LOGITS="$(python -I -B -c 'import json; print(int(json.load(open("/trial/manifest.json")).get("native_nan",True)))')"
fi
cd /tmp
python -P -B -m pip install --no-index --no-deps --no-compile /trial/*.whl
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=22
exec timeout -k 45s 3200s python -B /trial/effects_trial.py "$1"
