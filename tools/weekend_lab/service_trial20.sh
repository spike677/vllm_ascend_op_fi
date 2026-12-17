#!/usr/bin/env bash
set -euo pipefail
cd /trial
sha256sum --quiet -c SHA256SUMS
unset DCAT_SERVICE_TRIAL_FILE LD_PRELOAD ASCEND_RT_VISIBLE_DEVICES VLLM_BATCH_INVARIANT VLLM_SERVER_DEV_MODE
export OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=127.0.0.1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 GLOO_SOCKET_IFNAME=lo
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:"$LD_LIBRARY_PATH"
unset DCAT_SERVICE_MEASURE DCAT_SERVICE_INDEX_TRACE DCAT_SERVICE_PROJECTION_SURVEY DCAT_B3_URL
# Retain the CANN runtime from the image. Never add the repository or the driver.
export PYTHONPATH="${PYTHONPATH%:}"
IFS=: read -ra paths <<< "$PYTHONPATH"
for path in "${paths[@]}"; do
  [[ "$path" == /usr/local/Ascend/* && "$path" != *..* ]] || exit 3
done
export DCAT_SERVICE_ENABLED=1 DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
mkdir -m 700 /tmp/dcatpfi
if [[ "$3" != plain && "$3" != multi-plain && -n "${VLLM_PLUGINS:-}" && ",$VLLM_PLUGINS," != *,dcatpfi_service,* ]]; then
  export VLLM_PLUGINS="$VLLM_PLUGINS,dcatpfi_service"
fi
case "$2" in
  q4) port=19729; export DCAT_SERVICE_PROFILE=q4-tp2 ;;
  v41) port=19731; export DCAT_SERVICE_PROFILE=v41-tp2-ep2 VLLM_USE_V2_MODEL_RUNNER=0 ;;
  *) exit 2 ;;
esac
export DCAT_TEST_URL=http://127.0.0.1:$port DCAT_B3_OPERATIONS=/evidence/ops
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
cd /tmp
case "$3" in
  plain|multi-plain) unset DCAT_SERVICE_ENABLED DCAT_SERVICE_SOCKET ;;
  roles|roles-measure|roles-long|roles-long-measure|roles-load|roles-long-load|sweep|admission|admission-load|load|multi|multi-measure|multi-load) python -P -B -m pip install --no-index --no-deps --no-compile /trial/*.whl ;;
  *) exit 2 ;;
esac
case "$1" in
  --imports) test ! -e /dev/davinci_manager ;;
  --offline) test -f /model/config.json && test -e /dev/davinci2 && test -e /dev/davinci5 ;;
  *) exit 2 ;;
esac
if [[ "$3" == roles || "$3" == roles-load || "$3" == roles-long-load || "$3" == roles-measure || "$3" == roles-long || "$3" == roles-long-measure || "$3" == admission || "$3" == admission-load || "$3" == multi || "$3" == multi-measure || "$3" == multi-load ]]; then export DCAT_SERVICE_TRIAL_FILE=/tmp/dcatpfi/projection-trial.json; fi
if [[ "$3" == multi-measure || "$3" == roles-measure || "$3" == roles-long-measure ]]; then export DCAT_SERVICE_MEASURE=isolated; fi
if [[ -f /trial/health_pair65.py ]]; then
  [[ "$2" == v41 && "$3" == multi-plain ]] || exit 2
  timeout -k 20s 150s python -P -B /trial/health_pair65.py "$1"
fi
if [[ -f /trial/attention_survey.py ]]; then
  [[ ! -f /trial/index-protocol.json && ! -f /trial/projection_survey.py ]] || exit 2
  [[ "$2:$3" == q4:roles-measure || "$2:$3" == v41:roles-long-measure ]] || exit 2
  export DCAT_SERVICE_PROJECTION_SURVEY=attention
fi
if [[ -f /trial/projection_survey.py ]]; then
  [[ "$3" == roles-measure && ! -f /trial/index-protocol.json ]] || exit 2
  export DCAT_SERVICE_PROJECTION_SURVEY=isolated
fi
if [[ -f /trial/index-protocol.json ]]; then
  [[ "$2" == v41 && "$3" == multi-measure ]] || exit 2
  export DCAT_SERVICE_INDEX_TRACE=isolated
fi
if [[ "$1" == --imports ]]; then
  if [[ "$3" != plain && "$3" != multi-plain ]]; then python -B /trial/test_service_native20.py; fi
  exec timeout -k 45s 3350s python -B /trial/service_probe20.py --imports
fi
exec timeout -k 45s 3350s python -B /trial/service_window_controller.py
