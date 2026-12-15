#!/usr/bin/env bash
set -euo pipefail
cd /trial
sha256sum --quiet -c SHA256SUMS
unset LD_PRELOAD ASCEND_RT_VISIBLE_DEVICES VLLM_BATCH_INVARIANT VLLM_SERVER_DEV_MODE
export OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_HOST_IP=127.0.0.1 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 GLOO_SOCKET_IFNAME=lo
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:"$LD_LIBRARY_PATH"
cd /tmp
python -P -B -m pip install --no-index --no-deps --no-compile /trial/*.whl
case "$1" in
  --imports) test ! -e /dev/davinci_manager ;;
  --offline|--followup) test -f /model/config.json && test -e /dev/davinci2 && test -e /dev/davinci5
             export DCAT_D032_ISOLATED=offline-tp2 ;;
  *) exit 2 ;;
esac
exec timeout -k 15s 1600s python -P -B -m dcatpfi_trial19 "$1"
