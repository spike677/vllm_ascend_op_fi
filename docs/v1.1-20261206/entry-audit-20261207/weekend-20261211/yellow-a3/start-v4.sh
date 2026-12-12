#!/usr/bin/env bash
set -euo pipefail
mode=${1:-plain}
[[ $# -le 2 && ( $mode == plain || $mode == tools ) && ( $# -lt 2 || $2 == --print ) ]] || exit 2
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_BUFFSIZE=1024 HCCL_OP_EXPANSION_MODE=AIV PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
unset DCAT_V11_CONTRACT_AUTHORITY DCAT_B3_AUTHORITY
export HCCL_SOCKET_IFNAME=enp196s0f0 OMP_NUM_THREADS=10 OMP_PROC_BIND=false TASK_QUEUE_ENABLE=1
export VLLM_SERVER_DEV_MODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
model=/AIdata/JW/Eco-Tech/DeepSeek-V4-Flash-0731-w8a8
port=19350
args=(--model "$model" --served-model-name acceptance --host 127.0.0.1 --port "$port"
      --dtype bfloat16 --quantization ascend --trust-remote-code
      --tensor-parallel-size 8 --pipeline-parallel-size 1 --data-parallel-size 1
      --distributed-executor-backend mp --enable-expert-parallel --enforce-eager
      --no-enable-prefix-caching --no-async-scheduling --enable-chunked-prefill
      --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 1
      --gpu-memory-utilization 0.9 --seed 42)
cmd=(python -P -m vllm.entrypoints.openai.api_server)
if [[ $mode == tools ]]; then
  export DCAT_B3_AUTHORITY=dedicated-candidate DCAT_B3_MODE=daily DCAT_B3_PORT=$port
  cmd=(python -P -m dcatpfi_tools.b3_serve)
  args+=(--worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.b3_extension.B3Extension)
fi
if [[ ${2:-} == --print ]]; then printf '%s\0' "${cmd[@]}" "${args[@]}"; exit 0; fi
[[ -r "$model/config.json" ]] || { echo "No model config under $model" >&2; exit 1; }
exec "${cmd[@]}" "${args[@]}"
