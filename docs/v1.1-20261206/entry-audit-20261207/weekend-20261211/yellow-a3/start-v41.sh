#!/usr/bin/env bash
set -euo pipefail
mode=${1:-plain}
[[ $# -le 2 && ( $mode == plain || $mode == tools ) && ( $# -lt 2 || $2 == --print ) ]] || exit 2
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_BUFFSIZE=1024 HCCL_OP_EXPANSION_MODE=AIV PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
unset DCAT_V11_CONTRACT_AUTHORITY DCAT_B3_AUTHORITY
model=/AIdata/JW/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8
port=8020
args=(--model "$model" --served-model-name dsv41-w4a8-1017 --host 127.0.0.1 --port "$port"
      --tensor-parallel-size 8 --data-parallel-size 1 --data-parallel-size-local 1
      --enable-expert-parallel --enforce-eager --no-enable-prefix-caching --no-async-scheduling
      --max-model-len 32768 --max-num-seqs 16 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.9
      --block-size 128 --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41
      --tool-call-parser deepseek_v41 --enable-auto-tool-choice --safetensors-load-strategy lazy
      --quantization ascend --engram-config '{"cpu_offload":true,"dp_shared_memory":false}'
      --additional-config '{"enable_cpu_binding":true,"enable_shared_expert_dp":true}')
cmd=(python -P -m vllm.entrypoints.openai.api_server)
if [[ $mode == tools ]]; then
  export DCAT_B3_AUTHORITY=dedicated-candidate DCAT_B3_MODE=daily DCAT_B3_PORT=$port
  cmd=(python -P -m dcatpfi_tools.b3_serve)
  args+=(--worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.b3_extension.B3Extension)
fi
if [[ ${2:-} == --print ]]; then printf '%s\0' "${cmd[@]}" "${args[@]}"; exit 0; fi
[[ -r "$model/config.json" ]] || { echo "No model config under $model" >&2; exit 1; }
exec "${cmd[@]}" "${args[@]}"
