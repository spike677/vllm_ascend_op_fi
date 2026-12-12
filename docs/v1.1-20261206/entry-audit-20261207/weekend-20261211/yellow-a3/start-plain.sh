#!/usr/bin/env bash
# Run only in a dedicated A3 test container, with all 16 logical devices and host IPC.
set -euo pipefail
family=${1:-v41}
: "${MODEL_PATH:?Set MODEL_PATH to the mounted quantized checkpoint}"
test -r "$MODEL_PATH/config.json" || { echo "Missing checkpoint config" >&2; exit 2; }
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True HCCL_BUFFSIZE=1024 HCCL_OP_EXPANSION_MODE=AIV
args=(serve "$MODEL_PATH" --host "${BIND_HOST:-127.0.0.1}" --enforce-eager --no-async-scheduling
      --data-parallel-size 4 --tensor-parallel-size 4 --enable-expert-parallel
      --gpu-memory-utilization 0.9 --quantization ascend --enable-auto-tool-choice)
case "$family" in
 v41)
    export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENGINE_READY_TIMEOUT_S=36000
    parser=deepseek_v41
    args+=(--port "${PORT:-8900}" --served-model-name dsv41 --max-model-len 150000
           --max-num-batched-tokens 8192 --max-num-seqs 32 --block-size 128
           --safetensors-load-strategy lazy --no-swa-bounded-replay
           --engram-config '{"dp_shared_memory":true,"cpu_offload":true}'
           --additional-config '{"enable_shared_expert_dp":true,"enable_fused_mc2":1,"enable_flashcomm1":false,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_static_kernel":false,"enable_npugraph_ex":false}}')
    ;;
 v4)
    export OMP_PROC_BIND=false OMP_NUM_THREADS=10 TASK_QUEUE_ENABLE=1
    parser=deepseek_v4
    args+=(--port "${PORT:-8000}" --served-model-name dsv4 --max-model-len 1048576
           --max-num-batched-tokens 10240 --max-num-seqs 64 --block-size 32
           --attention_config.indexer_kv_dtype int8
           --model-loader-extra-config '{"num_threads":128,"enable_multithread_load":true}'
           --additional-config '{"enable_dsa_cp":true,"multistream_overlap_shared_expert":true,"enable_cpu_binding":true,"ascend_compilation_config":{"enable_static_kernel":false,"enable_npugraph_ex":false}}')
    ;;
 *) echo "Expected v41 or v4" >&2; exit 2 ;;
esac
args+=(--tokenizer-mode "$parser" --reasoning-parser "$parser" --tool-call-parser "$parser")
if [[ ${2:-} == --print ]]; then printf '%s\0' "${args[@]}"; exit 0; fi
if [[ ${DEDICATED_TEST:-} != 1 ]]; then echo "Dedicated test instance required" >&2; exit 2; fi
for ((i=0;i<16;i++)); do test -c "/dev/davinci$i" || { echo "Missing logical device $i" >&2; exit 2; }; done
exec vllm "${args[@]}"
