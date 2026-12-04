# vision_deterministic_64_tokens4 完整启动命令

先完成上一级接入说明的安装、可信策略和容器挂载。只运行一个 profile，结束上一服务并确认审计归零后再切换。此命令不创建验收资格。

```sh
export PYTHONPATH=
source /usr/local/Ascend/cann/set_env.sh
unset ASCEND_RT_VISIBLE_DEVICES
export PYTHONPATH=/opt/dcat-r3:${PYTHONPATH:-}
export DCAT_DEPLOYMENT_POLICY=/startup-policy.json
export DCAT_DEPLOYMENT_POLICY_SHA256="$(sha256sum /startup-policy.json | cut -d ' ' -f 1)"
export DCAT_V2_KV_PAGE_PROBE=1 DCAT_V2_KV_PRODUCT=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 OMP_NUM_THREADS=4
export TASK_QUEUE_ENABLE=0 VLLM_SERVER_DEV_MODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
vllm serve /model --served-model-name acceptance --host 127.0.0.1 --port 18947 \
  --dtype bfloat16 --quantization ascend --tensor-parallel-size 2 \
  --distributed-executor-backend mp --enforce-eager --no-enable-prefix-caching \
  --no-async-scheduling --enable-chunked-prefill --max-model-len 8192 \
  --max-num-batched-tokens 8192 --max-num-seqs 1 --block-size 128 \
  --gpu-memory-utilization 0.8 --seed 42 --trust-remote-code \
  --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --mm-processor-cache-gb 0 --mm-encoder-tp-mode weights \
  --mm-processor-kwargs '{"min_pixels":4096,"max_pixels":16384}'
```

再按接入说明启动物理宿主 dcatpfi-host；配置的 profile 必须为 `vision_deterministic_64_tokens4`，mechanisms 必须取本 profile 的清单。宿主生成真实两 rank census 和 ready.json 后才能执行逐行命令。
