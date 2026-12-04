set -eu
unset PYTHONPATH
source /usr/local/Ascend/cann/set_env.sh
unset ASCEND_RT_VISIBLE_DEVICES
python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-r2 /release/wheels/*.whl
export PYTHONPATH=/opt/dcat-r2:${PYTHONPATH:-}
python -c 'import importlib.metadata,json; print('"'"'INSTALLED_SOFTWARE='"'"'+json.dumps({n:importlib.metadata.version(n) for n in ('"'"'vllm'"'"','"'"'vllm-ascend'"'"','"'"'torch'"'"','"'"'torch-npu'"'"','"'"'demoncatpfi'"'"','"'"'demoncat-worker-extension'"'"')}))'
exec vllm serve /model --served-model-name acceptance --host 127.0.0.1 --port 18947 --dtype bfloat16 --quantization ascend --tensor-parallel-size 2 --distributed-executor-backend mp --enforce-eager --no-enable-prefix-caching --no-async-scheduling --enable-chunked-prefill --max-num-batched-tokens 8192 --max-model-len 8192 --max-num-seqs 1 --block-size 128 --gpu-memory-utilization 0.8 --seed 42 --trust-remote-code --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension --limit-mm-per-prompt '{"image": 1, "video": 0}' --mm-processor-cache-gb 0 --mm-encoder-tp-mode weights --mm-processor-kwargs '{"min_pixels":4096,"max_pixels":16384}'
