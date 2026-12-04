# r3 手动启动与截图

本说明沿用 r2 已验证挂载、模型和启动参数；r3 实机四项使用同版本安装包的验收窗口。下列手动步骤在发布前做语法和无设备安装核对，不冒称已经逐块启动截图服务。卡 2/5，单窗口最多 2 小时；不影响黄区继续 r2。

先从本次交接索引取得并导出 `R3_ARCHIVE`（本机 ZIP 绝对路径）、`R3_ZIP_SHA256`、`R3_MANIFEST_SHA256`。期望 SHA 必须来自已校验索引，不能以本地待验文件自行生成。目录已存在时停止并保留，不覆盖旧截图文件。以下蓝区模拟 dcat 与黄区 ELF 不同；黄区须保留原 ELF，按实际 SHA 运行 host_setup。

CANN 两个库是同镜像原字节，只读挂回原路径；overlay 挂载身份差异不改变库字节或注入行为。模型只读。切 profile 先完成 clean、两 rank 审计和旧服务退出，确认新 API PID/健康端口。服务原始输出在 ops/logs/vllm.log，宿主状态事件在 evidence/text-current/vllm-host.log。

## 00-stage-release

```sh
test ! -e /opt/dcatpfi-r3
test ! -e /opt/tool_0113_r3/dcat
test ! -e /run/dcatpfi/current/index.json
/root/miniconda3/bin/python -S - <<'PY'
import hashlib,json,pathlib,shutil,zipfile,os
assert shutil.disk_usage('/home').free >= 15*1024**3
root=pathlib.Path('/opt/dcatpfi-r3');root.mkdir(mode=0o700)
archive=pathlib.Path(os.environ['R3_ARCHIVE'])
assert hashlib.sha256(archive.read_bytes()).hexdigest()==os.environ['R3_ZIP_SHA256']
shutil.copyfile(archive,root/'r3.zip')
r=root/'release';r.mkdir()
with zipfile.ZipFile(archive) as z:
 for n in z.namelist():assert (r/n).resolve().is_relative_to(r)
 z.extractall(r)
assert hashlib.sha256((r/'manifest.json').read_bytes()).hexdigest()==os.environ['R3_MANIFEST_SHA256']
m=json.loads((r/'manifest.json').read_bytes())
for f in m['files']:assert hashlib.sha256((r/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
for p in ('ops','ops/logs','evidence','row6-evidence'): (root/p).mkdir(mode=0o700)
e=pathlib.Path('/opt/tool_0113_r3/dcat');e.mkdir(parents=True)
shutil.copy2(r/'host-entry/dcat',e/'dcat');(e/'dcat').chmod(0o755)
(e/'cfe.cnf').write_bytes(b'')
print(json.dumps({'verified_files':len(m['files']),'source_commit':m['source_commit'],'release':str(r),'home_free_gib':shutil.disk_usage('/home').free/1024**3}))
PY
```

## 01-host-setup

```sh
KIT_PYTHON=/root/miniconda3/bin/python sh /opt/dcatpfi-r3/release/tools/host_setup.sh \
 --release /opt/dcatpfi-r3/release \
 --manifest-sha256 "$R3_MANIFEST_SHA256" \
 --dcat-dir /opt/tool_0113_r3/dcat \
 --dcat-sha256 2f7bf73cc78329db46b79976e4be3fda281c0681398aedb9dcd009f2052a700d \
 --venv /opt/dcatpfi-r3/venv --record /opt/dcatpfi-r3/install-record
```

## 02-prepare-deployment

```sh
/opt/dcatpfi-r3/venv/bin/python /opt/dcatpfi-r3/release/tools/prepare_deployment.py \
 --release /opt/dcatpfi-r3/release --output /opt/dcatpfi-r3/config/text \
 --profile text_1024_tokens4 --cards 2,5 --source BLUE_COMBINATION --port 18947
sha256sum /opt/dcatpfi-r3/config/text/startup-policy.json /opt/dcatpfi-r3/config/text/host-config.json
```

## 03-bounded-isolation

```sh
cp /opt/dcatpfi-r3/release/tools/exclusive_window.py /opt/dcatpfi-r3/ops/exclusive_window.py
echo 'e91dead838c53dfe0799e438e29be074e6480835d027ba5d885f58faf7b7b964  /opt/dcatpfi-r3/ops/exclusive_window.py' | sha256sum --check
nohup /root/miniconda3/bin/python -S /opt/dcatpfi-r3/ops/exclusive_window.py /opt/dcatpfi-r3/ops 7200 > /opt/dcatpfi-r3/ops/logs/isolation.log 2>&1 < /dev/null &
printf '%s\n' "$!" > /opt/dcatpfi-r3/ops/isolation.pid
date -Is > /opt/dcatpfi-r3/ops/isolation-started.txt
date -Is -d '+2 hours' > /opt/dcatpfi-r3/ops/isolation-until.txt
cat /opt/dcatpfi-r3/ops/isolation-until.txt
```

## 04-docker-run

```sh
echo '123d67c313f743e5d6f2e856f40c24d5edac376975cf0a7a1019e079b4171480  /home/dcat-q38-full-20261201/manual-mapped-runtime/libascendcl.so
7bc2b610dff552df2f114c95701156b4aba43ffcba24e06e3c249e1cf57bbc21  /home/dcat-q38-full-20261201/manual-mapped-runtime/libruntime.so' | sha256sum --check
docker run -d --runtime runc --name dcat-r3-manual-text-current \
 --label dcat.task=q38-full --network host --cpus 12 --memory 64g --shm-size 4g \
 --device /dev/davinci2 --device /dev/davinci5 --device /dev/davinci_manager \
 --device /dev/devmm_svm --device /dev/hisi_hdc \
 -v /opt/dcatpfi-r3/config/text/startup-policy.json:/startup-policy.json:ro \
 -v /opt/dcatpfi-r3/release:/release:ro \
 -v /home/models/Eco-Tech/Qwen3.8-27B-w8a8:/model:ro \
 -v /opt/dcatpfi-r3/ops:/manual:ro \
 -v /opt/dcatpfi-r3/ops/logs:/service-logs:rw \
 -v /opt/dcatpfi-r3/row6-evidence:/row6-evidence:rw \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
 -v /usr/local/dcmi:/usr/local/dcmi:ro \
 -v /dev/null:/etc/ld.so.preload:ro \
 -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
 -v /home/dcat-q38-full-20261201/manual-mapped-runtime/libascendcl.so:/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libascendcl.so:ro \
 -v /home/dcat-q38-full-20261201/manual-mapped-runtime/libruntime.so:/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libruntime.so:ro \
 -e PYTHONDONTWRITEBYTECODE=1 --entrypoint bash \
 sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702 \
 -c 'exec sleep infinity'
docker inspect dcat-r3-manual-text-current > /opt/dcatpfi-r3/ops/docker-inspect.json
```

## 05-container-install

```sh
docker exec dcat-r3-manual-text-current bash -c 'set -eu
export PYTHONPATH=
source /usr/local/Ascend/cann/set_env.sh
python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-r3 /release/wheels/*.whl /release/optional/*.whl
sha256sum /usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libascendcl.so /usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libruntime.so'
```

## 06-vllm-serve

```sh
cat > /opt/dcatpfi-r3/ops/vllm-start.sh <<'SH'
set -eu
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
exec vllm serve /model --served-model-name acceptance --host 127.0.0.1 --port 18947 \
 --dtype bfloat16 --quantization ascend --tensor-parallel-size 2 \
 --distributed-executor-backend mp --enforce-eager --no-enable-prefix-caching \
 --no-async-scheduling --enable-chunked-prefill --max-model-len 8192 \
 --max-num-batched-tokens 8192 --max-num-seqs 1 --block-size 128 \
 --gpu-memory-utilization 0.8 --seed 42 --trust-remote-code \
 --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension \
 --limit-mm-per-prompt '{"image":0,"video":0}'
SH
sha256sum /opt/dcatpfi-r3/ops/vllm-start.sh
docker exec -d dcat-r3-manual-text-current bash -c 'exec bash /manual/vllm-start.sh > /service-logs/vllm.log 2>&1'
```

## 07-api-health

```sh
curl --fail --silent --show-error --retry 90 --retry-connrefused --retry-delay 5 --retry-max-time 600 --max-time 5 http://127.0.0.1:18947/health
docker top dcat-r3-manual-text-current -eo pid,ppid,args > /opt/dcatpfi-r3/ops/api-processes.txt
ss -ltnp 'sport = :18947' > /opt/dcatpfi-r3/ops/api-listener.txt
cat /opt/dcatpfi-r3/ops/api-listener.txt
```

## 08-dcatpfi-host

```sh
unset PYTHONPATH DCAT_L3 DCAT_SOCKET DCAT_SESSION DEMONCAT_RUNTIME_DIR
nohup /opt/dcatpfi-r3/venv/bin/dcatpfi-host \
 --config /opt/dcatpfi-r3/config/text/host-config.json \
 --config-sha256 "$(sha256sum /opt/dcatpfi-r3/config/text/host-config.json | cut -d ' ' -f 1)" \
 --evidence-root /opt/dcatpfi-r3/evidence/text-current \
 > /opt/dcatpfi-r3/ops/logs/host.log 2>&1 < /dev/null &
printf '%s\n' "$!" > /opt/dcatpfi-r3/ops/host.pid
cat /opt/dcatpfi-r3/ops/host.pid
```

## 09-host-ready

```sh
/opt/dcatpfi-r3/venv/bin/python - <<'PY'
import pathlib,time,json,os
r=pathlib.Path('/opt/dcatpfi-r3/evidence/text-current/ready.json');pid=int(pathlib.Path('/opt/dcatpfi-r3/ops/host.pid').read_text())
end=time.monotonic()+600
while not r.exists():
 os.kill(pid,0)
 assert time.monotonic()<end,'HOST_READINESS_TIMEOUT'
 time.sleep(2)
x=json.loads(r.read_bytes());print(json.dumps({'mechanisms':len(x['capabilities']),'socket_root':x['socket_root'],'ready':True}))
PY
curl --fail --silent --show-error --unix-socket /opt/dcatpfi-r3/evidence/text-current/sockets/inference.sock http://localhost/health
curl --fail --silent --show-error --unix-socket /opt/dcatpfi-r3/evidence/text-current/sockets/inference.sock http://localhost/audit --output /opt/dcatpfi-r3/ops/logs/initial-audit.json
```

## 10-list-fault

```sh
export PATH=/opt/tool_0113_r3/dcat:/opt/dcatpfi-r3/venv/bin:$PATH
unset PYTHONPATH DCAT_L3 DCAT_SOCKET DCAT_SESSION DEMONCAT_RUNTIME_DIR
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8
dcat "list fault"
```


## 截图和收尾

按 manual/：7、14、18，再其余文本行，之后 B8、8K、通信、视觉。先完成各 profile 的部署配置和对应启动参数，不把文本实例用于视觉。标准 curl 输出 JSON，不加 logprobs。审计原件保存，不另截图；clean 简要结果必须证明字节恢复、金丝雀一致、两 rank 资源为零。缺少证明则停止新流量并保留原件。

使用 stop-after-clean.sh 收尾。它不替代 dcat clean；必须先 clean 当前活动机制。脚本核对审计、关闭宿主，确认索引撤销后才停止本容器并撤销隔离，不删除原件。

list 仍可能需约 108 秒；inject/clean 分别有金丝雀及恢复等待，不重复发起。机器读取末行 JSON_FILE 的原件。每次操作只执行一次。
