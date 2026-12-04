# 历史r2启动命令的环境勘误（r3启动参数另随发行提供）

不直接重跑历史服务目录；保留r2发布SHA和当前实例。修正set_env.sh调用前的空PYTHONPATH。

# B.1-r2 手动接入与截图操作

本补充修正文档，不修改已发布ZIP、标签、产品wheel或demo-freeze中的文件。原冻结包的启动文字存在缺口；之前的复测使用验收控制器，不宣称已按手动顺序完整跑过。以下步骤本次逐块执行并保存命令、输出、退出码和SHA，本次11个命令块已全部exit0，23个机制AVAILABLE、两rank初始审计归零，详见startup-review.json和execution/。这里只启动文本服务，故障截图由负责人手动执行，不使用验收控制器。

发行标签 `blue-q38-a2-v1-p5-b1-20261204-r2`，发行提交 `118b9c01200a50d334a87f016599b9c2d0019c42`。
ZIP SHA256 `643cf3cb1ed6cca9e083d33d612ecfcbf6db2383988a4c9b97ec8b0555d2d7c5`。
manifest SHA256 `8597d087bd810bfa4392c87032e97dd22761c42cbf5c6cf962ce0cbc3a52df54`。

在124宿主root会话执行。这里使用独立目录 `/opt/dcatpfi-r2`、`/opt/tool_0113_r2/dcat`，不触碰r1截图路径。第00步的归档是已在124验证过的同一ZIP；首次部署到另一台主机时先按上方SHA传入ZIP，并把第00步archive路径指向实际原件，不能杜撰路径。黄区保留自己的ELF；下方79bec9…是蓝区模拟入口SHA，黄区原ELF SHA为8a4d7145a3019d1dbada804cb5dcaaf10298230c5db6b61446bab73cc0b3a5c8，不得混用。

每个命令块也单独存放在commands/，只是操作原文，不含整套流程调度。修改命令必须先更新本说明，保留失败尝试。CANN两个库来自同镜像原字节，SHA核对后只读挂回原路径，不替换成宿主另一套运行库。模型只读。/row6-evidence已挂载，文本profile不启用BLUE_ROW6_EVIDENCE；后续切8K时才按已验证profile设置。

卡位隔离只约束物理2/5，最长7200秒，不更改派发配置、不删除容器/数据；隔离到期只撤销监控，不会中途杀死截图服务。到期前需结束或续约窗口，避免外部任务重新进入。服务正常收尾方法见下文。

## 00-stage-release

```sh
test ! -e /opt/dcatpfi-r2
test ! -e /opt/tool_0113_r2/dcat
test ! -e /run/dcatpfi/current/index.json
/root/miniconda3/bin/python -S - <<'PY'
import hashlib,json,pathlib,shutil,zipfile
assert shutil.disk_usage('/home').free >= 15*1024**3
root=pathlib.Path('/opt/dcatpfi-r2');root.mkdir(mode=0o700)
archive=pathlib.Path('/home/dcat-q38-full-20261201/r2-releasecheck-1796372256817670900/input.zip')
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='643cf3cb1ed6cca9e083d33d612ecfcbf6db2383988a4c9b97ec8b0555d2d7c5'
shutil.copyfile(archive,root/'r2.zip')
r=root/'release';r.mkdir()
with zipfile.ZipFile(archive) as z:
 for n in z.namelist():assert (r/n).resolve().is_relative_to(r)
 z.extractall(r)
assert hashlib.sha256((r/'manifest.json').read_bytes()).hexdigest()=='8597d087bd810bfa4392c87032e97dd22761c42cbf5c6cf962ce0cbc3a52df54'
m=json.loads((r/'manifest.json').read_bytes())
for f in m['files']:assert hashlib.sha256((r/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
for p in ('ops','ops/logs','evidence','row6-evidence'): (root/p).mkdir(mode=0o700)
e=pathlib.Path('/opt/tool_0113_r2/dcat');e.mkdir(parents=True)
shutil.copy2(r/'host-entry/dcat',e/'dcat');(e/'dcat').chmod(0o755)
(e/'cfe.cnf').write_bytes(b'')
print(json.dumps({'verified_files':len(m['files']),'source_commit':m['source_commit'],'release':str(r),'home_free_gib':shutil.disk_usage('/home').free/1024**3}))
PY
```

## 01-host-setup

```sh
KIT_PYTHON=/root/miniconda3/bin/python sh /opt/dcatpfi-r2/release/tools/host_setup.sh \
 --release /opt/dcatpfi-r2/release \
 --manifest-sha256 8597d087bd810bfa4392c87032e97dd22761c42cbf5c6cf962ce0cbc3a52df54 \
 --dcat-dir /opt/tool_0113_r2/dcat \
 --dcat-sha256 79bec9db4d1ee69df3631cef8ec897149c8146a71f2211cddaef5bf8c88ac8d0 \
 --venv /opt/dcatpfi-r2/venv --record /opt/dcatpfi-r2/install-record
```

## 02-prepare-deployment

```sh
/opt/dcatpfi-r2/venv/bin/python /opt/dcatpfi-r2/release/tools/prepare_deployment.py \
 --release /opt/dcatpfi-r2/release --output /opt/dcatpfi-r2/config/text \
 --profile text_1024_tokens4 --cards 2,5 --source BLUE_COMBINATION --port 18947
sha256sum /opt/dcatpfi-r2/config/text/startup-policy.json /opt/dcatpfi-r2/config/text/host-config.json
```

## 03-bounded-isolation

```sh
cp /home/dcat-q38-full-20261201/r2-text3-1796369462617520703/source/exclusive_window.py /opt/dcatpfi-r2/ops/exclusive_window.py
echo 'e91dead838c53dfe0799e438e29be074e6480835d027ba5d885f58faf7b7b964  /opt/dcatpfi-r2/ops/exclusive_window.py' | sha256sum --check
nohup /root/miniconda3/bin/python -S /opt/dcatpfi-r2/ops/exclusive_window.py /opt/dcatpfi-r2/ops 7200 > /opt/dcatpfi-r2/ops/logs/isolation.log 2>&1 < /dev/null &
printf '%s\n' "$!" > /opt/dcatpfi-r2/ops/isolation.pid
date -Is > /opt/dcatpfi-r2/ops/isolation-started.txt
date -Is -d '+2 hours' > /opt/dcatpfi-r2/ops/isolation-until.txt
cat /opt/dcatpfi-r2/ops/isolation-until.txt
```

## 04-docker-run

```sh
echo '123d67c313f743e5d6f2e856f40c24d5edac376975cf0a7a1019e079b4171480  /home/dcat-q38-full-20261201/manual-mapped-runtime/libascendcl.so
7bc2b610dff552df2f114c95701156b4aba43ffcba24e06e3c249e1cf57bbc21  /home/dcat-q38-full-20261201/manual-mapped-runtime/libruntime.so' | sha256sum --check
docker run -d --runtime runc --name dcat-r2-manual-text-20261204-01 \
 --label dcat.task=q38-full --network host --cpus 12 --memory 64g --shm-size 4g \
 --device /dev/davinci2 --device /dev/davinci5 --device /dev/davinci_manager \
 --device /dev/devmm_svm --device /dev/hisi_hdc \
 -v /opt/dcatpfi-r2/config/text/startup-policy.json:/startup-policy.json:ro \
 -v /opt/dcatpfi-r2/release:/release:ro \
 -v /home/models/Eco-Tech/Qwen3.8-27B-w8a8:/model:ro \
 -v /opt/dcatpfi-r2/ops:/manual:ro \
 -v /opt/dcatpfi-r2/ops/logs:/service-logs:rw \
 -v /opt/dcatpfi-r2/row6-evidence:/row6-evidence:rw \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
 -v /usr/local/dcmi:/usr/local/dcmi:ro \
 -v /dev/null:/etc/ld.so.preload:ro \
 -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
 -v /home/dcat-q38-full-20261201/manual-mapped-runtime/libascendcl.so:/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libascendcl.so:ro \
 -v /home/dcat-q38-full-20261201/manual-mapped-runtime/libruntime.so:/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libruntime.so:ro \
 -e PYTHONDONTWRITEBYTECODE=1 --entrypoint bash \
 sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702 \
 -c 'exec sleep infinity'
docker inspect dcat-r2-manual-text-20261204-01 > /opt/dcatpfi-r2/ops/docker-inspect.json
```

## 05-container-install

```sh
docker exec dcat-r2-manual-text-20261204-01 bash -c 'set -eu
export PYTHONPATH=
source /usr/local/Ascend/cann/set_env.sh
python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-r2 /release/wheels/*.whl /release/optional/*.whl
sha256sum /usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libascendcl.so /usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libruntime.so'
```

## 06-vllm-serve

```sh
cat > /opt/dcatpfi-r2/ops/vllm-start.sh <<'SH'
set -eu
export PYTHONPATH=
source /usr/local/Ascend/cann/set_env.sh
unset ASCEND_RT_VISIBLE_DEVICES
export PYTHONPATH=/opt/dcat-r2:${PYTHONPATH:-}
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
sha256sum /opt/dcatpfi-r2/ops/vllm-start.sh
docker exec -d dcat-r2-manual-text-20261204-01 bash -c 'exec bash /manual/vllm-start.sh > /service-logs/vllm.log 2>&1'
```

## 07-api-health

```sh
curl --fail --silent --show-error --retry 90 --retry-connrefused --retry-delay 5 --retry-max-time 600 --max-time 5 http://127.0.0.1:18947/health
docker top dcat-r2-manual-text-20261204-01 -eo pid,ppid,args > /opt/dcatpfi-r2/ops/api-processes.txt
ss -ltnp 'sport = :18947' > /opt/dcatpfi-r2/ops/api-listener.txt
cat /opt/dcatpfi-r2/ops/api-listener.txt
```

## 08-dcatpfi-host

```sh
export PYTHONPATH=
unset DCAT_L3 DCAT_SOCKET DCAT_SESSION DEMONCAT_RUNTIME_DIR
nohup /opt/dcatpfi-r2/venv/bin/dcatpfi-host \
 --config /opt/dcatpfi-r2/config/text/host-config.json \
 --config-sha256 "$(sha256sum /opt/dcatpfi-r2/config/text/host-config.json | cut -d ' ' -f 1)" \
 --evidence-root /opt/dcatpfi-r2/evidence/text-20261204-01 \
 > /opt/dcatpfi-r2/ops/logs/host.log 2>&1 < /dev/null &
printf '%s\n' "$!" > /opt/dcatpfi-r2/ops/host.pid
cat /opt/dcatpfi-r2/ops/host.pid
```

## 09-host-ready

```sh
/opt/dcatpfi-r2/venv/bin/python - <<'PY'
import pathlib,time,json,os
r=pathlib.Path('/opt/dcatpfi-r2/evidence/text-20261204-01/ready.json');pid=int(pathlib.Path('/opt/dcatpfi-r2/ops/host.pid').read_text())
end=time.monotonic()+600
while not r.exists():
 os.kill(pid,0)
 assert time.monotonic()<end,'HOST_READINESS_TIMEOUT'
 time.sleep(2)
x=json.loads(r.read_bytes());print(json.dumps({'mechanisms':len(x['capabilities']),'socket_root':x['socket_root'],'ready':True}))
PY
curl --fail --silent --show-error --unix-socket /opt/dcatpfi-r2/evidence/text-20261204-01/sockets/inference.sock http://localhost/health
curl --fail --silent --show-error --unix-socket /opt/dcatpfi-r2/evidence/text-20261204-01/sockets/inference.sock http://localhost/audit
```

## 10-list-fault

```sh
export PATH=/opt/tool_0113_r2/dcat:/opt/dcatpfi-r2/venv/bin:$PATH
export PYTHONPATH=
unset DCAT_L3 DCAT_SOCKET DCAT_SESSION DEMONCAT_RUNTIME_DIR
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8
dcat "list fault"
```

## 手动截图与收尾

就绪后先一次性设置PATH，再从 `dcat "list fault"` 开始。逐行命令使用同一服务的实际socket `/opt/dcatpfi-r2/evidence/text-20261204-01/sockets/inference.sock`，不在截图命令里读取index.json。curl采用标准JSON。审计截图只执行curl /audit；请求构造、SHA、jq/cmp恢复比对放到每行“准备与校验”部分，不出现在审计截图块。

顺序：7、14、18，然后其余21个待手动文本行。第40行已完成本次实测，有独立命令可供需要时补图；不把它误算为未通过。25行文本覆盖23个不同机制，其中15/27与28/35各共用一项机制。失败按实际原件记入报告，不自动重跑，不在本实例修改产品。文本截完才切B8、8K、通信、视觉。

停止服务前，先对当前开启的机制执行clean，核对audit两rank所有租约、owner、binding、wrapper为零，再向本会话evidence目录写入host-complete.json（status=PASSED），等待宿主退出、确认索引撤销，再docker stop本容器，最后创建ops/release停止卡位监控。恢复未证明时不写PASSED，按产品C状态隔离并保留首次错误。不得直接kill注入中的进程。

具体收尾命令见 stop-after-clean.sh，未执行。它先核对两rank审计全零，不会替代当前机制的clean；证据不足会停止，不杀注入中的服务。全部原件保留。

本次手动服务已启动，隔离至北京时间 2026-12-04T18:38:52+08:00。list实际耗时约108秒；不要因等待就重复发起list。
