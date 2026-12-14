# Qwen4 与 DeepSeek V4.1 专用验证包

本目录供现场验证。取件时从交接消息独立核对开发分支的完整提交和 [SHA256SUMS](SHA256SUMS)，保留两个外置 Python 文件和对应 ZIP。V4.1 的基础命令沿用旧版，增量命令必须从本目录 ZIP 解出。禁止将验证 RPC 放到有业务流量的实例。本轮不生成产品许可。

## Qwen4

使用有 Docker、npu-smi、Python 3.10 以上和读取本任务 /proc 权限的 Linux 宿主。先核对两张独占、空闲的卡和端口。模型只读，临时容器只绑定本机。设备编号、路径、证据目录前缀和容器名由现场选择。每个配置启动一次，在同一实例内按行串行复测。不同配置须用新的证据目录和不同的容器名。

从本目录执行。先在当前终端设置 MODEL、OUT、CARD0、CARD1。OUT 指向已存在的独立可写父目录，不能放入模型或套件内。

```bash
set -euo pipefail
ROOT=$PWD
sha256sum -c SHA256SUMS
: "${MODEL:?}" "${OUT:?}" "${CARD0:?}" "${CARD1:?}"
IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b
docker image inspect --format '{{.Id}}' "$IMAGE"
npu-smi info
KIT=$OUT/q4-kit
mkdir "$KIT"
python3 -m zipfile -e q4-field-dev-abe06137c1f5.zip "$KIT"
PROFILE=qfollow-r3
NAME=dcat-q4-review01
RUN=$OUT/review01
python3 -B "$ROOT/start_q4.py" "$KIT" "$MODEL" "$RUN" "$PROFILE" "$NAME" "$CARD0" "$CARD1"
```

|配置|端口|库行|
|---|---|---|
|qfollow-r3|19667|2、3、9、14、15、18、20、22、26、30、31、40、41、6|
|qfollow-r2|19667|21、13、11、12、19、39|
|qbatch-r2|19668|10，八题按 choice index 对齐|
|qvision-r1|19669|16、17、32，图片请求|
|qround-r1|19670|37，固定尺度后改为 floor|
|qhccl-r1|19671|38，加载前核对 HCCL 和独立测试库 SHA|
|qspec-r1|19672|23、28|

蓝区真实权重有 29 行写入消费证据。本包提供 28 行。第 7 行走独立产品服务，本包不借用其他变体替代。检查 rows.json 的全部 41 行，profile 为空的行不执行。第 23、39 行按效果代理记录。第 26、41 行保留实测位置，原机理仍待审查。

首次建议在 qfollow-r3 执行第 18 行。切换配置时按表替换端口和行号。以下命令只在卡位和镜像 ID 核对后执行。

```bash
PORT=19667
python3 -B "$ROOT/start_q4.py" "$KIT" "$MODEL" "$RUN" "$PROFILE" "$NAME" "$CARD0" "$CARD1" --start
docker logs --tail 25 "$NAME"
```

等待新服务完成启动，在原终端继续。

```bash
cd "$RUN"
curl --noproxy '*' -fsS "http://127.0.0.1:$PORT/health"
python3 -B q4_driver17.py "$NAME" "$PORT"
python3 -m json.tool field.json
```

检查 REVIEW_IDENTITY 和 field.json。容器与 API PID、两个 Worker 的宿主及容器 PID、boot、物理卡、设备型号、TP 成员、EP 状态与启动参数均须对应本次任务。预期镜像配置 ID 为 `sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7`，模型制品清单 SHA 为 `cac49aa8fbd2fbfb520a6346bba150b469100e5261bd783b82bff72afeae3e3d`。当前仅 TP2、EP 关闭、eager、上下文 8192，B8 并发上限 8，其余为 1。同名镜像可能变化。现场不同先回传实际差异，不能改清单跳过检查。

核对后输入此实例的 REVIEW_IDENTITY 摘要。每项调用都会重读身份，依次执行预热、基线、选点、只观测、注入、查询、撤销、空闲审计和新请求。每项独占一个新子目录。禁止用 Python 优化模式。

```bash
read -r -p "核准的 REVIEW_IDENTITY SHA256 " PIN
ROW=18
python3 -B q4_driver17.py "$NAME" "$PORT" --row "$ROW" --reviewed-sha "$PIN"
python3 -B "$ROOT/return_q4.py" "$RUN" "$ROW" "$PIN"
```

同配置下一行只改 ROW，复用本轮 PIN。检查返回的站点与两 rank 的写入、读取和变化数，计数顺序为 rank、写入、读取、变化。第 12 行非词表归属 rank 必须零写入。保留完整返回文本、首错和 evidence_sha256。REVIEW_REQUIRED 表示回执完整，仍需按对应故障核实。回答变化和概率偏移单列。不要把三次基线最大偏差乘以 1.5 用作恢复门槛。

任一命令失败即停止本轮。若已有 row-N/SHA256SUMS.json，可在诊断终端运行同一 return_q4.py 命令。保存 row-N 下的 refusal、failure、close、audit、history 和日志。状态不明时禁止继续发请求或手工恢复调度。确认容器名与 ID 后只停止本次专用容器，保留目录，再核对设备。

```bash
docker logs "$NAME" > "$RUN/server.log" 2>&1
docker stop --time 120 "$NAME"
docker inspect --format '{{.State.Running}}' "$NAME"
npu-smi info
```

## DeepSeek V4.1

使用官方 v0.32.0rc1-a3 镜像，配置 ID 为 `sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c`。先按上面方式核对外层 SHA。在宿主新目录解出 v41-field-dev-5201437184b1.zip。将解压目录只读挂载到 /trial，其中 yellow-kit 同时只读挂到 /kit。模型按包内 yellow-kit/README.md 的 V4.1 路径只读挂载。准备独立 /out 证据卷。宿主读取实际 IMAGE_ID 后传入容器，同时传入 M=v41。每阶段使用独立新容器，禁止并行运行。沿用黄区自己的设备、驱动和 Engram CPU offload 挂载。

```bash
cd /trial/yellow-kit && sha256sum -c SHA256SUMS
cd /trial/increment && sha256sum -c SHA256SUMS
python -B test_increment.py
```

按包内说明依次在新容器执行基础检查。三阶段共享 /out，每阶段必须产生对应的 PASS。每行命令分别执行。

```bash
cd /kit && python -B stage.py v41 offline /out
cd /kit && python -B stage.py v41 plain /out
cd /kit && python -B stage.py v41 tools /out
```

增量阶段继续使用新容器。核对 increment/rows.json 和 v41.json 的行号、方法与布局。下列命令执行整个 20 行清单。只核对选点时加 --discover，单行调试时加 --row 13。每次使用新会话名。

```bash
cd /trial/increment
python -B site17.py v41 /out field01
```

第 13 行验证非哈希 MoE，第 14、40、41 行验证私有 SWA 页，第 20 行验证真实 QMM 输入，第 37 行用固定尺度替代旧复合干预。第 10、23 行保留代理标识。若 A3 使用不同的路由、页结构、索引投影或融合分派，停止并保留首次错误和现场布局。回传基础阶段 FORMAT 到 EVIDENCE_SHA256 的原文，以及增量的实际目标、ROW、首错和清单摘要。遇到 STOP_REQUIRED 立即停止专用容器，禁止继续测试。

蓝区实测覆盖 TP2／EP2 四层 dummy 实例。另用 8 个独立 CPU 进程验证控制逻辑。现场只确认三类差异，分别为 A3 的分派和缓存路径，八 Worker 的身份、切分、排空和恢复，以及真实权重的加载和效果。TP8／EP8 与 A3 实测结果以现场回执为准。
