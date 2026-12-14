# V4 与 V4.1 增量验证

专用临时容器，无外部请求，网络隔离，只监听回环。保留驱动、设备和模型的只读挂载，使用与基础包相同的模型、官方镜像、IMAGE_ID 和 M。按交付提交核对 SHA。基础包的 offline、plain、tools 三阶段都通过后再做增量验证。基础包和增量包两个目录来自同一取件提交。旧 V4 验证结果保留在原目录。

将仓库的 v4-blue-20261214 目录只读挂到 /trial，基础包证据根目录挂到 /out。基础包可按原说明把 yellow-kit 同时只读挂到 /kit。每次使用独立新容器和新的 session 名。不要在生产服务加载开发 RPC。

## 取件和预检

在宿主工作树中核对负责人给出的提交号和标签。已有仓库只需更新 Git 对象。

```bash
git fetch origin --tags
test "$(git rev-parse "$TAG^{commit}")" = "$COMMIT" || exit 1
git switch --detach "$COMMIT"
```

容器内执行

```bash
cd /trial/yellow-kit && sha256sum -c SHA256SUMS || exit 1
cd /trial/increment && sha256sum -c SHA256SUMS || exit 1
python -B test_increment.py
```

## 运行

只选下列一种。完整运行会先逐项解析、打印位置并核对全部 rank，无需另做发现。用 --discover 只核对现场选点。用 --row 23 只做一次指定行。三种模式都要独占临时进程。同一套控制脚本在蓝区使用 TP2/EP2，在黄区使用 TP8/EP8。

```bash
cd /trial/increment
python -B site17.py "$M" /out full01
# 单项故障定位时可在新的容器执行
python -B site17.py "$M" /out inspect01 --discover --row 23
python -B site17.py "$M" /out single01 --row 23
```

V4.1 将 max-num-seqs 调为 1，保留原有 Engram 选项，两款均使用验证扩展 incremental17 所在的 increment_worker.Extension。固定 64 个输入 token，生成一个 token，禁用前缀缓存。仅第 24 行使用随机采样。两次基线相同才开启。排空后核对身份和目标，执行一次故障推理，再次排空并拆除，清理和复核身份，恢复推理须等于基线。第 12 行只允许实际持有 token 10–12 的 rank 写入。第 10 行验证单请求尺度偏差，第 38 行验证通信入口，均按清单变体回传。第 2 行对 V4.1 仅使用完整无填充的 INT8 NZ 索引器，按逻辑位置改写不得套用此实现。

## 回传与停机

回传模型、镜像、清单 SHA、实际解析行和位置、ROW 行、首错和 EVIDENCE_SHA256 的文字。ROW 最后各组数依次为每个 rank 的写入、读取、变化量，单位由具体变体决定。原始响应、身份、逐 rank 清理和恢复证据、完整 traceback 与 SHA256SUMS.json 留在现场。任何不确定状态停止本次验证，禁止手工恢复调度。脚本只终止本次启动的 API server。若有 STOP_REQUIRED，停止该专用容器。重新验证时必须使用新进程和新目录。

只确认 A3 差异分派、八 Worker 实际控制和分片、真实权重加载和效果。报告不授予产品资格。
