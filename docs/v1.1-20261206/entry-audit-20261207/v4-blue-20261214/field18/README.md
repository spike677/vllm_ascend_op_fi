# 黄区开发验证 · Qwen4 与 DeepSeek V4.1

## 仅授权发现时

- Qwen4 r1 的 `run --discover` 只调用身份与 `inventory18`。清单中有同名对象，不代表已执行 `field_binding18`、实际触发、试写、消费或恢复。普通 `run --row` 在发现后可以写入。
- V4.1 r4 的 `rows --discover` 仍依赖 `tools/PASS`。`tools` 会在两个独立用例中真实注入 logits 和 TP，仅授权只读时不要执行 `tools` 或任何 `rows`。只核安装运行 `offline`，另获基线推理授权才运行 `plain`。
- [独立只读发现工具与三个部署的配置清单](../upgrade19/README.md) 可单独安装，无需通过注入前序。
- 本版本以 `--enforce-eager` 为注入前提。非 eager 实例只报告此前提，不自动修改或重启。验收以 eager 下的业务配置为基准，记录原始差异。eager 仍可能选用融合算子和 QSA 快速路径。两包用于专用开发配置，保留调度、容量、并行、缓存、推测解码、LoRA 和原有预加载库。优先在同配置隔离副本做只读发现，无法证明适配的行单列。不可用降低容量或关闭优化后的结果代替原配置验收。

## Qwen4 镜像勘误（12 月 15 日）

Qwen4 A2 与 A3 使用同一验证包、不同参考镜像。先按[硬件与现场身份核对单](../review19/README.md)记录实际引用、ID、架构与部署。两者均通过原包无设备安装及入口检查，补充的框架扩展加载均退出 134，须在实际设备上确认。按 [41 行复核](../review19/rows41.md)逐项选择，第 14、26、28、40 行在 QSA 快速路径下会拒绝。A3 先发现，勿直接运行整组。标签中的旧说明以本次勘误为准。

本次提供三个独立的验证环境。每次使用专用实例、一个全新的证据目录。现场可自行选卡、选模型路径和镜像引用。三个结果不能互相替代。黄区完成确认前均无产品资格。

|目标|Git 标签|候选 ZIP|行数|应核对的环境|
|---|---|---|---:|---|
|Qwen4 A2 与 A3|`yellow-kit-q4-r1`|[q4-field18-f202cd51719e.zip](q4-field18-f202cd51719e.zip)|28|两款官方构建分别核对，每次使用实际权重|
|DeepSeek V4.1 A3|`yellow-kit-v41-r4`|[v41-field18-839fe369570b.zip](v41-field18-839fe369570b.zip)|25|官方 0.32rc1 A3，完整 W4A8，TP8/EP8|
|DeepSeek V4|沿用已有发布|仅供本轮目标镜像离线对照|15|官方 0.30 A3，未调整已发版本|

[发布清单](release.json) 给出 ZIP、每行实现版本、适用配置、暂定项和实测记录。[逐项差异](../review18/targets.md) 覆盖三个镜像各 41 行。[Qwen4 机理表](../active41-q4.md) 和 [V4.1 机理表](../active41-v41.md) 分开列出注入、原机理、验证范围、推理效果和恢复。交付包只记录事实。蓝区在收到文字记录后做判定。

## 取件和校验

用 Bash 在已授权访问仓库的机器上取件。可使用现有 Git 仓库，也可在新的空目录执行 `git init` 后取件。两款模型使用各自标签。例中选 Qwen4。验证 V4.1 时把第一条变量换成 `TAG=yellow-kit-v41-r4`。两者保留同一目录结构。脚本放在 ZIP 旁边，解压目录不能混入其他文件。

```bash
set -eu
TAG=yellow-kit-q4-r1
git fetch https://github.com/spike677/vllm_ascend_op_fi.git "refs/tags/$TAG:refs/tags/$TAG"
git rev-parse "$TAG^{commit}"
REL=docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/field18
DEST="$PWD/$TAG"
mkdir "$DEST"
git archive "$TAG" -- "$REL" | tar -x -C "$DEST"
cd "$DEST/$REL"
sha256sum -c SHA256SUMS
mkdir kit
case "$TAG" in
  yellow-kit-q4-r1) python3 -m zipfile -e q4-field18-f202cd51719e.zip kit ;;
  yellow-kit-v41-r4) python3 -m zipfile -e v41-field18-839fe369570b.zip kit ;;
esac
KIT="$PWD/kit"
```

核对交接消息中的提交号和 ZIP SHA。若换终端，在相应的 `field18` 目录重新设置 `KIT="$PWD/kit"`，并先执行 `set -eu`。所有文件显示 `OK` 后，在宿主上执行后续命令。需要有 Docker 和设备访问权限，宿主 Python 3.9 及以上，容器离线安装，预先放好镜像。脚本不会拉镜像。验证实例仅开放回环地址，不接业务流量。关闭同端口旧服务需要现场负责人处理。以下示例目录使用当前工作目录的子目录，执行前确认有足够磁盘空间。

## Qwen4 · 分别执行 A2 和 A3

A3 先按[逐组核对与分行执行说明](../review19/README.md)操作。下列完整运行示例用于已按蓝区布局核对的 A2。先修改模型路径、设备和环境标识。蓝区 A2 参考镜像配置 ID 为 `sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7`。只记录实际镜像，不根据名称或 ID 拒绝。选卡数决定 TP。TP4、TP8 仅做过 CPU 模拟，EP 可用 `--ep` 显式启用。指定不同端口可传 `--port 端口号`。不要同时启动占用同一设备的两个服务。

```bash
set -eu
KIT="$PWD/kit"
ZONE=a2  # A3 改为 a3，下面循环在 A3 仅做发现
MODEL=/AIdata/JW/Qwen/Qwen4-35B-A3B
case "$ZONE" in
  a2) IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b ;;
  a3) IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3 ;;
  *) exit 2 ;;
esac
docker image inspect "$IMAGE" --format '{{.Id}} {{.Architecture}} {{json .RepoDigests}}' > "$ZONE-$(date +%s)-image.txt"
CARDS=(0 1)
RUN=$(date +%Y%m%d%H%M%S)
for PROFILE in text18 qbatch-r2 qvision-r1 qhccl-r1
do
  OUT="$PWD/$ZONE-$PROFILE-$RUN"
  NAME="dcat-q4-$ZONE-$PROFILE-$RUN"
  python3 -B start_q4.py launch "$OUT" "$KIT" "$MODEL" "$PROFILE" "$NAME" "${CARDS[@]}" --image "$IMAGE" --start
  python3 -B start_q4.py run "$OUT" "$KIT" --discover
  if [ "$ZONE" = a2 ]; then python3 -B start_q4.py run "$OUT" "$KIT"; fi
  python3 -B start_q4.py stop "$OUT"
  python3 -B return18.py q4 "$KIT" "$OUT" "$OUT.txt"
done
```

|profile|默认端口|库行|现场需要做的确认|
|---|---:|---|---|
|text18|19667|2、3、6、7、9、11、12、13、14、15、18、19、20、21、22、23、26、28、30、31、37、39、40|真实权重、量化实现、长位置、KV、各算子及读者|
|qbatch-r2|19668|10|八个请求真实合批及各 rank 请求切片，按 choice index 核对清理结果|
|qvision-r1|19669|16、17、32|包内图片，确认视觉塔和实际 Conv3d 调用|
|qhccl-r1|19671|38|专用进程预装只读 Native 库，核对全组顺序、发送副本与释放|

去掉 `--start` 只打印计划。启动看 `STARTED` 和 `READY`。第一次 `run` 会保存 `field.json` 和各 Worker 的 41 行 `inventory.json`，A2 之后逐项执行。A3 仅做发现，按分行说明另行执行。单独普查用 `run "$OUT" "$KIT" --discover`。只做指定行可用 `run "$OUT" "$KIT" --row 7 --row 26`。同一服务可以继续尚未运行的行，已生成的行目录不能覆盖。单项执行结束看 `REVIEW_REQUIRED`，整组看 `FINISHED` 与 `BLOCKED` 列表。若脚本异常退出，先按下文隔离，再回传已有原件。结束只停止本次容器，输出 `STOPPED`。`FACTS` 后附本次有回执的行与文件 SHA256。

第 38 行单独核对 `abi.json`，蓝区实测底层 HCCL 为 CANN 9.3.0.P253。镜像改名可直接用，HCCL 文件或导出接口变化时先做只读核对，不把不匹配的库带入通信。其余三组不依赖该库。
## 排期参考

蓝区 Qwen4 A2 实测包含各组独立冷启动、执行和关闭。文本 15 分 39 秒，B8 9 分 51 秒，视觉 10 分 46 秒，通信 13 分 12 秒，总计约 49 分 28 秒。现场建议每套 Qwen4 先预留 1–2 小时。V4.1 蓝区 TP2/EP2 四层小样为 170.1 秒，不能外推完整权重加载耗时。A3 现场可先给离线阶段留 5–15 分钟，随后用 plain 的实测耗时估计另外两次冷启动，额外留 30–60 分钟跑行和取证。上述为排期估计。以阶段回执和清理状态为准。


## DeepSeek V4.1 · A3 完整模型

使用独占的 0–7 号卡和空闲回环端口 8020。模型目录只读挂到容器里的参考路径。需要 384 个路由专家、129280 词表、1 个 KV head 的目标架构，实际配置、量化说明和权重分片索引由容器读取并记录摘要，不扫描所有权重字节。基线及控制阶段沿用完整模型 TP8/EP8、DP1、eager、Engram CPU offload 和 32768 上下文。增量阶段单请求执行。该模板没有提供 PP、多 DP 副本或其他物理卡映射的通用启动器。

```bash
set -eu
KIT="$PWD/kit"
MODEL=/AIdata/JW/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8
IMAGE=quay.io/ascend/vllm-ascend:v0.32.0rc1-a3
RUN=$(date +%Y%m%d%H%M%S)
OUT="$PWD/v41-a3-$RUN"
NAME="dcat-v41-a3-$RUN"
python3 -B start_v41.py offline "$KIT" "$MODEL" "$OUT" "$NAME" --image "$IMAGE" --start
```

**以下命令包含实际注入。** 仅在获准执行专用实例验证时继续。已完成的阶段不要重复运行。若只获基线推理授权，可单独运行 `plain`，到此为止。

```bash
for STAGE in plain tools rows
do
  python3 -B start_v41.py "$STAGE" "$KIT" "$MODEL" "$OUT" "$NAME" --image "$IMAGE" --start
done
python3 -B return18.py v41 "$KIT" "$OUT/series" "$OUT.txt"
```

|阶段|动作|完成标志|
|---|---|---|
|offline|无 NPU 设备挂载，检查安装、元数据及 8 Worker CPU 控制流程|目录内生成 `PASS` 并写入 `v41`|
|plain|加载权重，执行基线|生成 `plain/PASS`|
|tools|独立控制组测试 logits 与 TP，包含真实写入|生成 `tools/PASS`|
|rows|重新加载，普查、选点、逐行执行、恢复和审计|逐行 `ROW`、`DISCOVERY` 或独立拒绝记录，末尾 `EVIDENCE_SHA256` 和 `FINISHED`|
|导出|核对包和原件摘要，输出单份文字|`FACTS`、已记录的行和文件 SHA256|

仅在已获注入授权且已通过同部署 `tools` 后，才可给 `rows` 添加 `--session scan --discover`。该参数仅禁止本阶段试注入，不会撤销先前的两次写入。单行复核在 `rows` 命令加 `--session row26b --row 26`，然后把导出路径改为 `"$OUT/row26b"`。同一证据根目录只允许复用同一套已通过的前置阶段。更换镜像、模型或包请新建目录。每阶段创建新容器，不修改基础镜像。

## 现场确认与回传

- **L0 正常。** 源码与实际绑定满足已核对条件，执行所选行。Qwen4 先做零写入观测，V4.1 成对验证项先做本行零写入对照。
- **L1 自动调整。** 依据模型配置、实际模块层号、TP 分片和真实调用推导目标，记录旧位置及当前选点。保留相同的消费、审计和恢复要求。
- **L2 探索。** 依赖改变、插件覆盖或未验证的包装先只读观察，再单位置试验，试验完成检查恢复后才执行验证请求。通信仅允许全组同步。试验及验证两套证据分开保存。
- **L3 当前项停止。** 目标未找到、请求未触发、候选有歧义、缺少适配器、存储和恢复边界不明确、通信组或 ABI 不满足时，查 `discovery`、`blocked`、`scan-identity` 和 `route`。只有完成的拒绝处理才允许继续独立行。整组状态不明、恢复或通信失败时停止该实例的新流量和后续试验，保留失败现场。Qwen4 只用 `python3 -B start_q4.py stop "$OUT"` 停止该证据目录绑定的容器。V4.1 查看当前 `field-阶段名.json` 对照容器名和挂载，遇 `STOP_REQUIRED` 先停止对应验证容器。不要对原实例重复执行写入。

**暂定行** 是初审后仍可能调整实现的行。Qwen4 为 6、16、17、19、23、26、37、39，V4.1 为 6、19、23、24、26、37、41。允许实测，结果单列。**现场差异** 由实际绑定或依赖差异产生，和是否暂定分开记录。Qwen4 第 41 行暂缓，V4.1 第 16、17、32 行保留候选，等真实图块投影、预处理补边及消费者证据。

**验收按本次实际选中的变体判断。** 同一行可有多个实现。实现稳定且证据满足要求的变体可先验证。计划改变计算关系或绑定的变体先收集现场事实。第 10 行在 Qwen4 验证批内共享尺度和有效码值缩小的组合，V4.1 验证整数不变时的尺度传递错误。分别留存结果，不合并为同一种挤压故障。第 39 行截短 K 只证明部分乘积丢失，不能据此证明累加器溢出。强度或作用范围增大不影响这一判定原则。

**现场核实三类事实**

1. 实际硬件分派。核对 A3 的 MegaMoE、MC2、分发与合并、RMSNorm、缓存和通信，记录闭源算子接口及读者。Qwen4 的第 7 行限第 3 层 MLP 到第 4 层超连接，输入为 127×2048。第 26 行限 PA_BBND、长度 128、1×8×256 及已核实的残差布局。第 13 行保留路由输出宽度 2048，第 28 行核对实际稀疏布局。持久 INT8 投影要求可证明独占、无填充的 NZ 存储。仅适用于调用路径能被当前包装拦截的 eager 实例。缓存类要求独立有效页，关闭前缀共享及外部 KV 传输。未提供独立消费证明的融合路径只做发现。
2. 多 Worker 实机控制。核对启动和结束身份、实际设备、TP/EP/DP 组、词表、专家和 KV 分片，确认排空、撤销及空闲。蓝区 A2 TP2 不覆盖 A3 的实际组与通信。V4.1 第 38 行在 TP 组入口验证，不能当作 Qwen4 的 Native INT8。
3. 实际权重和请求。核对实际加载的量化方法、命中、输入与输出、清理后的新请求。原址字节和审计须有证据，概率波动单列。未记录完整 logits 时只按已有响应和张量事实描述效果。小样只采首 token。

回传 `*.txt` 与相应 SHA256，保留原件在现场。每个文件是一行摘要和紧随其后的 JSON。不要复制终端截断内容。出现基础阶段失败时，回传阶段名、文件摘要、首错及对应的脱敏诊断。现场改过的脚本需记录原包、实际版本、改动方向和影响行，另列最小复现条件。只传允许的脱敏事实，不回传私有脚本、模型文件、源码或闭源补丁。若错误包含需要处理的私有信息，另附脱敏诊断，不将手工改写的事实当作原始回执。

蓝区在仓库根目录用 `python -B tools/weekend_lab/import18.py <对应ZIP> <回传文件> <本地台账目录>` 导入，按事实 SHA 和审查版本分开存档。退出码 2 表示存在受阻或证据未齐的行。只变更判定且事实充分时重审已有原件。实现版本、运行依赖、绑定或恢复流程变化时复测受影响的行。未登记产品资格，不更新 LATEST。
