# Qwen4 验证包的镜像勘误与黄区操作

此页更正 `yellow-kit-q4-r1` 中“A2 和 A3 同名镜像”的说明。使用[官方部署表](https://docs.vllm.ai/projects/ascend/en/main/tutorials/models/Qwen4-35B-A3B.html) 分别选择镜像。Qwen4 两个环境用同一个 ZIP，V4.1 A3 仍按自己的标签操作。[机器可读配置](qwen4-profiles.json) 中参考身份与现场身份分列。

|环境|官方镜像|检查范围|
|---|---|---|
|Qwen4 A2|`quay.io/ascend/vllm-ascend:qwen4-35b-a3b`|蓝区真实权重 TP2 已验证 28 行。保留原件，黄区核对本地实例|
|Qwen4 A3|`quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3`|[原包无设备预检通过](findings.md)。补充的框架扩展导入退出 134。先采集身份并在真实设备上核对加载|
|DeepSeek V4.1 A3|`quay.io/ascend/vllm-ascend:v0.32.0rc1-a3`|无设备检查和 A2 小样 25 行通过，完整权重 TP8/EP8 留现场|

用[原包取件方法](../field18/README.md#取件和校验)解压 `yellow-kit-q4-r1`。确认提交 `28aceeb432e361c96d50d9ad24fb59c8a98f5957`，ZIP SHA256 为 `f202cd51719e9a820049c6aa2aa7f071c514b11ccd3e7c7d2ff75a8b90a67d15`。原标签内的 README 和校验表保持原字节。以下命令在解压后的 field18 目录分环境执行，替代旧版 Qwen4 启动变量。先按实际部署填 ZONE、IMAGE 和本地设备信息，记录实际引用，保留独立目录。

```bash
set -eu
ZONE=a3
case "$ZONE" in
  a2) REF=quay.io/ascend/vllm-ascend:qwen4-35b-a3b ;;
  a3) REF=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3 ;;
  *) exit 2 ;;
esac
IMAGE="$REF"  # 本地改名、定制镜像时换成实际启动引用
RUN=$(date +%Y%m%d%H%M%S)
ROOT="$PWD/q4-$ZONE-$RUN"
mkdir "$ROOT"
printf '%s\n' "$ZONE" "$REF" "$IMAGE" > "$ROOT/reference.txt"
docker image inspect "$IMAGE" --format '{{.Id}} {{.Architecture}} {{json .RepoDigests}}' | tee "$ROOT/actual.txt"
test -s "$ROOT/actual.txt"
npu-smi info > "$ROOT/devices.local.txt"
sha256sum "$ROOT"/{reference,actual}.txt
```

核对实际设备系列、镜像架构、CANN、量化制品、TP/EP 与启动参数。A3 官方参考索引为 `sha256:fd7cf649218cb648b44723623e84264495744a0e076cc737c76e16b25e8a4f82`，ARM64 子清单为 `sha256:dfbfd027e5f8280efee444e06d92f1ecc20c4ab0532413801dbb7f2d4f637393`，ARM64 配置 ID 为 `sha256:c2e4c4ea65808d9eca20df82660abedc4256c75f794a438ce92eb91f6dc09f49`。A2 的配置 ID 为 `sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7`。参考身份不能代填现场。改名不单独构成拒绝，配置、源码或绑定有变化时按受影响行处理。

## 先确认授权范围与有效参数

[41 行复核](rows41.md)中，8 行软件入口可复用，16 行须先核对现场分派，4 行在 QSA 快速路径下需适配，13 行不在原包内。第 6、14、22、28、40 行的清单还存在源码 SHA 差异。r1 的 L2 可能写入。两镜像均需在实际设备上核对框架扩展和 GBSA 注册，原包无设备安装通过不能替代这一步。

仅做发现时，优先按[独立只读步骤](../upgrade19/README.md)使用原业务配置的隔离副本。以下原包命令采用专用测试配置，包含固定的容量、调度和缓存参数。若与现场不符，只保留差异记录，不在原服务执行。当前接入要求 `--enforce-eager`，不自动更改非 eager 服务，也不要求关闭 QSA。

## 在专用实例逐组执行

A2 按[原四组流程](../field18/README.md#qwen4--分别执行-a2-和-a3)复验。A3 先使用下面的分步流程。两种环境都以现场镜像和真实拓扑为准，不共用证据目录。

### 1. 启动和只读发现

每组依次执行步骤 1–3。按实填写模型路径和物理卡号，示例为 TP2。使用空闲端口，不接生产请求。看到 `READY` 后运行发现命令。先看 `field.json` 中的 Worker、软件与分组，再看 `inventory.json` 中每个 rank 的候选。

```bash
KIT="$PWD/kit"
MODEL=/AIdata/JW/Qwen/Qwen4-35B-A3B
CARDS=(0 1)
PROFILE=text18
OUT="$ROOT/$PROFILE"
NAME="dcat-q4-$ZONE-$PROFILE-$RUN"
python3 -B start_q4.py launch "$OUT" "$KIT" "$MODEL" "$PROFILE" "$NAME" "${CARDS[@]}" --image "$IMAGE" --start
python3 -B start_q4.py run "$OUT" "$KIT" --discover
```

Qwen4 的 `--discover` 只列身份和 `inventory18` 候选，未逐行调用 `field_binding18`，没有观测调用或执行试注入。V4.1 r4 的 `rows --discover` 依赖会写入的 `tools`，仅授权发现时请遵守[只读边界](../field18/README.md#仅授权发现时)。启动检查、设备、并行组、镜像或绑定存疑时，先回传发现事实。保持原服务的融合配置。后续每组关闭后再启动下一组，依次将 `PROFILE` 改为 `qbatch-r2`、`qvision-r1`、`qhccl-r1`。

### 2. 分开检查实际路径

A3 先逐行运行。原 ZIP 的 `run` 省略 `--row` 会选择整组。按下表选已核对的行，对同一实例只执行新行，不能覆盖已有回执。仅做发现时直接执行步骤 3。

|范围|r1 的处理|
|---|---|
|14、40|若 `use_qsa_hotpath()` 为真，`qcache17.py:34` 会拒绝。快速路径可由 LightningIndexerV2 合并写入 K/V，绕过 `do_kv_cache_update`。先留在只读发现。|
|26、28|同一条件下，`qdest17.py:20` 和 `qkv17.py:156` 调用 `qspec17.inspect_site`，其中第 23 行明确拒绝快速路径。保留只读信息，另核 GBSA 输出和真实消费者。第 23 库行有独立的词表投影逻辑。|
|2、9、10、11、20、21、31、37|确认该 QKV 层的实际量化方法、NZ 格式和输出宽度。r1 按 W8A8、独立 QKV 和 QMM 适配。若 QKV 与索引投影拼接或实际走 W4A8 GMM，先记录布局差异。模型制品名不足以确定该层路径。|
|6、22、18、30|若实际执行融合的 RMSNorm 和 MRoPE，独立的 `q_norm.forward` 或旋转入口可能不会被调用。查实独立入口命中再用对应变体。|
|3、7、13、38|核对共享专家、合并后 MLP 和路由的真实入口。第 38 行单独验证全部通信成员、HCCL 哈希及实际 collective，禁止在部分 rank 上尝试。|
|12、15、16、17、19、23、32、39|优先按原位置验证。分别核对词表归属、GDN 私有状态和真实视觉图块。任何一项仅有目标匹配时不能计入验证成功。|

例如现场已确认文本实例的词表分片和 GDN 目标，可先执行下列命令。其他组按清单显式指定行。B8 用 `--row 10`，视觉用 `--row 16 --row 17 --row 32`，通信核验后用 `--row 38`。出现拒绝时按对应行回传，保留首次失败和恢复证据。

```bash
test "$PROFILE" = text18
python3 -B start_q4.py run "$OUT" "$KIT" --row 12 --row 15 --row 19 --row 23 --row 39
```

### 3. 停止与导出

确认恢复和空闲审计后执行以下命令。状态不明或通信异常时隔离实例，保留首错，按[原交接单](../field18/README.md#现场确认与回传)处理。

```bash
python3 -B start_q4.py stop "$OUT"
python3 -B return18.py q4 "$KIT" "$OUT" "$OUT.txt"
sha256sum "$OUT.txt"
```

每个组合独立回传现场镜像身份、事实文本和 SHA。按现场规定处理内部地址、设备信息等保密字段，保留原始未改数据在现场，闭源代码不回传。黄区验证目标、写入、消费、恢复和空闲审计。蓝区无设备结果不代表 A3 实测或产品资格。
