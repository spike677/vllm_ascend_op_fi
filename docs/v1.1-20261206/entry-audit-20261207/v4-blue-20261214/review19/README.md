# Qwen4 验证包的镜像勘误与黄区操作

此页更正 `yellow-kit-q4-r1` 中“A2 和 A3 同名镜像”的说明。使用[官方部署表](https://docs.vllm.ai/projects/ascend/en/main/tutorials/models/Qwen4-35B-A3B.html) 分别选择镜像。Qwen4 两个环境用同一个 ZIP，V4.1 A3 仍按自己的标签操作。[机器可读配置](qwen4-profiles.json) 中参考身份与现场身份分列。

|环境|官方镜像|检查范围|
|---|---|---|
|Qwen4 A2|`quay.io/ascend/vllm-ascend:qwen4-35b-a3b`|蓝区真实权重 TP2 已验证 28 行。保留原件，黄区核对本地实例|
|Qwen4 A3|`quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3`|A3 专用镜像无设备检查待验证。正式验证前先看本页更新。黄区先采集身份|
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

## 在专用验证实例执行

先确认该硬件的离线检查结果。使用各自的 `ROOT`、`ZONE`、`IMAGE` 和 `RUN`，按现场实际修改模型路径及物理卡号。下例卡号仅示范 TP2，按批准的实际拓扑指定。保持空闲端口，验证实例不接生产请求。

```bash
KIT="$PWD/kit"
MODEL=/AIdata/JW/Qwen/Qwen4-35B-A3B
CARDS=(0 1)
for PROFILE in text18 qbatch-r2 qvision-r1 qhccl-r1
do
  OUT="$ROOT/$PROFILE"
  NAME="dcat-q4-$ZONE-$PROFILE-$RUN"
  python3 -B start_q4.py launch "$OUT" "$KIT" "$MODEL" "$PROFILE" "$NAME" "${CARDS[@]}" --image "$IMAGE" --start
  python3 -B start_q4.py run "$OUT" "$KIT" --discover
  python3 -B start_q4.py run "$OUT" "$KIT"
  python3 -B start_q4.py stop "$OUT"
  python3 -B return18.py q4 "$KIT" "$OUT" "$OUT.txt"
done
```

每次启动应见 `READY`。只读发现后核对各 rank 的 41 行清单和实际绑定，按 L0–L3 处理。若仅做发现，跳过第二条 run。单项异常且恢复及审计充分时可继续独立项。状态不明或通信异常则隔离，保存首错，按[原交接单](../field18/README.md#现场确认与回传)停止本实例。每个组合分别回传环境记录、事实文本和 SHA。回传前对内部仓库地址、设备信息及其他保密字段按现场规定处理。保留原始未改数据在现场，不回传闭源代码。

蓝区没有 A3 设备。黄区须确认硬件分派、实际并行组、真实权重与效果，逐行保留目标、写入、消费、恢复和空闲审计。发现源码相同也需检查 W4A8 路径、KV 页、专家路由、融合通信和 Native HCCL 的真实调用。仅凭静态证据不登记产品资格。
