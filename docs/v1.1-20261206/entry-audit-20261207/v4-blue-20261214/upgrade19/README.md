# 保持服务配置的只读发现

先保存实际部署身份，按硬件分别使用 [Qwen4 A2](q4-a2-41.md)、[Qwen4 A3](q4-a3-41.md)、[V4.1 A3](v41-a3-41.md) 清单。原验证包、标签和证据保持原样。下列可选工具只提供发现，正式 dcat 与试注入入口均未纳入这个 wheel。

[Qwen4 A3 专用镜像检查](../review19/findings.md)已包含同一份 r1 ZIP、[源码和分派差异](../review19/rows41.md)及两个镜像的扩展初始化异常。A3 在现场验证扩展加载后再试注入。保存每个环境的独立身份和证据。

## 选择入口

|入口|实际动作|
|---|---|
|Qwen4 r1 的 `run --discover`|返回身份和候选清单，未逐行验证绑定和调用。|
|V4.1 r4 的 `rows --discover`|前置 `tools/PASS` 包含 logits 和 TP 实际注入。只有只读授权时禁止用这条链。|
|独立工具默认模式|在目标镜像装入独立 wheel，调用本镜像的 vLLM 命令解析器。只看参数，不加载模型。|
|独立工具加 `--inspect-replica`|在同配置隔离副本初始化引擎，读取各 Worker 的对象、方法、形状及分组。可能触发框架的加载和预热，不提供服务端口，不提交推理，不安装故障或观测 hook。无需 `tools/PASS`。|

本版本要求 `--enforce-eager`。不自动补参数，不重启实例。eager 下仍需核对 QSA 和融合算子路径。保留现场容量、并行组、异步、前缀缓存、KV 传输、投机解码、LoRA、预加载库与模型。串行验证不要求把服务容量改为 1。第 10 行共享变体还需要真实合批。旧验证包启动器使用专用配置，无法据此确认原配置支持。

## 现场步骤

在宿主机从实际运行容器的 `docker inspect --format '{{.Image}}' "$CONTAINER"` 取得配置 ID，与[参考身份](../review19/README.md)分开存档。工作目录指向本增补目录。准备与原业务相同镜像、模型、环境和参数的独立副本。将实际 `vllm serve` 后面的参数逐个元素保存为 JSON 数组，保持模型位置与原顺序。保留原始参数和未脱敏结果在现场，不回传原始命令或凭据。

下列命令在新副本的 Python 环境执行。示例采用 Qwen4 A3 和两个 rank，改用实测目标与全组 rank。将实测 ID 放进 `IMAGE_ID`，参数数组路径放进 `ARGS_JSON`，输出使用空目录。

```bash
set -eu
WHEEL=dcatpfi_field-0.1.0.dev1-py3-none-any.whl
printf '%s  %s\n' 1e5714717b9d6783468262d2fb9d91c1bf67f12f948669f4393d8108c004f12b "$WHEEL" | sha256sum -c -
python -I -m pip install --no-index --no-deps "$WHEEL"
TARGET=q4-a3
RANKS=(0 1)
OUT=$(mktemp -d)
ARGS=(--target "$TARGET" --image-id "${IMAGE_ID:?}" --ranks "${RANKS[@]}" --args-json "${ARGS_JSON:?}")
python -I -B -m dcatpfi_field "${ARGS[@]}" --out "$OUT/parse.json"
cat "$OUT/parse.json"
```

只在获准加载副本且 `status` 为 `READY_TO_DISCOVER` 时执行下一段。V4.1 使用 `v41-a3` 和实际八个 rank。Qwen4 A2 使用 `q4-a2`。不得在业务进程上替换扩展。

```bash
python -I -B -m dcatpfi_field "${ARGS[@]}" --inspect-replica --out "$OUT/inventory.json"
sha256sum "$OUT/parse.json" "$OUT/inventory.json"
```

`EAGER_REQUIRED` 提示本版本前提。已有 Worker Extension 时保留原扩展。多 DP 或 headless 部署由现场扩展在现有控制边界调用 `dcatpfi_field.worker.read_worker(worker, model)`，模型键为 `q4` 或 `v41`，再以 `dcatpfi_field.contract.aggregate(target, image_id, workers, expected_rank_ids)` 汇总。不要拆组。rank 缺失、组不一致、扩展摘要不一致和清单版本漂移都不得当作成功。需要现场扩展的组合须单独验证。

## 如何读结果

- `READY_TO_DISCOVER` 只表示参数预检通过。镜像 ID 是操作者声明值，必须与宿主实测身份核对。`INVENTORY_ONLY` 表示已经采到清单。逐项查看 `rows[].differences` 与 `review`。与专用配置的差异本身不构成故障失败。
- 旧 `field.json` 的设备与镜像身份仍留在现场，新增 `workers[].topology/config` 表示实际组和生效配置。旧 `inventory.json` 的候选对应 `workers[].rows` 的 `examples/count`，已定位的指定对象及方法见 `exact_binding` 和 `objects`。同名方法存在不能证明它实际执行。旧 `return18.py` 继续处理原包记录，新文件独立保存。
- 只读调用、真实写入、消费、恢复、健康和审计字段保持空值，直到相应实验提供证据。权重和通信须全组隔离。写缓存须证明请求归属、页槽有效性、租约、读取者与传输边界。未知时只记录首个阻断位置，不改变原服务。
- 仅回传允许的脱敏事实、影响行、基线及现场版本、原始拒绝原因、行为规格和复核结果。现场修改单列版本。只更改文档可复用原件，改动选点、作用参数、公共生命周期或恢复时按实际影响重测。

## 迁移基线

两个标签均固定在 `28aceeb432e361c96d50d9ad24fb59c8a98f5957`。[Qwen4 记录](q4-baseline.json) 和 [V4.1 记录](v41-baseline.json) 按最终 ZIP 逐文件校验。每行保留原始要求、选点、验证入口、依赖、消费者、恢复和范围。发布包可执行、蓝区实测、正式入口同实现和正式资格分别记录。现场结果均待填，旧有蓝区原件不跨部署授予资格。

机理 L1 为历史缺陷完整复现，L2 为计算机理一致，L3 为相关原语，L4 为效果代理。与原包的现场安全等级独立。效果 E0 为未见变化，E1 为内部偏差，E2 为超过已标定噪声的数值变化，E3 为 token 或回答变化，E4 为可归因的明显异常。未测、证据不足单列。无完整 logits 时不据 top-5 单独判 E2。

独立发现工具从正式源码和 [41 行目录](discovery-catalog.json) 构建。CPU 验证使用独立安装目录，核对重建字节以及正负例。镜像内的 `inventory-*.json` 仅证明无设备安装、导入与参数解析。尚需在现场核对运行中的对象、分组、真实调用和恢复。

[第 10 行实机对照](row10-worker.md)分别报告 Qwen4 A2 开发实例的首次与持续生效、真实合批、恢复、首错和重开。该工具仅供封闭开发验证，未加入只读发现 wheel 或原交付包。

[工程清单与下一批联合验证条件](engineering.md)列出旧构建链、首次与持续命中、缓存及异步恢复的验收范围。
