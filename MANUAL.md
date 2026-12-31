# 黄区技术说明与 ToolRepository 操作手册

DemonCATPFI    0.5.0.dev2026123105      2026 年 12 月 31 日

用一个原生 vllm serve 实例完成一次可追溯的故障实验。先用正常请求确定基线，再启用一项操作，核对实际命中。停注后，只有在所有参与组都恢复的条件下才重新开放业务。

### 验收时核对的张量条件

在 Qwen4 W4A8 融合投影中，按 TP 组大小 `n` 与全局 KV 头数 `k` 核对分片。较大的数须能被较小的数整除。每秩持有 `max(1, k // n)` 个 KV 头，每个 KV 头有 `max(1, n // k)` 份副本。`DP1 × TP4`、`k = 2` 时，TP 秩 0、1 读取头 0，秩 2、3 读取头 1。

`vision.input_quant` 先核验输入有限，再将 FP32 中间值限制在 `[−448, 448]`，经 E4M3FN 舍入后转回原 dtype。限幅只改变超界值，区间内仍按 E4M3FN 的尾数精度舍入。权重和偏置保持原值。

### 如何选择服务

| 条件 | 场景 1　精准与通用 | 场景 3　轻量通用 |
| --- | --- | --- |
| 服务 | 原生 vllm serve，使用 --enforce-eager 和 Middleware | 原生 vllm serve，只挂统一 Worker 扩展 |
| 配置 | 精准配置选一份内置或自建清单，通过 permit 授权 | 现象配置提供服务别名、端口和作用范围，无需模型清单 |
| 控制 | 相同 UID 通过 0600 control.sock 控制全部引擎组 | VLLM_SERVER_DEV_MODE=1，回环 /collective_rpc |
| 执行 | 单前端或多前端共享主控。精准目标与外部共享 KV 隔离 | 支持 ACLGraph 及适用的 MTP、DFlash、DSpark 线性投机路径 |
| 切换 | 完成全组清理后，精准与通用可在本实例双向切换 | 仅使用通用操作。首组回包时须核对全部组停注日志。 |

### 现场准备

准备可信产品解压目录、对应镜像与模型、可用设备、专用服务账户及新的私有 HOME。确定真实的并行组和容器标识。保留原生启动参数与同题基线。命令在 Linux Bash 下执行。

### 先确定要交回的证据

至少保存服务版本、模型摘要与清单、实际并行拓扑、启用和活动查询、业务响应、停注与停止查询、恢复请求。命中次数按回执口径汇总，HTTP 200 只表明请求成功。

> 精准与通用可以在场景 1 同一实例依次执行。一代只启用一个操作。前一代状态尚未确认时，优先处理清理。

## 校验产品并离线安装

![图 O1　通用现象线采样边界保护（左）与宿主机 ToolRepository 同级兄弟目录双入口控制通路（右）](docs/diagrams/fig8_effects_and_toolrepository_control.png)

> **【图 O1 说明：宿主机与目标容器双入口部署关系】**
> 正式出包运行态中，`dcat/`（含宿主 C/ELF `./dcat` 与 54 段、162 条动作的 `cfe.cnf`）与 `precision_fi/`（含 `dcatpfi-registry`、`pfi_aliases.json`、统一 wheel 及 5 份 `*.model.json`）位于同级兄弟目录。宿主机执行 `./dcat "inject fault pfi_*"` 时，全部动作通过固定相对路径 `../precision_fi/dcatpfi-registry enable|status|disable <canonical>` 经 `docker exec` 直通目标容器内的 `dcatpfi-registry`，与容器内直调 `dcat` / `dcatpfi-registry` 共用同一套控制器与退出码（`RC 0` 正常、`RC 3` 待复核全组、`RC 4` 请求拒绝或未发送、`RC 5` 需核查状态或按 `RESTART_REQUIRED` 重启）。




进入产品解压目录，确认收到的产品摘要与受控交付记录一致。以下 SHA256SUMS 指该目录中的产品校验文件。

```bash
umask 077
PKG=$(pwd -P)
export PKG
sha256sum -c SHA256SUMS || exit 1
python -I -B reconcile.py || exit 1
WHL=demoncatpfi-0.5.0.dev2026123105-py3-none-any.whl
WSHA='4fe21704d6ead756e60626dc82f4b175e363747f3e47a8d02db3ed5b30a2a5a8'
printf '%s  %s\n' "$WSHA" "$WHL" | sha256sum -c - || exit 1
python -m pip install --no-index --no-deps "./$WHL" || exit 1
python - <<'PY'
from importlib.metadata import version
from demoncat.runtime.vllm_ascend.worker_extension import (
    DemonCATWorkerExtension,
)
assert version("demoncatpfi") == "0.5.0.dev2026123105"
print(DemonCATWorkerExtension.__module__)
PY
command -v dcat
command -v dcatpfi-registry
```

### 产品目录中各文件的用途

| 文件或目录 | 使用方式 |
| --- | --- |
| wheel | 纯 Python 包。直接使用目标镜像已有的 Torch、vLLM 和 vllm_ascend。 |
| models/ | 按权重族与模型选择一份清单。正式文件及审批摘要一起核对。 |
| tools/ | 生成和检查模型草稿、复核通用停注回执。 |
| cfe/ | 宿主 CFE 段定义和别名映射。容器内的命令行程序由 wheel 安装。 |
| checks/ 与校验文件 | 对照环境、模拟结果和命令对账。记录实机回执时单独归档。 |

命令解析路径必须与当前 Python 安装环境一致。宿主 ELF 与容器内的 dcat 位于不同执行环境。

## 场景 1　选定模型并最小授权

下面使用 Qwen4 W4A8，启动前将 MODEL_DIR 设为实际权重目录。在安装完成的服务终端、产品解压目录中执行。示例只授予一个精准操作。

```bash
umask 077
unset DCAT_CONFIG
HOME=$(mktemp -d) || exit 1
export HOME
export PROFILE=q4
export MODEL_DIR=/models/Qwen4-35B-A3B
python - <<'PY'
from pathlib import Path
import hashlib, json, os
src = Path("models") / (os.environ["PROFILE"] + ".model.json")
cfg = Path.home() / ".config/dcat"
cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
raw = src.read_bytes()
with (cfg / src.name).open("xb") as f:
    f.write(raw)
config = dict(model=src.name, model_sha256=hashlib.sha256(raw).hexdigest(),
              permit=["norm.output_gain"])
with (cfg / "accuracy_injection_precision.json").open("x") as f:
    json.dump(config, f)
print(cfg, config)
PY
printf 'HOME=%s\nPKG=%s\n' "$HOME" "$PKG"
```

### 清单与控制目录

`model_sha256` 是可选的清单完整性校验值。示例显式写入 SHA-256，启动时必须与清单原始字节一致。省略该字段时，加载器直接对同一份字节计算并固定摘要。修改清单后重启实例，显式配置了摘要的还要同步更新。

为服务使用专属控制目录。启动时，当前 UID 拥有的普通控制目录会从 `0755` 收紧至 `0700`，`control.sock` 权限为 `0600`。容器内以 root 运行时可读取宿主 UID 持有且未开放全局写入的配置文件。普通用户仍须检查文件属主和组写、全局写权限。

原生启动参数中保留一次 `--middleware dcatpfi_tools.service_dedicated.Middleware`，业务中间件可一同加载。API 0 在发布启动标记前锁定本代 `lease`，其余前端绑定持锁的启动代。进程异常退出后，可以用同一 HOME 重新启动。只有旧租约空闲且旧套接字不存在或明确拒绝连接时，启动方才会清理失效入口。遇到占用或活监听时，先核对目标服务和用户，勿手工删除在用标记。

### 选择授权范围

`accuracy_injection_precision.json` 的 `permit` 可写单项、按需子集或全部 **46 个精准规范名**。同一份列表可以跨模型复用，并可同时包含 `sampling.repeat_counter` 与 `sampling.exponential_noise`。名称须唯一。省略列表或传入空列表时不签发试验目标。未知拼写会使启动返回 `PRECISION_PERMIT_NAME`。

若希望同时授权两个采样分支，把上方示例的 `permit` 参数替换为以下内容。

```python
permit=["norm.output_gain", "sampling.repeat_counter", "sampling.exponential_noise"]
```

若现场批准全部精准项，可在上方 Python 片段创建 `config` 之前，从同版产品的宿主别名表读取规范名，再将 `permit=approved` 传给 `dict`。

```python
aliases = json.loads(Path("cfe/pfi_aliases.json").read_bytes())["aliases"]
approved = [row["canonical"] for row in aliases if row["line"] == "precision"]
assert len(approved) == len(set(approved)) == 46
```

启动时控制器只为本实例适用、已列入 `permit` 且全秩证据齐备的目标签发 `permit.json`。跨模型项和另一采样器会自动跳过。不要手工修改签发文件。用 `dcat list` 或 `dcatpfi-registry list` 查看实例目录，用 `show` 核对具体读者与授权状态。目录中的候选数可以大于已签发目标数。

例如，V4.1 离线清单选择指数噪声，启动实测 `kernel_override` 对应重复计数器。如果只填写指数噪声，服务可以启动，重复计数器没有授权。若要在两种镜像上使用同一份配置，可在启动前按批准范围同时列出两个规范名。

### 更换模型和操作

使用另一份清单时，先选正确的 PROFILE 和 MODEL_DIR，再在新 HOME 中生成配置。permit 的每一项都应是获批的规范操作。摘要按文件原始字节计算。安装后另行确认实例的实际可用性。

> 记录打印出的 HOME 和 PKG，控制终端要使用相同的目录。保留服务账户和文件权限。

## 场景 1　启动双前端并核对主控

![图 O2　场景 1 操作闭环流程：准入校验、90s 步边界排空、业务触发取证与停注双路径恢复](docs/diagrams/fig7_binding_drain_and_recovery_lifecycle.png)

> **【流程说明：场景 1 标准单代实验与恢复判据】**
> 每次故障实验严格遵循图 O2 的七步闭环：① 校验 `permit` 与子层适用性（不适用或跨线冲突返回 `RC=4` 且 `state_unchanged=true`）；② 经 `0600 control.sock` 协调 `1..N` 个前端与全体 `DP EngineCore` 在步边界排空；③ 全组原子安装钩子或 `64 KiB` 流式写入持久参数；④ 发送真实业务请求触发前向并查询 `hits / changed / 首读者`；⑤ 执行 `clean / disable` 再次排空卸钩，核验全秩 `hooks=0, leases=0, bindings=0, owners=0`；⑥ 临时与缓存项核验本秩 `0 ULP` 并重置缓存，持久项（`#2/#12/#21`）优先执行 `reload_weights()` 在线恢复（若返回 `RC=5` / `HTTP 503` `RESTART_REQUIRED`，必须重启容器恢复权重后再进入下一代测试）。




本例使用 TP2 与两个 API 前端。--api-server-count 可按原生部署取 1 到 N 或使用默认配置。保留默认前缀缓存和异步调度。精准操作使用 eager，关闭投机、图模式和外接共享 KV。

```bash
EXT=demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension
vllm serve "$MODEL_DIR" --served-model-name native --host 127.0.0.1 \
  --port 19869 --tensor-parallel-size 2 --api-server-count 2 \
  --enforce-eager --dtype bfloat16 --quantization ascend \
  --reasoning-parser qwen4 --worker-extension-cls "$EXT" \
  --middleware dcatpfi_tools.service_dedicated.Middleware
```

### 另开控制终端

使用同一 UID、容器和 Python 环境。将 SERVICE_HOME 和 PRODUCT_DIR 设为上一页记录的两个绝对路径。

```bash
unset DCAT_CONFIG
export HOME="$SERVICE_HOME" PKG="$PRODUCT_DIR"
cd "$PKG" || exit 1
stat -c '%a %U %n' "$HOME/.config/dcat/precision/control.sock"
curl -fsS http://127.0.0.1:19869/v1/models
dcat list
dcat show norm.output_gain
dcat list --effects
dcatpfi-registry list --effects
```

### 检查启动结果

确认服务别名 native、端口 19869 与监听用户一致，主控套接字权限 0600。所有 API 前端共享一个主控。普通请求沿原生链路调度。操作切换等待全部 EngineCore 到步边界排空，默认 90 秒。

> 同一实例如有两份配置，现象配置的目标别名、端口须与服务一致。控制连接失败先查主控与所有组，禁止绕过它另发启用。

### V4.1 的有效行与物理行

`_prepare_inputs` 或 `prepare_inputs` 提供本步真实请求跨度。记跨度长度之和为 `n`，外层张量行数为 `m`。每个 DP 副本独立核对 `0 < n ≤ m` 及 TP 组内的行归属。以本秩 3 个有效词元、8 个物理行为例，5 个填充行进入下列不同路径。

| 标准行 | 算子和首读者 | 填充与核验 |
|---|---|---|
| 26 | `hc_pre` → `_forward_attention` → `hc_post` | 注意力返回 3 行或 8 行均取前 3 行。私有残差仅改指定通道的完整头，尾部 5 行和未选列保持原始位模式。 |
| 38 | 本地 BF16 部分和 → TP SUM → `hc_post` | 对物理发送块使用同一 INT8 尺度。分别记录 `valid_changed` 和 `padding_changed`，只有前者大于零才计入命中。 |
| 39 | `wo_b` → `vllm::unquantized_gemm` → TP SUM → `hc_post` | 有效行执行全 K 抵消。私有左操作数的 5 行填充为精确零，右操作数为有限值。保留原生 GEMM 和规约的真实结果。 |

停注后核验所有挂钩已卸除。按本秩写前张量的字节检查恢复，另用同题请求观察输出。填充行不计入业务命中。

## 同题基线、启用、查询与恢复

在场景 1 控制终端执行。按阶段逐段确认退出码，单独记录返回的 JSON_FILE。只有基线有正常正文并完成准入时，才执行启用。

```bash
R=$(mktemp -d)
ALIAS=native
ask() {
  curl -fsS --max-time 300 http://127.0.0.1:19869/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$ALIAS\",\"temperature\":0,\"max_tokens\":1024,
         \"messages\":[{\"role\":\"user\",\"content\":\"写一段关于河流的散文。\"}]}"
}
ask > "$R/baseline.json"
python -m json.tool "$R/baseline.json"
```

### 用 dcat 验证精准归一化

```bash
dcat inject norm.output_gain > "$R/on.json"
ask > "$R/active.json"
dcat query norm.output_gain > "$R/status.json"
dcat clean norm.output_gain > "$R/off.json"
dcat query norm.output_gain > "$R/stopped.json"
# 确认全组停注，才发恢复请求
ask > "$R/recovery.json"
```

启用回执应对应本次目标。活动查询核对真实层、选中请求、首读、改变次数与失败计数。中间步骤异常也要做同代清理。核对停止回执和恢复请求后再切换。

> 回复内容、推理字段、finish_reason 和输出长度分开保存。控制动作已成功、张量已改变、最终文本可见是三个不同结论。

## 双入口与同实例切换

| 目标 | 容器 dcat | 容器 dcatpfi-registry |
| --- | --- | --- |
| 发现精准 | dcat list | dcatpfi-registry list |
| 发现通用 | dcat list --effects | dcatpfi-registry list --effects |
| 启用 | dcat inject NAME | dcatpfi-registry enable NAME |
| 活动查询 | dcat query NAME | dcatpfi-registry status NAME |
| 停注 | dcat clean NAME | dcatpfi-registry disable NAME |

### 接着用 registry 入口验证通用复读

场景 1 保留刚才的 ask 函数和 native 别名。先核对上一代已经停止。为新一代使用独立目录，在启用前确认文本中没有复读。

```bash
R=$(mktemp -d) || exit 1
ask > "$R/baseline.json"
dcatpfi-registry enable effect.repeat > "$R/on.json"
ask > "$R/active.json"
dcatpfi-registry status effect.repeat > "$R/status.json"
dcatpfi-registry disable effect.repeat > "$R/off.json"
dcatpfi-registry status effect.repeat > "$R/stopped.json"
# 确认全组停注
ask > "$R/recovery.json"
```

### 反向切换

确认 hooks 归零，再以新的 R 执行精准归一化实验。验收两个入口时，每种入口独立运行启用、查询与清理。不同代的回执分开归档。

> 服务空闲时可直接切换。若出现互斥回执，先定位当前持有者，执行同代清理与核对。

## 场景 3　保留图模式和线性投机

只需通用现象时，使用独立私有 HOME 和空闲端口。开发接口仅在隔离的回环地址开放。无需精准配置和 Middleware。下面保留 Qwen4 的三词元 MTP。

```bash
umask 077
unset DCAT_CONFIG
HOME=$(mktemp -d) || exit 1
export HOME VLLM_SERVER_DEV_MODE=1
export MODEL_DIR=/models/Qwen4-35B-A3B
mkdir -p "$HOME/.config/dcat"
cat > "$HOME/.config/dcat/accuracy_injection_effects.json" <<'JSON'
{
  "default":{"model":"acceptance","port":19869},
  "effects":{"effect.repeat":{"scope":"auto","level":"high"}}
}
JSON
printf 'HOME=%s\nPKG=%s\n' "$HOME" "$PKG"
EXT=demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension
vllm serve "$MODEL_DIR" --served-model-name acceptance --host 127.0.0.1 \
  --port 19869 --tensor-parallel-size 2 --dtype bfloat16 \
  --quantization ascend --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --worker-extension-cls "$EXT" > "$HOME/effects-server.log" 2>&1
```

### 适配其他图与投机配置

按模型保持已经验证的 ACLGraph、MTP、DFlash 或 DSpark 参数。检查线性草稿长度与实际接受词元。对原生需要的连接器先核实兼容路径，精准实验使用隔离的本地缓存。

### 连接现象控制面

同账户控制终端同步本实例 HOME 和 PKG，unset DCAT_CONFIG，导出 VLLM_SERVER_DEV_MODE=1。进入 PKG 后执行 dcat list --effects。控制连接使用回环 /collective_rpc。

## 场景 3　复核全部参与组

复用同题请求函数，将 ALIAS 设为 acceptance。为本次实验取得新的 R，并先发基线。逐步核实回执，0 表示正常确认，3 表示只见首组。返回其他值时先判断是否需要补偿清理。

```bash
ALIAS=acceptance
R=$(mktemp -d) || exit 1
ask > "$R/baseline.json"
capture() {
  local file="$1" rc
  shift
  if "$@" > "$R/$file.json"; then rc=0; else rc=$?; fi
  printf '%s RC=%s\n' "$file" "$rc" >> "$R/exit.log"
  cat "$R/$file.json"
  return "$rc"
}
capture on dcat inject effect.repeat
# 核对 on 与 exit.log 后发实际请求
ask > "$R/active.json"
capture status dcat query effect.repeat
capture off dcat clean effect.repeat
capture stopped dcat query effect.repeat
```

### 仅见首组时合并日志

下面是独立的 DP2×TP1 示例。--groups 取自本次实际逻辑秩。合并同一启动代所有 Worker 的 DCAT_EFFECT_RECEIPT 日志。

```bash
python tools/effect_receipts.py --model acceptance --groups '[[0],[1]]' \
  --log "$HOME/effects-server.log" --confirm-port 19869 \
  "$R/on.json" "$R/status.json" "$R/off.json" "$R/stopped.json"
```

> 检查 generation、boot 与每组回执。部分可见的停注要求 verification=all_groups、all_hooks_removed=true、stop_acknowledged=true。确认后复测，缺组时继续查日志。

## 保护思考、工具与正文边界

| 通用操作 | 作用位置 | 如何核验 |
| --- | --- | --- |
| effect.repeat | 从已生成片段找可续词，在合法候选上补充分数并控制分差。 | 用长段落比较循环长度、连续重复次数和正文范围。 |
| effect.garbled | 改变合法内容词元的竞争分布，保留原生停止条件和通道边界。 | 观察碎片、替换符及语义断裂。单纯截断需单独统计。 |
| effect.rare_char | 按 tokenizer 筛出可逆的单词元汉字，排除近期已经使用的候选。 | 分别核对入池、加分、原生选中与最终文本出现。 |
| effect.output_degrade | 重排头部四个候选的竞争关系，保留第五名的边界。 | 固定采样配置，用有参考答案或格式约束的问题做前后对照。 |
| effect.script_mix | 结合汉字上下文，在合法边界提高异文候选得分。 | 按文字类别统计正文中的混写，核对工具参数没有改写。 |
| effect.script_mix.hangul | 在符合条件的续写位置选择韩文候选。 | 比较韩文字符数量和位置，排除原文已有内容。 |
| effect.script_mix.cyrillic | 使用当前词表内的西里尔文字候选参与竞争。 | 分别检查候选、选中 ID 与正文字符。 |
| effect.nan | 在采样边界构造真实 NaN，作用域固定为 generation。 | 检查非有限计数、原生响应和卸钩。投机路径先做只读能力预检。 |

### 范围与强度

在现象配置中设置 scope 和 level。auto 使用 Recipient 或 PairedTag 追踪已确认的正文边界，保护可识别的思考和工具。无可识别协议、MRv1 或裸生成采用 generation。body 要求可识别正文，缺失时核查 EFFECT_BODY_UNAVAILABLE。有限操作可选 low、medium、high。

### NaN 诊断

effect.nan 固定使用 generation。投机实例默认只读预检，返回 4 且不留活动状态。经批准且当前采样器有可观测目标读者时，服务端配置顶层可设 allow_speculative_nan=true。核对异常值与全部秩清理。

正文未出现同样的文本症状时，查候选分差、分片归属、真实接受前缀和词元序列。

## 选定目标与验证真实载荷

选择故障前先看 permit、模型清单和实例发现的交集。层号从 0 开始。module-glob 要加引号，以免宿主 shell 提前展开。

### 完整 Muse 的多点操作示例

```bash
dcatpfi-registry enable norm.output_gain --layers 0-51 \
  --module-glob '*.self_attn.qk_norm'
# 实际发请求并保存响应
dcatpfi-registry status norm.output_gain
dcatpfi-registry disable norm.output_gain
dcatpfi-registry status norm.output_gain
```

### 不同操作需要不同的请求

| 载荷 | 要保留的条件 | 不命中时先查 |
| --- | --- | --- |
| 图文 | 真实图像进入 /v1/chat/completions，检查首次 Prefill。 | 确认编码塔执行、图像网格和编码缓存已失效。 |
| 合批 | 同一步 num_reqs 至少为 2，并保存有效行 spans。 | 并发请求是否实际进入同一步，填充是否排除。 |
| 随机采样 | 使用非贪心请求，记录温度、种子和实际采样器。 | 指数噪声和重复计数分支由实例择一。 |
| 长序列 | 保留分词后长度、块表、每步调度量和读到的历史。 | 对照短请求，判断算子是否走到有效页宽分支。 |
| 专家容量 | 核实融合配置、真实派发和合并位置。 | 融合核未暴露源时核对预期拒绝，查其他可用操作。 |

> 模块筛选仅在已经发现的集合中生效。归一化、投影、分页池及专家通信按各自声明的作用范围验收。

## 持久权重如何恢复

第 2、12、21 行须由精准配置显式授权具体操作。确认权重加载源、部署重启权限和可用维护窗口，留存变更前的各秩摘要。

| 对象 | 操作检查 | 回执核验 |
| --- | --- | --- |
| 第 2 行　权重码 | 核对量化格式、投影层与物理分片。 | 比较变更前后摘要和真实读取，确认尺度保持。 |
| 第 12 行　词表 | 核对有效词行、共享嵌入与填充行。 | 确认本秩所有者和未选行，检查共同可见的输入嵌入。 |
| 第 21 行　尺度与专家码 | 核实原始尺度、派生副本及独立操作许可。 | 查实际计算使用的副本与重载后的摘要。 |

### 写入和开流

排空后按物理存储去重，以 64 KiB 流式原址写入。snapshot_bytes_held=0 表示没有保留原权重快照。框架重载仍需要内存和实际的权重 I/O。

### 停注和复测

等待全组排空与卸钩，由 Worker 在原生配置上下文调用 reload_weights()。重载用时取决于介质和模型，不受 90 秒步边界排空时限约束。等待期间不要重复停注。

### 通过的判据

跨秩对齐离散结构、参与者与阶段。恢复应逐秩核对本地数据 0 ULP、原字节和派生副本，确认缓存处理与 hooks 归零。全组确认后再复测。

> 重载不支持、失败或结果无法证明时，维持全前端 HTTP 503 隔离。RESTART_REQUIRED 须重启并核对正常基线。

## ToolRepository 的同级目录部署

产品 0.5.0.dev2026123105 的宿主入口是 DemonCAT ELF。在 dcat/ 目录运行，按 pfi_* 短名选段。容器里的 dcat 和 dcatpfi-registry 由同一个 wheel 提供。

```text
material/cfe/common/aarch64/
  dcat/
    dcat
    cfe.cnf
  precision_fi/
    dcatpfi-registry
    pfi_aliases.json
```

宿主转发程序由部署方维护，固定指向指定服务容器。将核验过的 PFI 段并入宿主配置，保留其他业务段，确保每个 PFI 段仅出现一次。将同版别名表放在转发入口旁。

### 验证静态文件与运行时导出

```bash
OUT=$(mktemp -d) || exit 1
dcatpfi-registry export-cfe --format sibling --output "$OUT/new-cfe"
cmp "$PKG/cfe/cfe.cnf" "$OUT/new-cfe/cfe.cnf" || exit 1
cmp "$PKG/cfe/pfi_aliases.json" "$OUT/new-cfe/pfi_aliases.json" || exit 1
# 另在已连接场景 1 实例的环境核对实际精准目录
dcatpfi-registry export-cfe --paired-field --output "$OUT/commands"
```

PKG 是已验证的产品解压目录绝对路径。静态 sibling 输出两条线的 54 段。--paired-field 按当前实例生成精准目录，第 24 行选择实际采样器。

> 宿主段名匹配 pfi_[a-z0-9_]{1,25}，全长最多 29 字符。按别名表逐字使用，保留摘要后缀。

### 宿主如何区分命令、适用性和授权

静态宿主段描述命令语法。场景 1 的 `permit` 可列出单项、子集或全部 46 个精准规范名，允许同时列出两个采样器。宿主应透传规范名、退出码与完整的 `JSON_FILE=` 行。不要把 `pfi_*` 短名、兼容别名或 8 个 `effect.*` 名称写进精准授权列表。

| 现场操作 | 应核对的回执 |
| --- | --- |
| 查询清单中缺少的角色或当前拓扑不适用的正式项 | `show` 返回 `supported=false` 和 `reason`，例如 `PCP_NOT_ENABLED`。 |
| 对该项执行 `inject / enable` | `RC=4`，`SERVICE_ITEM_INAPPLICABLE`。查看 `reason`，核对清单与并行配置。 |
| 显式指定与实例不符的采样器 | `RC=4`，`SERVICE_SAMPLER_MISMATCH`。`applicable_command` 给出当前采样命令，仍需核对授权。 |
| 对未激活且名称不匹配的普通项执行 `query / status` 或 `clean / disable` | `RC=4`，`B3_NAMED_ACTIVE_RECIPE_MISMATCH`。保留当前活动项与代号。 |

以上拒绝均带 `state_unchanged=true`。未知拼写返回 `RC=4` 和 `B3_UNKNOWN_PUBLIC_NAME`。在终端交互时回执路径显示为“详情”，由脚本捕获标准输出时显示为 `JSON_FILE=`。

### 控制通道失败时如何处理

传输错误的回执含 `control_transport_error=true`。在 `JSON_FILE` 中先看传输阶段，再决定能否重试。

| 实际请求阶段 | 回执 | 现场操作 |
|---|---|---|
| `list`、`show`、`query / status` 读取失败，包括命名停注的状态预查 | `RC=4`，`state_unchanged=true` | 核对原服务的用户、HOME、配置路径及套接字。静态校验旧命令时，`SERVICE_LOCAL_SOCKET_REQUIRED` 表示缺少服务地址。 |
| `inject / enable` 或 `clean / disable` 在 `sendall` 完成前失败 | `RC=4`，`state_unchanged=true` | 检查私有目录权限、套接字属主、请求长度及连接。修正后再执行。 |
| 变更请求已发送，回包截断、格式无效或连接中断 | `RC=5`，`status_unknown=true` | 保留回执，先运行 `dcatpfi-registry status` 核对同一启动代、目标和活动状态，再决定后续操作。不要盲目重复变更。 |

`state_unchanged=true` 只说明本次请求未改变状态。若服务明确返回 `RESTART_REQUIRED`，按权重恢复流程保持隔离并重启实例。

## 宿主动作如何进入服务容器

以下是可直接从 cfe.cnf 对照的一个段。相对路径以宿主 dcat/ 为工作目录。

```ini
[pfi_norm_output_gain]
mechanism = norm.output_gain
+ = ../precision_fi/dcatpfi-registry enable norm.output_gain
? = ../precision_fi/dcatpfi-registry status norm.output_gain
- = ../precision_fi/dcatpfi-registry disable norm.output_gain
```

### 转发程序的调用约定

只接受两个位置参数。verb 必须为 enable、status、disable 三者之一。第二个参数与 pfi_aliases.json 中的 canonical 或 alias 精确匹配，转为规范名。容器标识来自受控配置。

```bash
docker exec -i "$container_id" dcatpfi-registry "$verb" "$mechanism"
```

示例要求容器默认环境与服务的 UID、HOME 和 DCAT_CONFIG 相符。透传 stdout、stderr 和退出码。JSON_FILE 指向容器内记录，按现场归档要求留存。禁止拼接 shell 命令、模糊匹配实例或吞掉非零退出码。

### 宿主验收

在同一实例确认精准许可包含 norm.output_gain。分别给归一化与 effect.repeat 执行 +、业务请求、?、- 和停止查询。前一项完全清理后再开始下一项。核对基线、活动、恢复与容器命令的返回值。

> 黄区 87 打包态实机签认通过。54 段、162 条动作及 export-cfe 对账一致，归一化命中 1,664 次，复读生效并在 clean 后恢复。冒烟命令均为 RC=0。

## 宿主动作与 CLI 兼容输入

| 计量对象 | 数量 | 怎样使用 |
| --- | --- | --- |
| 标准机理 | 41 行 | 在线推理覆盖 35/35 行。第 1、4、5、25、29、36 行由独立任务验证。 |
| 精准操作 | 45 个 | 同一机理可有多个实现。按模型的实际子层和首读者选择。 |
| 精准宿主段 | 46 个 | 第 24 行在静态表保留两种采样算法的名称。每个实例择一。 |
| 通用现象 | 8 个 | 7 项有限操作与 1 项 NaN 诊断，共享采样边界。 |
| 宿主命令 | 54 段 | 每段有启用、查询和停注动作，共 162 条。7 个兼容输入只在 CLI 解析。 |

### 宿主别名与容器命令如何解析

cfe.cnf 的每段使用一个精确的 pfi_* 名称，动作参数使用规范名。dcatpfi-registry 可直接解析下列兼容输入，服务许可、RPC 与回执仍使用规范名。

| 可接受的 CLI 输入 | 规范操作 |
| --- | --- |
| pfi_op_input_precision | vision.operand_quant |
| pfi_act_fake_requant | quant.activation_requant |
| pfi_act_faulty_requant | quant.activation_requant |
| pfi_w_faulty_requant | weight.requant_bias |
| pfi_kv_rope_quant_loss | kv.key_quant.int4.token_post |
| pfi_kv_update_misdirect | kv.misdirect.in_block |
| pfi_op_exponential | sampling.exponential_noise |

> 第 24 行只有一个运行槽位。静态导出给出两种名称，按实例导出根据当前采样器择一。兼容输入不单独建段。

## 宿主命令表　1 至 18

按静态配置顺序列出。操作列为发往容器的精确参数，段名中的摘要后缀必须完整保留。

| 归属 | 宿主段名 | 规范操作 |
| --- | --- | --- |
| 通用 | pfi_effect_repeat | effect.repeat |
| 通用 | pfi_effect_garbled | effect.garbled |
| 通用 | pfi_effect_rare_char | effect.rare_char |
| 通用 | pfi_effect_output_degrade | effect.output_degrade |
| 通用 | pfi_effect_script_mix | effect.script_mix |
| 通用 | pfi_effect_script_hangul | effect.script_mix.hangul |
| 通用 | pfi_effect_script_cyrillic | effect.script_mix.cyrillic |
| 通用 | pfi_effect_nan | effect.nan |
| 3 | pfi_activation_swigl_614edeaf | activation.swiglu_precision |
| 27 | pfi_attn_alias_write_loss | attention.alias_write_loss |
| 28 | pfi_attn_denom_proxy | attention.denominator_proxy |
| 26 | pfi_attention_destin_fdc252f5 | attention.destination_misdirect |
| 33 | pfi_attn_blocksize_tiling | attention.paged_blocksize_tiling |
| 35 | pfi_attn_query_shape_tiling | attention.query_shape_tiling |
| 38 | pfi_comm_allreduce_q_fbda6ca2 | comm.allreduce_quant.entry |
| 14 | pfi_kv_key_quant_int4_8e7b7d | kv.key_quant.int4.token_post |
| 40 | pfi_kv_misdirect_in_block | kv.misdirect.in_block |
| 41 | pfi_kv_tail_corrupt | kv.tail_corruption |

每段的 +、?、- 分别调用 enable、status、disable。三条动作的完整参数见《宿主54项与A5模拟速查.csv》。

## 宿主命令表　19 至 36

按静态配置顺序列出。操作列为发往容器的精确参数，段名中的摘要后缀必须完整保留。

| 归属 | 宿主段名 | 规范操作 |
| --- | --- | --- |
| 19 | pfi_lm_head_accumula_be1655f3 | lm_head.accumulation_precision |
| 12 | pfi_lm_head_vocabula_b585f578 | lm_head.vocabulary_collapse |
| 39 | pfi_matmul_accumulation_range | matmul.accumulation_range |
| 34 | pfi_matmul_fused_cast | matmul.fused_cast_boundary |
| 7 | pfi_mlp_contribution_loss | mlp.contribution_loss |
| 7 | pfi_moe_expert_overflow | moe.expert_overflow |
| 13 | pfi_moe_router_round | moe.router_round |
| 18 | pfi_norm_output_gain | norm.output_gain |
| 18 | pfi_norm_split_reduce | norm.split_reduce |
| 30 | pfi_norm_variance_over | norm.variance_over |
| 30 | pfi_norm_variance_under | norm.variance_under |
| 8 | pfi_pcp_restore_padding | pcp.restore_padding |
| 23 | pfi_proj_fp16_overflow | projection.fp16_overflow |
| 20 | pfi_proj_in_buffer_swap | projection.input_buffer_swap |
| 20 | pfi_proj_in_fp16_cast | projection.input_fp16_cast |
| 23 | pfi_projection_nonfinite | projection.nonfinite |
| 11 | pfi_quant_activation_requant | quant.activation_requant |
| 15 | pfi_quant_batch_scal_8de01d8b | quant.batch_scale_crowding |

每段的 +、?、- 分别调用 enable、status、disable。三条动作的完整参数见《宿主54项与A5模拟速查.csv》。

## 宿主命令表　37 至 54

按静态配置顺序列出。操作列为发往容器的精确参数，段名中的摘要后缀必须完整保留。

| 归属 | 宿主段名 | 规范操作 |
| --- | --- | --- |
| 31 | pfi_quant_early_dequant | quant.early_dequant |
| 31 | pfi_quant_previous_t_61a16aae | quant.previous_token_scale |
| 37 | pfi_quant_rounding_bias | quant.rounding_bias |
| 9 | pfi_quant_saturation | quant.saturation |
| 10 | pfi_quant_scale_overestimate | quant.scale_overestimate |
| 31 | pfi_quant_scale_tran_3e4f6207 | quant.scale_transfer_corruption |
| 22 | pfi_rope_offset_wraparound | rope.offset_wraparound |
| 6 | pfi_rope_position_clip | rope.position_clip |
| 22 | pfi_rope_position_row_swap | rope.position_row_swap |
| 24 | pfi_sampling_exp_noise | sampling.exponential_noise |
| 24 | pfi_sampling_repeat_counter | sampling.repeat_counter |
| 16 | pfi_vision_compute_precision | vision.compute_precision |
| 20 | pfi_vision_image_previous | vision.image_previous |
| 32 | pfi_vision_input_quant | vision.input_quant |
| 20 | pfi_vision_operand_quant | vision.operand_quant |
| 17 | pfi_vision_spatial_padding | vision.spatial_padding |
| 2 | pfi_weight_rq_bias | weight.requant_bias |
| 21 | pfi_weight_scale_corruption | weight.scale_corruption |

每段的 +、?、- 分别调用 enable、status、disable。三条动作的完整参数见《宿主54项与A5模拟速查.csv》。

## 从异常回执定位到处理动作

| 看到的现象 | 先确认 | 下一步 |
| --- | --- | --- |
| 找不到主控 | 账户、HOME、配置、监听地址、主控成员。 | 恢复原实例控制通路，核对全组注册。 |
| 没有可用目标 | permit、实际清单、量化子层、层号与首读者。 | 复查发现明细。仅对满足契约的操作启用。 |
| 已启用但命中为 0 | 载荷、分支、缓存和有效跨度。 | 保留未命中原因，再用可触发的同题样本验证。 |
| 首差异靠后 | 图像是否进塔、是否首次 Prefill、统计量是否同值。 | 比较实际函数输入和模块输出，必要时逐元素核验。 |
| 业务返回 400 | 请求是否要求序列化非有限 logprobs。 | 先查活动和清理回执，复测省略 logprobs。 |
| 仅见首组 | 同一代回执及组拓扑。 | 合并全部 Worker 日志，确认全组卸钩与停止。 |
| 停注仍为 503 | 逐秩恢复、重载错误、残留挂钩。 | 保持隔离。按重启要求恢复服务并核对基线。 |

### 交接前最后核对

按实例保存镜像、权重、模型清单摘要、服务命令、入口和授权范围。按操作代保存原始回执与请求、有效行、真实命中、各秩错误和清理结果。跨前端检查业务可用性。涉及敏感输入时按现场权限归档。

> 区分业务成功、有效改变、预期拒绝、清理成功和重启隔离。交接记录应能逐项回答这些问题。

## 用已有适配器接入新模型

新模型具有现成的运算语义和可观测首读者时，只需提供一份 dcat.model.1 清单。先取目标镜像的模型元数据，在已核验的解压目录执行下列命令。MODEL_DIR 指向可信的模型目录。

```bash
R=$(mktemp -d) || exit 1
SITE="$R/site"
python -m pip install --no-index --no-deps --target "$SITE" \
  ./demoncatpfi-0.5.0.dev2026123105-py3-none-any.whl
python -I -B tools/model_manifest --site "$SITE" draft "$MODEL_DIR" \
  --profile lab_dense --output "$R/lab.model.json" \
  --report "$R/draft.json"
```

### 逐项复核草稿

| 输入 | 复核要点 |
| --- | --- |
| 配置与权重头 | 确认架构、层根、量化族、打包方向和形状。可信模块树可用 --modules 提供。多候选时逐一核实。 |
| 视觉入口 | 仅根据 vision_config 与视觉补丁层推断。二维为 patch_linear，四维为 conv2d_patch，五维为 conv3d_patch。检查入口、网格与首读者。 |
| 角色声明 | 核对全部 18 个键，按实际子层选择已注册适配器。未提供的算子保留明确的不可用状态。 |
| 运行恢复 | 检查共享词表、KV 归属、通信分支及可重载能力。生成清单不授予写权限。 |

### 检查审批后的文件

```bash
python -I -B tools/model_manifest --site "$SITE" check \
  "$R/lab.model.json" --expected-sha256 "$APPROVED_SHA256" \
  --metadata "$MODEL_DIR" --report "$R/check.json"
```

APPROVED_SHA256 来自已复核清单。输出文件应尚不存在。先只读发现，再授权一个可观测操作，验证本次命中、消费与清理。缺少真实分支时由开发者补共享适配器。

## 模型清单、镜像与硬件的验证范围

五份正式清单位于 models/，文件名为下表标识加 .model.json。六组 A2/A3 无卡预检解析出相同数量的方案候选。实例发现还要满足运行参数、读边、有效行和授权条件。

| 正式清单 | 模型及路径 | 候选数 | 运行时确认 |
| --- | --- | --- | --- |
| q4 | Qwen4 W4A8 | 42 | 核对动态量化分支、QSA 分页、GDN 状态及视觉卷积。 |
| q4_bf16 | Qwen4 BF16 | 32 | 核对浮点投影、专家和视觉入口。仅整数量化码类操作要求量化子层。 |
| v41 | DeepSeek V4.1-Flash W4A8 | 43 | 检查 MLA 联合布局、逻辑专家和实际通信分支。 |
| muse15_bf16 | Muse Glimmer 1.5 BF16 | 30 | 区分全局 FIA 和局部注意力，视觉线性首读为 ln_pre。 |
| muse15_w8a8 | Muse Glimmer 1.5 W8A8 | 40 | 按目标投影核验码域、尺度与偏移，结合分页 KV。 |

### 0.32 和 0.35 如何共用一份清单

读取实际 vLLM 与 vllm_ascend 的源码签名和 patch 覆写链。识别当前 Runner、投影方法、采样器、硬件能力及通信拓扑。元数据摘要用于审计。加载器从清单原始字节计算并固定摘要。若配置提供 `model_sha256`，该值必须与计算结果一致。

### A5 覆盖到什么程度

三组无卡模拟分别执行 88、88 和 120 个周期，共 296 例，涉及 17 个操作。模拟包含 MXFP8、MXFP4、动态 FP8、低精缓存与注意力、专家通信及局部规约。物理 A5 执行次数为 0，设备到货后还需核验真实核、性能与恢复。

| 核验类型 | 镜像或镜像组 | 回执 |
| --- | --- | --- |
| 无卡预检 | 0.32、0.35、Qwen4 专用镜像，各覆盖 A2 与 A3 | 6 组，均有五份清单的候选。 |
| A5 模拟 | v0.30.0.post2-a5 | 88 个周期 |
| A5 模拟 | v0.32.0rc1-a5 | 88 个周期 |
| A5 模拟 | v0.35.0rc1-a5 | 120 个周期 |

依据为正式清单、checks/preflight.json 与 checks/a5.json。候选数、模拟周期和实机通过数分别计量。

## DeepSeek V4.1 的专家路由与容量

黄区 87 实机签认。DeepSeek V4.1-Flash-1214-w4a8 运行于 die 8 至 15，镜像 v0.35.0rc1-a3，DP2×TP4 / EP8。原生双前端 api_server_count=2，保留默认前缀缓存与异步调度。

### 融合 MegaMoE 验收通过 34/34 项

| 操作 | 实测与判据 |
| --- | --- |
| 第 13 行　路由舍入 | enable_fused_mc2=2。双入口命中 40/40，8 个秩均记录 cann_mega_moe 首读。 |
| 第 7 行　专家容量 | 8 秩按预期返回 FUSED_SOURCE_UNEXPOSED，业务 HTTP 200。该项验证容量读边在融合核内，未计作容量注入命中。 |
| 第 2 行　整数权重 | pfi_weight_rq_bias 以 64 KiB 流式写入，snapshot_bytes_held=0。停注时双前端均返回 HTTP 503，RESTART_REQUIRED 隔离通过。 |

### 非融合 AlltoAllV 与 MC2 两条分支均通过

enable_fused_mc2=0。表中两列使用改变次数 / 调用次数，最右列相加的是有效命中次数。两种命令端均得到 failed=0、rejected=0。

| 操作 | 入口 | AlltoAllV | MC2 | 总命中 |
| --- | --- | --- | --- | --- |
| 专家容量 | dcat | 40/40 | 65/142 | 105 |
| 专家容量 | dcatpfi-registry | 32/34 | 71/122 | 103 |
| 路由舍入 | dcat | 16/16 | 36/36 | 52 |
| 路由舍入 | dcatpfi-registry | 24/24 | 30/30 | 54 |

容量操作 moe.expert_overflow 的 AlltoAllV 回执包含 non_self_inverse.witness。dcat 的 MC2 组在 16 并发解码下调用 142 次，65 次发生改变。容量清理 recovery_proven=true。路由操作 moe.router_round 与容量操作停注后均为 8 秩归零。

数据来源为黄区 87 实机正式签认。原始回执归档于黄区隔离验收机。

## Muse 全权重与宿主打包态签认

黄区 87 实机签认。Muse Glimmer 1.5 30B BF16 全部 52 层运行于 die 8 至 11，v0.32.0rc1-a3，TP4，每秩 8Q 对 1KV。使用双 API 前端，保留 prefix-caching、async-scheduling 和 chunked-prefill。30/30 项全部通过。

### 第 33 行的全局 FIA 页宽对照

| 请求 | 实际观察 | 如何解释 |
| --- | --- | --- |
| 3,500 token | 原页宽与对照结果相同，正常跳过。 | 保留同值记录，不人为添加扰动。 |
| 4,801 token 与 8 步解码 | dcat 命中 241 次，dcatpfi-registry 命中 248 次。 | 检查两组独立回执。failed=0，rejected=0，停注后 4 秩归零。 |
| 全局层覆盖 | 第 3、7、11、15、19、23、27、31、35、39、43、47、51 层。 | 13/13 个全局 FIA 层全部命中。层数和调用次数分别统计。 |

### 第 12 行在 A3 在线重载

lm_head.vocabulary_collapse 的 snapshot_bytes_held=0，按 64 KiB 原址写入。停注调用原生 reload_weights() 成功，disable_rc=0。另有第 14、28、40、41 行分页操作与第 35 行查询分段均通过。

### 通用操作与跨线互斥

effect.repeat 与 effect.nan 分别完成启用、采样、清理与同实例切换。活跃期间跨线互斥，全组确认停注后可再次选择操作。

### ToolRepository 场景 1 打包态冒烟

宿主 dcat 与 precision_fi 采用同级布局。54 段、162 条动作静态对账及 export-cfe 对账通过。norm.output_gain 命中 1,664 次，effect.repeat 复读生效并在 clean 后恢复，冒烟动作均为 RC=0。

数据来源为黄区 87 实机正式签认。原始模型与宿主回执归档于黄区隔离验收机。

## 图像请求如何通过真实视觉投影

124 实机使用原生 /v1/chat/completions 图文请求，在默认、显式单前端及双前端配置下保留前缀缓存和异步调度。同一步合批最多记录 4 个请求，覆盖容器与宿主入口。

| 模型 | 投影 | 窗口 | 精准闭环 | 逐秩命中 | 聊天 HTTP 200 |
| --- | --- | --- | --- | --- | --- |
| Qwen4 W4A8 全权重 | Conv3d | 6 | 16 | 86 | 101 |
| Muse BF16 八层样板 | Linear | 1 | 4 | 42 | 33 |
| 总计 | 两类入口 | 7 | 20 | 128 | 134 |

失败、拒绝和清理后残留挂钩均为 0。命中按参与秩求和，聊天成功按响应计数。Muse 线性入口没有卷积填充操作。四维 Conv2d 另在 CPU 上完成真实 msProbe 观测。

### 真实操作数与首读者

| 输入 | 投影调用 | 下一处读取 |
| --- | --- | --- |
| 二维或单批三维 | F.linear 使用补丁矩阵和本次权重、偏置。 | Muse 的 vision_encoder.conv1_linear 由 ln_pre 读取。 |
| 四维 NCHW | F.conv2d 保留通道、步幅、分组及输出网格。 | 按清单读取位置加法或首个视觉归一化。 |
| 五维 NCTHW | F.conv3d 在实际空间网格上读取补丁，保留时间轴。 | Qwen4 的 visual.patch_embed.proj 先由 visual.position_add 消费。 |

### msProbe 的透明观测

可配合 L0、L1 或 mix。模块边界保留原输入与持久参数，函数边界记录本次实际操作数。输出恢复到入口 dtype。仅凭模块参数不变无法排除函数实参改变。核对真实图片、编码缓存和首次 Prefill。

数据来自 matrix.csv、cycles.csv 和 checks/conv2d-msprobe.json。两类服务样本与独立 CPU 验证分列。
