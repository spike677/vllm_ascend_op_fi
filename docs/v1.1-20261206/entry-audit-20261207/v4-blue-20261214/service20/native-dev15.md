# 隔离实例的原生启动、只读发现和定向试验

当前记录对应开发制品 `0.5.0.dev2026121604`。在已获授权的隔离副本中使用。适用性、实测和发布状态见[交付索引](README.md)。不要在旧覆盖包环境中叠装。保留镜像原有的 CANN 路径（含 `acl.rt`），移除自行加入的源码库和开发工具路径。

| 目标 | 基础镜像 | 所需身份及待核项 |
|---|---|---|
| Qwen4 A2 | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b` | 蓝区 910B4 TP2 真实权重。现场另核 910B3、模型、有效参数、QSA 分派 |
| Qwen4 A3 | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3` | 专用 ARM64 镜像，现场另核硬件、分片和融合算子 |
| DeepSeek V4.1 A3 | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3` | 现场核 TP8/EP8、V1、真实权重及闭源路径。本次使用容量 8 的蓝区 TP2/EP2 小样验证，完整权重由现场确认 |

本版在两个独立的 A2 验证副本中核对第 14、40 行。V4.1 小样另核第 15 行。每次只启动一个实例，执行对应模型一节。两个模型的目标和消费方式如下。

### Qwen4 真实权重，独立 K 2.0.0

| 库行 | 公开名 | 合格调用 |
|---|---|---|
|14|`kv.key_quant.int4.token_post`|在主缓存写入前量化旋转后的 K，下一步由稀疏注意力读到该 K|
|40|`kv.misdirect.in_block`|同页连续三步，先保留前一 K，再让新 K 错写前槽，最后核对两槽均可读。V 保持原序|

### V4.1 小样，联合 KV 2.1.0 和别名写入 2.0.0

| 库行 | 公开名 | 合格调用 |
|---|---|---|
|15|`attention.alias_write_loss`|真实原地旋转更新私有副本，发布者保持原始内容，MLA 读到原视图|
|14|`kv.key_quant.int4.token_post`|未压缩 SWA 只量化每行旋转后缀，下一步读取。前 448 维不变，后 64 维可能同时影响评分和值|
|40|`kv.misdirect.in_block`|用同请求前一行初始化新槽，实际 scatter 将联合 KV 错写到前一槽，后续查询覆盖两槽。对调同时可见的两行时，回答可能不变|

## 核对原始部署

在目标宿主先核对对应容器的实际镜像配置 ID。下列名字由部署方填入当前实例的容器名。仅在独立验证副本安装产品。不要把路径、并行方式、端口、请求内容或私有启动参数回传到公开仓库。

```bash
docker inspect --format '{{.Config.Image}} {{.Image}}' "$container"
```

| 环境 | 本次比较用的 Linux ARM64 镜像配置 ID |
|---|---|
| Qwen4 A2 | `sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7` |
| Qwen4 A3 | `sha256:c2e4c4ea65808d9eca20df82660abedc4256c75f794a438ce92eb91f6dc09f49` |
| V4.1 A3 | `sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c` |
| V4.1 A2 开发小样 | `sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1` |

保留原始部署命令，先在不安装 wheel 的副本上执行原命令和基线请求。下面的蓝区服务命令去掉最后的 `--worker-extension-cls` 和 `--middleware` 两组选项及其取值，即为对应的原命令。保留原镜像已有插件。扩展空闲时复查相同请求、流式关闭、取消、启动和退出记录。镜像名相同仍须核对实际 ID、硬件、模型制品、有效参数和每个 Worker 的分片。现场不同的组合先做[独立只读发现](../upgrade19/)，无需为了普查预先开启故障。

四份镜像预检分别见 [Qwen4 A2](tp8-q2-dev15.json)、[Qwen4 A3](tp8-q3-dev15.json)、[DeepSeek V4.1 A2](tp8-v2-dev15.json) 和 [DeepSeek V4.1 A3](tp8-v3-dev15.json)。镜像内检查使用安装制品，无设备。八进程 CPU 验证使用模拟张量，TP8 与 TP8/EP8 的设备行为待现场核对。保留 eager、单控制器和单 API 服务。两份历史验证包只供环境准备与独立只读普查，不与本版混装。

## 准备环境

在对应镜像已有的 vLLM、PyTorch、torch_npu 和 CANN 环境安装。保留原业务参数和镜像插件，只添加已审查的 Worker 扩展及位于现有中间件列表末尾的管理中间件。要求 eager、单 API 进程和独立管理目录。已有其他 Worker 扩展时先检查组合，不能直接覆盖。原业务 IP、端口和请求鉴权保持原样。

```bash
wheel=demoncatpfi-0.5.0.dev2026121604-py3-none-any.whl
printf '%s  %s\n' 40b92fcc9cc42e5e16b8f1cb9fbf18d1dd9e98f29d6c7bd12c034863127b0041 "$wheel" | sha256sum -c - &&
python -P -B -m pip install --no-index --no-deps --no-compile "$wheel"
```

## Qwen4 A2 TP2

核对安装成功后执行。每个实例使用单独的空目录。若已有同名目录，查清之前实例是否仍运行，另选目录或按正常程序退出原实例。

```bash
unset DCAT_SERVICE_MEASURE DCAT_B3_URL
export DCAT_SERVICE_ENABLED=1 DCAT_SERVICE_PROFILE=q4-tp2
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
mkdir -m 700 /tmp/dcatpfi
export DCAT_SERVICE_TRIAL_FILE=/tmp/dcatpfi/role-trial.json
if [[ -n "${VLLM_PLUGINS:-}" && ",$VLLM_PLUGINS," != *,dcatpfi_service,* ]]; then
  export VLLM_PLUGINS="$VLLM_PLUGINS,dcatpfi_service"
fi
```

原生 `vllm serve` 增量为 `--worker-extension-cls fault_injection.b3.service_worker.ServiceExtension --middleware dcatpfi_tools.service_native.Middleware`。蓝区验证实例的完整命令如下，模型只读挂载在 `/model`。以下地址、容量和模型参数均属于该实例。其他业务部署保留其自身配置。

```bash
vllm serve /model --served-model-name acceptance --host 127.0.0.1 --port 19729 \
  --tensor-parallel-size 2 --distributed-executor-backend mp --dtype bfloat16 \
  --quantization ascend --enforce-eager --enable-prefix-caching --async-scheduling \
  --enable-prompt-tokens-details --max-model-len 8192 --max-num-seqs 8 \
  --max-num-batched-tokens 8192 --seed 42 --language-model-only \
  --limit-mm-per-prompt '{"image":0,"video":0}' --gpu-memory-utilization 0.8 \
  --trust-remote-code --worker-extension-cls fault_injection.b3.service_worker.ServiceExtension \
  --middleware dcatpfi_tools.service_native.Middleware
```

启动日志应显示两个 Worker 装入 ServiceExtension、应用启动完成。独立终端在同一实例内用同一账号连接管理 socket。远端业务仍使用原 API。远端管理需由现场受控通道在服务器侧执行这些命令。单模型跨机和多个 API 进程尚未开放。

### 从只读发现到隔离试验

先确认环境变量指向本实例的空路径。服务不主动创建试验授权文件。只做普查时可省略 DCAT_SERVICE_TRIAL_FILE，执行下列命令后结束，跳过所有 inject 和 clean 步骤。

```bash
unset DCAT_B3_URL
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
dcat "list fault"
dcat "show kv.key_quant.int4.token_post"
dcat "show kv.misdirect.in_block"
dcat "query"
```

从输出末行进入原始 JSON。核对 identity 中实际软件、模型、Runner、TP/EP、每个 rank 的 boot、缓存与调度，再看 sites 中每个内部名称对应的 discovery。只读时 SERVICE_READ_ONLY 表示候选已找到但没有试验授权。发现模块不能证明该请求已执行此算子。若分片、共享输入、复制权重、恢复条件不符，保留该项的原始原因。

仅隔离试验管理员按[准入规则](admission21.md)签发本次启动、逐项、全组有效的限时文件。目标键取 sites 内部名称，命令使用公开名称，见[名称对应表](catalogue-dev15.json)。文件由管理员放在上面声明的本地路径，全组读取同一内容。再次执行 list 与 show 核对实际目标、见证和权限。授权失效后禁止再次开启，已有绑定仍按原 owner 和代际正常清理。未授予任何正式资格。

使用 --layers 和 --module-glob 时，目标必须属于本次已授权交集。当前只选第 3 层的 `language_model.model.layers.3.self_attn`。

### 一次开启，多次请求

在上面的 Qwen4 隔离实例分段执行。确认只有自己管理该副本。准备至少四个生成 token，单请求、数组均可。仅预填充或写后没有下一步读取时，不能证明已消费。

```bash
unset DCAT_B3_URL
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
name=kv.key_quant.int4.token_post
# 完成清理、恢复和审计后，再以 name=kv.misdirect.in_block 重复完整步骤
url=http://127.0.0.1:19729/v1/completions
sample() {
  curl -fsS --noproxy '*' -H 'Content-Type: application/json' "$url" \
    -d "{\"model\":\"acceptance\",\"prompt\":$1,\"temperature\":0,\"seed\":42,\"max_tokens\":4,\"return_token_ids\":true,\"ignore_eos\":true}" &&
  printf '\n'
}
pair='["Sort these integers in ascending order: 4, 9, 2. Answer:","Sort these integers in ascending order: 6, 3, 8. Answer:"]'
dcat "list fault" && dcat "show $name" && dcat "query" && sample "$pair"
```

确认服务空闲、支持所选项、基线请求正常，再开启一次。

```bash
dcat "inject $name"
```

只在开启成功后继续。每组之后查询，以相邻两次的计数差确认新增命中。

```bash
sample '["Sort these integers in ascending order: 4, 9, 2. Answer:"]'
dcat "query $name"
sample "$pair"
dcat "query $name"
sample "$pair"
dcat "query $name"
```

逐次核对两个 rank 的 `value.report.cache`。`writers` 是本次累计解码行数，`changed` 是实际改变数。第 14 行看 `read_quantized`，第 40 行看 `read_misdirected`。后两项须在下一步同请求的稀疏注意力选择了对应位置并完成计算后才累加。第 40 行用前一 K 初始化当前新槽，跨页及没有上一步证据时跳过。命中按真实调用计，不能把数组长度或等待中的结果算作已触发。确认当前组、owner 和代际仍匹配后清理。

```bash
dcat "clean $name" && sample "$pair" && dcat "query"
```

清除时等在途请求结束，必要时重置本服务的前缀缓存，可能增加排队和下一次预热耗时。核对恢复回执中每个 rank 的 `bytes_verified`、`restored`、`idle_audit` 和零租约，复查 `active_key` 为空、每个 Worker 空闲、pins 为零。按 choice index 比较新请求和基线 token。开发实例以逐 rank 状态、缓存失效及新请求正常完成作为恢复依据。单次输出差异单独记录，持续异常、非有限值与乱码需专项核查。正式稳定部署遵守预先约定的精确恢复要求。异常或超时保留第一份 JSON，停止新增试验。拒绝前已确认无改动且健康时才可继续。状态不明时隔离实例，勿重发 inject 或清除他人的绑定。

## DeepSeek V4.1 A2 TP2/EP2

核对安装成功后执行。每个实例使用单独的空目录。若已有同名目录，查清之前实例是否仍运行，另选目录或按正常程序退出原实例。

```bash
unset DCAT_SERVICE_MEASURE DCAT_B3_URL
export DCAT_SERVICE_ENABLED=1 DCAT_SERVICE_PROFILE=v41-tp2-ep2
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
mkdir -m 700 /tmp/dcatpfi
export DCAT_SERVICE_TRIAL_FILE=/tmp/dcatpfi/role-trial.json
if [[ -n "${VLLM_PLUGINS:-}" && ",$VLLM_PLUGINS," != *,dcatpfi_service,* ]]; then
  export VLLM_PLUGINS="$VLLM_PLUGINS,dcatpfi_service"
fi
```

本小样用 V1 runner、TP2/EP2、同步调度、容量 8、2048 上下文和 token ID 输入。保留小样的参数，其他现场配置另做身份核验。执行下列命令前，确认本窗口没有在运行的服务。

```bash
export VLLM_USE_V2_MODEL_RUNNER=0 DCAT_SERVICE_PROFILE=v41-tp2-ep2
vllm serve /model --served-model-name micro41 --host 127.0.0.1 --port 19731 \
  --tensor-parallel-size 2 --enable-expert-parallel --distributed-executor-backend mp \
  --dtype bfloat16 --load-format dummy --skip-tokenizer-init --quantization ascend \
  --language-model-only --enforce-eager --no-enable-prefix-caching --no-async-scheduling \
  --block-size 128 --max-model-len 2048 --max-num-seqs 8 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.64 --seed 42 \
  --worker-extension-cls fault_injection.b3.service_worker.ServiceExtension \
  --middleware dcatpfi_tools.service_native.Middleware
```

启动日志应显示两个 Worker 装入 ServiceExtension、应用启动完成。独立终端在同一实例内用同一账号连接管理 socket。远端业务仍使用原 API。远端管理需由现场受控通道在服务器侧执行这些命令。单模型跨机和多个 API 进程尚未开放。

### 从只读发现到隔离试验

先确认环境变量指向本实例的空路径。服务不主动创建试验授权文件。只做普查时可省略 DCAT_SERVICE_TRIAL_FILE，执行下列命令后结束，跳过所有 inject 和 clean 步骤。

```bash
unset DCAT_B3_URL
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
dcat "list fault"
dcat "show attention.alias_write_loss"
dcat "show kv.key_quant.int4.token_post"
dcat "show kv.misdirect.in_block"
dcat "query"
```

从输出末行进入原始 JSON。核对 identity 中实际软件、模型、Runner、TP/EP、每个 rank 的 boot、缓存与调度，再看 sites 中每个内部名称对应的 discovery。只读时 SERVICE_READ_ONLY 表示候选已找到但没有试验授权。发现模块不能证明该请求已执行此算子。若分片、共享输入、复制权重、恢复条件不符，保留该项的原始原因。

仅隔离试验管理员按[准入规则](admission21.md)签发本次启动、逐项、全组有效的限时文件。目标键取 sites 内部名称，命令使用公开名称，见[名称对应表](catalogue-dev15.json)。文件由管理员放在上面声明的本地路径，全组读取同一内容。再次执行 list 与 show 核对实际目标、见证和权限。授权失效后禁止再次开启，已有绑定仍按原 owner 和代际正常清理。未授予任何正式资格。

使用 --layers 和 --module-glob 时，目标必须属于本次已授权交集。当前只选第 0 层的 `language_model.model.layers.0.self_attn`。

### 一次开启，多次请求

在上面的 V4.1 隔离小样分段执行。确认只有自己管理该副本。准备至少四个生成 token，单请求、数组均可。仅预填充或写后没有下一步读取时，不能证明已消费。

```bash
unset DCAT_B3_URL
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
name=attention.alias_write_loss
# 完成清理、恢复和审计后，再分别以 name=kv.key_quant.int4.token_post 和 name=kv.misdirect.in_block 重复完整步骤
url=http://127.0.0.1:19731/v1/completions
sample() {
  curl -fsS --noproxy '*' -H 'Content-Type: application/json' "$url" \
    -d "{\"model\":\"micro41\",\"prompt\":$1,\"temperature\":0,\"seed\":42,\"max_tokens\":4,\"return_token_ids\":true,\"ignore_eos\":true}" &&
  printf '\n'
}
pair='[[30,31,32,33,34,35],[42,43,44,45,46,47]]'
dcat "list fault" && dcat "show $name" && dcat "query" && sample "$pair"
```

确认服务空闲、支持所选项、基线请求正常，再开启一次。

```bash
dcat "inject $name"
```

只在开启成功后继续。每组之后查询，以相邻两次的计数差确认新增命中。

```bash
sample '[30,31,32,33,34,35]'
dcat "query $name"
sample "$pair"
dcat "query $name"
sample "$pair"
dcat "query $name"
```

第 15 行先看两个 rank 的 `value.report.attempts`、`swa_band.checked` 及失败数。第 14、40 行核对 `value.report.joint_cache`。`writers` 是本次累计解码行数，`changed` 是实际改变数。第 14 行看 `read_quantized`，第 40 行看 `read_misdirected`。后两项须在下一步同请求的SWA 有效窗口覆盖对应位置并完成计算后才累加。第 40 行用前一联合 KV 初始化当前新槽，跨页及没有上一步证据时跳过。命中按真实调用计，不能把数组长度或等待中的结果算作已触发。确认当前组、owner 和代际仍匹配后清理。

```bash
dcat "clean $name" && sample "$pair" && dcat "query"
```

清除时等在途请求结束，必要时重置本服务的前缀缓存，可能增加排队和下一次预热耗时。核对恢复回执中每个 rank 的 `bytes_verified`、`restored`、`idle_audit` 和零租约，复查 `active_key` 为空、每个 Worker 空闲、pins 为零。按 choice index 比较新请求和基线 token。开发实例以逐 rank 状态、缓存失效及新请求正常完成作为恢复依据。单次输出差异单独记录，持续异常、非有限值与乱码需专项核查。正式稳定部署遵守预先约定的精确恢复要求。异常或超时保留第一份 JSON，停止新增试验。拒绝前已确认无改动且健康时才可继续。状态不明时隔离实例，勿重发 inject 或清除他人的绑定。

## 回退

先核对本轮 clean 及空闲审计，再正常关闭该隔离实例。用保存的原镜像和原部署环境按原命令重新启动，不带本扩展的环境变量及两个新增选项。检查原服务健康与基线推理。需要保留旧包时使用旧环境。重建后恢复的结果与原址清理结果分开记录。
