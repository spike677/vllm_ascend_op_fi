# 隔离实例的原生启动、只读发现和定向试验

当前记录对应开发制品 `0.5.0.dev2026121617`。在已获授权的隔离副本中使用。适用性、实测和发布状态见[交付索引](README.md)。不要在旧覆盖包环境中叠装。保留镜像原有的 CANN 路径（含 `acl.rt`），移除自行加入的源码库和开发工具路径。

| 目标 | 基础镜像 | 所需身份及待核项 |
|---|---|---|
| Qwen4 A2 | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b` | 蓝区 910B4 TP2 真实权重。现场另核 910B3、模型、有效参数、QSA 分派 |
| Qwen4 A3 | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3` | 专用 ARM64 镜像，现场另核硬件、分片和融合算子 |
| DeepSeek V4.1 A3 | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3` | 现场核 TP8/EP8、V1、真实权重及闭源路径。本次使用容量 8 的蓝区 TP2/EP2 小样验证，完整权重由现场确认 |

本轮验证第 19 行 `lm_head.accumulation_precision`，内部名为 `b3.row19.accumulation_precision`。只处理当前采样步骤的有效行。在原始无偏置词表矩乘完成后，沿 K 维等分为 32 段。正序、逆序和相邻二分树使用同一份 BF16 部分积，每次加法均输出 BF16。仅将逆序结果交给原词表汇聚。权重、输入和无效行保持不变。

| 蓝区验证副本 | 有效词表和隐藏宽度 | TP2 本地计算 |
|---|---|---|
| Qwen4 A2 真实权重 | 248320 × 2048 | 每秩 124160 列，每段 K 为 64 |
| V4.1 A2 四层量化小样 | 129280 × 5120 | 每秩 64640 列，每段 K 为 160 |

完整模型须重新识别词表、分片与读者。每次只开一个隔离副本，选择对应模型一节执行。使用原生 `vllm serve` 启动。本制品仍通过 `vllm.general_plugins` 的 `dcatpfi_service` 安装引擎排空与暂停归属检查。移除插件的方案和限制见[接口核查](native-pause66.md)。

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

本次开发制品的安装和升级记录见[离库验证](install-dev27.json)。八进程控制模拟仅验证控制路径。实际部署的分派和消费者以实例回执为准。

## 准备环境

在对应镜像已有的 vLLM、PyTorch、torch_npu 和 CANN 环境安装。保留原业务参数和镜像插件，只添加已审查的 Worker 扩展及位于现有中间件列表末尾的管理中间件。要求 eager、单 API 进程和独立管理目录。已有其他 Worker 扩展时先检查组合，不能直接覆盖。原业务 IP、端口和请求鉴权保持原样。

```bash
wheel=demoncatpfi-0.5.0.dev2026121617-py3-none-any.whl
printf '%s  %s\n' 6a9342f2ed55ae1e524290e9f9b350e0c758ca67f8988b46230cf466cc0889b6 "$wheel" | sha256sum -c - &&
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
dcat "show lm_head.accumulation_precision"
dcat "query"
```

从输出末行进入原始 JSON。核对 identity 中实际软件、模型、Runner、TP/EP、每个 rank 的 boot、缓存与调度，再看 sites 中每个内部名称对应的 discovery。只读时 SERVICE_READ_ONLY 表示候选已找到但没有试验授权。发现模块不能证明该请求已执行此算子。若分片、共享输入、复制权重、恢复条件不符，保留该项的原始原因。

仅隔离试验管理员按[准入规则](admission21.md)签发本次启动、逐项、全组有效的限时文件。目标键取 sites 内部名称，命令使用公开名称，见[名称对应表](catalogue-dev28.json)。文件由管理员放在上面声明的本地路径，全组读取同一内容。再次执行 list 与 show 核对实际目标、见证和权限。授权失效后禁止再次开启，已有绑定仍按原 owner 和代际正常清理。未授予任何正式资格。

目标为 `language_model.lm_head`。核对两秩的 `ownership.partition` 与 `operands.weight`，要求完整覆盖原词表、分片连续、无额外行。检查实际算子、分段尺寸及汇聚顺序。当前只适用于 BF16 无偏置线性投影与完整词表汇聚路径。

### 一次开启，多次请求

在 Qwen4 副本上分段执行，保留实际前缀缓存与异步调度。

```bash
unset DCAT_B3_URL
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
name=lm_head.accumulation_precision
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

查看各 rank 的 `value.report.reduction`，按相邻两次查询取增量。正逆序不同的元素数 `order_deltas` 大于 0 才证明此输入对顺序敏感。逆序与原始 GEMM 的 `output_deltas` 大于 0，且实收逆序行数 `reverse_received_rows` 与有效行数相符，才能确认实际投影输出受影响。同时记录正序与原始 GEMM 的 `baseline_deltas` 及二分树与正序的 `tree_deltas`。总输出差异可能包含分段影响。原始内核内部的归约次序仍需独立取证。清理后核对所有秩的包装、读者和在途任务归零、缓存失效及新请求完成。恢复不明时保持隔离并保存详情。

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
dcat "show lm_head.accumulation_precision"
dcat "query"
```

从输出末行进入原始 JSON。核对 identity 中实际软件、模型、Runner、TP/EP、每个 rank 的 boot、缓存与调度，再看 sites 中每个内部名称对应的 discovery。只读时 SERVICE_READ_ONLY 表示候选已找到但没有试验授权。发现模块不能证明该请求已执行此算子。若分片、共享输入、复制权重、恢复条件不符，保留该项的原始原因。

仅隔离试验管理员按[准入规则](admission21.md)签发本次启动、逐项、全组有效的限时文件。目标键取 sites 内部名称，命令使用公开名称，见[名称对应表](catalogue-dev28.json)。文件由管理员放在上面声明的本地路径，全组读取同一内容。再次执行 list 与 show 核对实际目标、见证和权限。授权失效后禁止再次开启，已有绑定仍按原 owner 和代际正常清理。未授予任何正式资格。

目标为 `language_model.lm_head`。核对两秩的 `ownership.partition` 与 `operands.weight`，要求完整覆盖原词表、分片连续、无额外行。检查实际算子、分段尺寸及汇聚顺序。当前只适用于 BF16 无偏置线性投影与完整词表汇聚路径。

### 一次开启，多次请求

在 V4.1 小样上使用 token ID，按输入和 choice index 核对回执。该部署跳过分词器初始化。

```bash
unset DCAT_B3_URL
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
name=lm_head.accumulation_precision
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

查看各 rank 的 `value.report.reduction`，按相邻两次查询取增量。正逆序不同的元素数 `order_deltas` 大于 0 才证明此输入对顺序敏感。逆序与原始 GEMM 的 `output_deltas` 大于 0，且实收逆序行数 `reverse_received_rows` 与有效行数相符，才能确认实际投影输出受影响。同时记录正序与原始 GEMM 的 `baseline_deltas` 及二分树与正序的 `tree_deltas`。总输出差异可能包含分段影响。原始内核内部的归约次序仍需独立取证。清理后核对所有秩的包装、读者和在途任务归零、缓存失效及新请求完成。恢复不明时保持隔离并保存详情。

```bash
dcat "clean $name" && sample "$pair" && dcat "query"
```

清除时等在途请求结束，必要时重置本服务的前缀缓存，可能增加排队和下一次预热耗时。核对恢复回执中每个 rank 的 `bytes_verified`、`restored`、`idle_audit` 和零租约，复查 `active_key` 为空、每个 Worker 空闲、pins 为零。按 choice index 比较新请求和基线 token。开发实例以逐 rank 状态、缓存失效及新请求正常完成作为恢复依据。单次输出差异单独记录，持续异常、非有限值与乱码需专项核查。正式稳定部署遵守预先约定的精确恢复要求。异常或超时保留第一份 JSON，停止新增试验。拒绝前已确认无改动且健康时才可继续。状态不明时隔离实例，勿重发 inject 或清除他人的绑定。

## 回退

先核对本轮 clean 及空闲审计，再正常关闭该隔离实例。用保存的原镜像和原部署环境按原命令重新启动，不带本扩展的环境变量及两个新增选项。检查原服务健康与基线推理。需要保留旧包时使用旧环境。重建后恢复的结果与原址清理结果分开记录。
