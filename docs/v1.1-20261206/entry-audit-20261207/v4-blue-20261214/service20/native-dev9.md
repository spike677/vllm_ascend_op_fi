# 隔离实例的原生启动、只读发现和定向试验

当前记录对应开发制品 `0.5.0.dev2026121509`。在已获授权的隔离副本中使用。适用性、实测和发布状态见[交付索引](README.md)。不要在旧覆盖包环境中叠装。保留镜像原有的 CANN 路径（含 `acl.rt`），移除自行加入的源码库和开发工具路径。

| 目标 | 基础镜像 | 所需身份及待核项 |
|---|---|---|
| Qwen4 A2 | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b` | 蓝区 910B4 TP2 真实权重。现场另核 910B3、模型、有效参数、QSA 分派 |
| Qwen4 A3 | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3` | 专用 ARM64 镜像，现场另核硬件、分片和融合算子 |
| DeepSeek V4.1 A3 | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3` | 现场核 TP8/EP8、V1、真实权重及闭源路径。本次使用容量 8 的蓝区 TP2/EP2 小样验证，完整权重由现场确认 |

本次仅在 V4.1 开发副本复核旋转位置，覆盖第 6 行和第 22 行。第 30 行只作同实例带载对照。Qwen4 命令作为原有配置对照，不在本次定点试验授权范围内。目录还含上一批量化投影，实测范围按[检查点](queue-state.json)中各部署记录判定。保持原插件、QSA、并发、缓存和调度设置。每个实例只开一个变体，直到 clean。各命令在独立验证环境内执行。

| 库行 | 公开名 | 合格调用 |
|---|---|---|
|18|`norm.output_gain`|真实下游读取放大 256 倍的有效归一化结果|
|30|`norm.variance_over`、`norm.variance_under`|保留参数与 epsilon，分别按原二阶矩的 64 倍和 1/64 重算|
|22|`rope.position_row_swap`|同序列的逻辑位置回退一位，零仍读零|
|6|`rope.position_clip`|位置达到 4096 才触发。用真实长题核对 4095、4096、4097 读表及旋转结果|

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

保留原始部署命令，先在不安装 wheel 的副本上执行原命令和基线请求。下面两条蓝区服务命令去掉最后的 `--worker-extension-cls` 和 `--middleware` 两组选项及其取值，即为对应的原命令。保留原镜像已有插件。扩展空闲时复查相同请求、流式关闭、取消、启动和退出记录。镜像名相同仍须核对实际 ID、硬件、模型制品、有效参数和每个 Worker 的分片。现场不同的组合先做[独立只读发现](../upgrade19/)，无需为了普查预先开启故障。

四份镜像预检分别见 [Qwen4 A2](tp8-q2-dev9.json)、[Qwen4 A3](tp8-q3-dev9.json)、[DeepSeek V4.1 A2](tp8-v2-dev9.json) 和 [DeepSeek V4.1 A3](tp8-v3-dev9.json)。镜像内检查使用安装制品，无设备。八进程 CPU 验证使用模拟张量，TP8 与 TP8/EP8 的设备行为待现场核对。保留 eager、单控制器和单 API 服务。两份历史验证包只供环境准备与独立只读普查，不与本版混装。

## 准备环境

在对应镜像已有的 vLLM、PyTorch、torch_npu 和 CANN 环境安装。保留原业务参数和镜像插件，只添加已审查的 Worker 扩展及位于现有中间件列表末尾的管理中间件。要求 eager、单 API 进程和独立管理目录。已有其他 Worker 扩展时先检查组合，不能直接覆盖。原业务 IP、端口和请求鉴权保持原样。

```bash
wheel=demoncatpfi-0.5.0.dev2026121509-py3-none-any.whl
printf '%s  %s\n' 6a46e9a65f52baa0e276ff0cd6ac7c999af321c3c8b5e1c05d3cbfd832b0ec5a "$wheel" | sha256sum -c - &&
python -P -B -m pip install --no-index --no-deps --no-compile "$wheel"
```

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

## 从只读发现到隔离试验

先确认环境变量指向本实例的空路径。服务不主动创建试验授权文件。只做普查时可省略 DCAT_SERVICE_TRIAL_FILE，执行下列命令后结束，跳过所有 inject 和 clean 步骤。

```bash
unset DCAT_B3_URL
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
dcat "list fault"
dcat "show norm.variance_over"
dcat "query"
```

从输出末行进入原始 JSON。核对 identity 中实际软件、模型、Runner、TP/EP、每个 rank 的 boot、缓存与调度，再看 sites 中每个内部名称对应的 discovery。只读时 SERVICE_READ_ONLY 表示候选已找到但没有试验授权。发现模块不能证明该请求已执行此算子。若分片、共享输入、复制权重、恢复条件不符，保留该项的原始原因。

仅隔离试验管理员按[准入规则](admission21.md)签发本次启动、逐项、全组有效的限时文件。目标键取 sites 内部名称，命令使用公开名称，见[名称对应表](catalogue-dev9.json)。文件由管理员放在上面声明的本地路径，全组读取同一内容。再次执行 list 与 show 核对实际目标、见证和权限。授权失效后禁止再次开启，已有绑定仍按原 owner 和代际正常清理。未授予任何正式资格。

可在 inject 内使用 --layers 和 --module-glob 缩小已授权目标，取二者交集。例如 Qwen4 试验实例的候选是第 3 层 q_norm 时，整条命令写作 `dcat "inject norm.variance_over --layers 3 --module-glob *.self_attn.q_norm"`。这条命令会实际开启故障，只可替换下文一次 inject。过滤后的空集拒绝，不能以此选中未审查层。

## 一次开启，多次请求

下例适用于上面的 Qwen4 测试实例。命令在 Bash 中分段执行。确认只有自己管理这份隔离服务，检查每步返回结果。单条或多条请求均可触发本例。可在下一轮改选第 18、22 行或第 30 行另一个变体。第 6 行须另用足够长的输入。

```bash
unset DCAT_B3_URL
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
name=norm.variance_over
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

终端末行显示详情路径，脚本末行给出 `JSON_FILE=`。核对每个 rank 的 `value.report.attempts`、`batches` 和 `skipped`。核对每轮调用与真实读取增量。位置相关项要核对实际有效行和选中位置，已缓存的前缀可能跳过。业务并发数不代表实际同批。没有合格位置时按未触发处理。确认本轮服务、owner 和代际仍匹配后清理。

```bash
dcat "clean $name" && sample "$pair" && dcat "query"
```

清除时等在途请求结束，必要时重置本服务的前缀缓存，可能增加排队和下一次预热耗时。核对恢复回执中每个 rank 的 `bytes_verified`、`restored`、`idle_audit` 和零租约，复查 `active_key` 为空、每个 Worker 空闲、pins 为零。按 choice index 比较新请求和基线 token。开发实例以逐 rank 状态、缓存失效及新请求正常完成作为恢复依据。单次输出差异单独记录，持续异常、非有限值与乱码需专项核查。正式稳定部署遵守预先约定的精确恢复要求。异常或超时保留第一份 JSON，停止新增试验。拒绝前已确认无改动且健康时才可继续。状态不明时隔离实例，勿重发 inject 或清除他人的绑定。

## V4.1 蓝区小样复核

在另一个独立环境按上文核对和安装同一个 wheel。沿用控制目录和插件设置，切换到下列小样配置。该实例只接收 token ID。本批两个隔离小样都保留容量 8。实际部署保留自身容量、异步与缓存设置。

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

在同一实例另一终端完成上面的只读发现、独立授权及健康和空闲核对，再开启归一化变体。此处不需要聊天模板。每次推理保留请求与返回的 token ID。

```bash
unset DCAT_B3_URL
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
name=norm.variance_over
url=http://127.0.0.1:19731/v1/completions
sample_v41() {
  python -c 'import json, sys
print(json.dumps(dict(model="micro41",prompt=list(range(30,94)),temperature=0,seed=42,
                      max_tokens=1,return_token_ids=True,ignore_eos=True)))' |
    curl -fsS --noproxy '*' -H 'Content-Type: application/json' "$url" --data-binary @- &&
    printf '\n'
}
dcat "list fault" && dcat "show $name" && dcat "query" && sample_v41
```

确认基线和空闲审计后开启本轮，核对同一 owner 的两次命中，再清除。

```bash
dcat "inject $name" && sample_v41 && dcat "query $name" && sample_v41 && dcat "query $name"
```

确认当前仍为本轮绑定后单独执行清理。若中途请求报错，先核对状态和 owner，再按异常流程处理。

```bash
dcat "clean $name" && sample_v41 && dcat "query"
```

### V4.1 长题实例

第 6 行使用另一独立小样。等待前一窗清除和释放后，重新建立独立管理目录，使用相同制品和上述 V4.1 设置。只把上面 V4.1 命令的 `--max-model-len` 和 `--max-num-batched-tokens` 各从 2048 改为 8192。重新发现和授权。将 `name` 设为 `rope.position_clip`，把基线、开启后和恢复时使用的样本均改为 4098 个有效输入 token。示例生成式为 `[30 + i % 64 for i in range(4098)]`。全量验证还需逐个核对消费与跨界位置。保留模型原有选路和实际调度证据。

## 回退

先核对本轮 clean 及空闲审计，再正常关闭该隔离实例。用保存的原镜像和原部署环境按原命令重新启动，不带本扩展的环境变量及两个新增选项。检查原服务健康与基线推理。需要保留旧包时使用旧环境。重建后恢复的结果与原址清理结果分开记录。
