# DeepSeek V4.1 第 39 行输出投影试验

仅供蓝区 A2 四层量化小样的独立副本。按第 39 行契约核对完整 K 投影与 TP 归约，公开名为 `matmul.accumulation_range`，内部名为 `b3.row39.accumulation_range`。试验可能产生非有限值。只在获授权且已隔离的环境中执行。正式业务和其他用户的服务不得接入此副本。

使用开发制品 `0.5.0.dev2026121707`。保留原生 `vllm serve`、Worker 扩展和中间件。当前控制器仍依赖 `dcatpfi_service` 插件核查排空、缓存和暂停归属，详见[接口核查](native-pause66.md)。

完整权重 A3 TP8 是最终适配目标。下述命令仅用于蓝区 TP2/EP2。A3 须先核对真实组成员、分片及有效行。若采用独立输出投影组、序列并行或 reduce-scatter，留存原始分派和拒绝原因，不改用户配置强制选路。小样、无设备检查和 CPU 模拟均不赋予现场资格。

## 计算和证据

小样首层 `wo_b` 使用无偏置 BF16 行并行投影。两个成员各持有 5120 × 4096 的权重，40 MiB。只有本步全部行都属于有效输入时才提交私有操作数。保留原输入和权重。左右操作数的幅度为 2⁵⁹，沿 K 的前后半段乘积等大反号，精确点积为零。保留实际 GEMM 输出，先核传给 TP 归约的局部值，再核归约结果、回拷及第一次 `hc_post` 收到的值。

在完整模型上根据实际本地 K 重算幅度。K=1024 时幅度为 2⁶⁰，block512 和 block1024 都与 half 等价。首个可见异常与首次发生异常的内核阶段分开判定。若只能看到局部投影输出和归约输入，不能声称证明了累加器溢出。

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

本次开发制品的安装和升级记录见[离库验证](install-dev36.json)。八进程控制模拟仅验证控制路径。实际部署的分派和消费者以实例回执为准。

## 准备环境

在对应镜像已有的 vLLM、PyTorch、torch_npu 和 CANN 环境安装。保留原业务参数和镜像插件，只添加已审查的 Worker 扩展及位于现有中间件列表末尾的管理中间件。要求 eager、单 API 进程和独立管理目录。已有其他 Worker 扩展时先检查组合，不能直接覆盖。原业务 IP、端口和请求鉴权保持原样。


```bash
wheel=demoncatpfi-0.5.0.dev2026121707-py3-none-any.whl
printf '%s  %s\n' f509aefbaf16c54a45bf5169f96601010ffb079a995f9e12a06f7938d501de96 "$wheel" | sha256sum -c - &&
python -P -B -m pip install --no-index --no-deps --no-compile "$wheel"
```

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
dcat "show matmul.accumulation_range"
dcat "query"
```

从输出末行进入原始 JSON。核对 identity 中实际软件、模型、Runner、TP/EP、每个 rank 的 boot、缓存与调度，再看 sites 中每个内部名称对应的 discovery。只读时 SERVICE_READ_ONLY 表示候选已找到但没有试验授权。发现模块不能证明该请求已执行此算子。若分片、共享输入、复制权重、恢复条件不符，保留该项的原始原因。

仅隔离试验管理员按[准入规则](admission21.md)签发本次启动、逐项、全组有效的限时文件。目标键取 sites 内部名称，命令使用公开名称，见[名称对应表](catalogue-dev36.json)。文件由管理员放在上面声明的本地路径，全组读取同一内容。再次执行 list 与 show 核对实际目标、见证和权限。授权失效后禁止再次开启，已有绑定仍按原 owner 和代际正常清理。未授予任何正式资格。

检查 `language_model.model.layers.0.self_attn.wo_b` 的两个局部列区间分别为 [0,4096) 和 [4096,8192)。确认真实读者为 `wo_b.all_reduce`。若选点、组或映射不符，保留原始原因，停止本项。

### 一次开启，多次请求

在 V4.1 小样上使用 token ID，按输入和 choice index 核对回执。该部署跳过分词器初始化。

```bash
unset DCAT_B3_URL
export DCAT_SERVICE_SOCKET=/tmp/dcatpfi/control.sock
name=matmul.accumulation_range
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

查看各秩 `value.report.cancellation` 的增量。检查 `operand_reads`、`joined` 和 `received_rows`，独立测量时另查 `local_columns` 和 `received_columns`。各秩同位置的非有限符号可能相反，不能用相同数量推断同一列。注入期只请求 token。独立测量的正常和恢复分数不能补写给非有限的注入结果。

```bash
dcat "clean $name" && sample "$pair" && dcat "query"
```

清除时等在途请求结束，必要时重置本服务的前缀缓存，可能增加排队和下一次预热耗时。核对恢复回执中每个 rank 的 `bytes_verified`、`restored`、`idle_audit` 和零租约，复查 `active_key` 为空、每个 Worker 空闲、pins 为零。按 choice index 比较新请求和基线 token。开发实例以逐 rank 状态、缓存失效及新请求正常完成作为恢复依据。单次输出差异单独记录，持续异常、非有限值与乱码需专项核查。正式稳定部署遵守预先约定的精确恢复要求。异常或超时保留第一份 JSON，停止新增试验。拒绝前已确认无改动且健康时才可继续。状态不明时隔离实例，勿重发 inject 或清除他人的绑定。

## 回退

先核对本轮 clean 及空闲审计，再正常关闭该隔离实例。用保存的原镜像和原部署环境按原命令重新启动，不带本扩展的环境变量及两个新增选项。检查原服务健康与基线推理。需要保留旧包时使用旧环境。重建后恢复的结果与原址清理结果分开记录。
