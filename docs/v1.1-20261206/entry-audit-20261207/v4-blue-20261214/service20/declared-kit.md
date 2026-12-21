# Qwen4 单模型专用实例验收包

供 .84 的 8181 配置派生的独立测试实例使用。包内没有运行许可、真实权重、业务中间件、现场 ELF 或重启脚本。操作员另行取得专用资源、维护窗口和本次写入授权。保留现有 8181 和 8182 服务。多前端、图模式、MTP、外部 KV、训练或共享流量不在本包范围内。

## 核验与安装

使用已核准的 Linux / ARM64 目标镜像、现有 CANN、Torch、vLLM、vLLM-Ascend、Qwen4 W4A8、业务中间件和对应的本地专用环境。保留环境原有硬件映射和业务依赖。不要在现用服务环境覆盖安装。记录原镜像、旧 wheel 和配置，确保能回退。在隔离的 Bash 终端进入解包目录，先用独立提供的摘要核对归档，再执行以下操作。请勿启用命令跟踪或打印完整环境。

```bash
set -euo pipefail
umask 077
sha256sum -c SHA256SUMS
python -I -m pip install --no-index --no-deps ./demoncatpfi-*.whl
python -I -m pip show demoncatpfi
command -v vllm dcat dcatpfi-registry
```

三个命令必须来自本次专用环境。需要复制环境时使用同版镜像内独立环境或容器。不要设置仓库 PYTHONPATH。若已安装冲突版本，先停止本次验收并在独立环境中处理。产品安装文件摘要、wheel 摘要、清单摘要和验收客户端摘要的含义不同，详见 `kit.json`。保留 `field/commands.json` 与 `field/paired.cfe` 原字节。

## 专用实例准备

先检查独立专用实例的模型路径、端口空闲、四卡健康与排他性、磁盘、共享内存、余量、超时和释放办法。由现场设置环境变量 MODEL 为已授权本地模型的绝对路径，PORT 为本机空闲专用端口，APPROVED_MODEL_SHA256 为独立核准的单模型文件摘要。预检会读取配置、量化描述和量化权重索引。若文件或语义不符，保留首错并按模型及版本差异复核。不要禁用 QSA、替换业务中间件或改并行参数求通过。

```bash
Q4_RUN=$(python -I -B prepare.py --model "$MODEL" --port "$PORT" --model-sha256 "$APPROVED_MODEL_SHA256")
printf '%s\n' "$Q4_RUN"
source "$Q4_RUN/session.env"
client=(python -I -B "$Q4_KIT/paired-accept.pyz")
common=(--installed "$Q4_INSTALLED" --export "$Q4_KIT/field")
"${client[@]}" check "${common[@]}" --output "$Q4_RUN/checked.json"
dcatpfi-registry export-cfe --paired-field --output "$Q4_RUN/export"
cmp "$Q4_RUN/export/commands.json" "$Q4_KIT/field/commands.json"
cmp "$Q4_RUN/export/paired.cfe" "$Q4_KIT/field/paired.cfe"
```

`prepare.py` 仅生成新的私有目录和启动参数，清单中的 `read_only` 只描述声明本身。目录中的 `session.env` 包含本机测试密钥，不上传、不进归档。单独保全服务运行目录、原始 JSON、独立期望摘要和同版本安装，直到整个实例退窗。另开终端先进入同一环境并从同一目录加载 `session.env`。不得再次运行 prepare 来访问旧代。指定文件缺失、摘要不符、启动身份漂移或旧代回执均应停止后续动作，按原始版本和原件对账，不能热换或回退到内置声明继续清理。

## 原生启动与四成员预检

核对生成的 `serve-argv.json`。命令只使用回环地址，单 API、双 EngineCore、DP2×TP2/EP4、容量 32、批 token 上限 4096、前缀缓存开启、eager、无 MTP。业务 AnomalyMiddleware 在参数中排第一，专用 Middleware 排最后，在运行时由外层控制准入。实际异步状态、共享专家分片、FlashComm、SP 和通信路径以现场回执为准。不启用旧插件或旧启动器，不设置 DCAT_DEDICATED_TASK。确认批准的窗口有效后，由现场在第一个终端前台执行原生命令。

```bash
vllm serve "${serve_args[@]}"
```

服务就绪后在第二个 Bash 终端设置 Q4_RUN 为第一终端打印的准确目录，使用同一个用户、同一安装环境和同一挂载。

```bash
set -euo pipefail
source "$Q4_RUN/session.env"
client=(python -I -B "$Q4_KIT/paired-accept.pyz")
common=(--installed "$Q4_INSTALLED" --export "$Q4_KIT/field" --serve-argv "$Q4_RUN/serve-argv.json" --run "$DCAT_DISCOVERY_RUN_ID")
"${client[@]}" startup "${common[@]}" --receipts "$Q4_RUN/start-0" --output "$Q4_RUN/startup-review.json"
```

比对进程实际参数、业务中间件类及顺序、安装身份、启动代际、四个不同 Worker 与 boot、两个有序 TP 组和 EP 的物理所有者。启动检查读取回执，不测试真实执行、签发许可或保证实时状态。确认现场的正常、异常、流式和取消请求、在途归零及真实业务中间件行为。缺成员、重复、错组、旧回执、目标布局或绑定冲突须先处理。不能拿 124 双卡替代。

## 授权后的逐项验收

由现场独立授权流程依据全员启动见证、有效期和目标签发专用实例许可，保存在本代私有目录的 permit.json。保留许可原字节，期限应覆盖本次验收。没有许可时到此为止。程序会复核许可、真实读者和回滚条件。目录内不可混入其他任务。此包不支持持久修改和重启演练。

依次设置 NAME 为以下公开名，每项完成两个入口和一次回放审计，确认全员恢复、无残留和服务健康后再换下一项。每条命令人工确认执行，避免批量自动续跑。每个结果文件只能新建一次。

|顺序|库行|NAME|采集与判读|
|---|---|---|---|
|1|9|quant.saturation|动态量化、QKV 和索引首读、路由专家消费及回传|
|2|18|norm.output_gain|主 Q 归一化到旋转读者，按层核实|
|3|20|projection.input_buffer_swap|同请求有效前驱，旁读隔离、使用后归还|
|4|11|quant.activation_requant|浮点源、再次量化与真实读者|

```bash
NAME=quant.saturation
"${client[@]}" collect "${common[@]}" --public "$NAME" --program dcat --output "$Q4_RUN/$NAME.dcat.json"
"${client[@]}" collect "${common[@]}" --public "$NAME" --program dcatpfi-registry --output "$Q4_RUN/$NAME.registry.json"
"${client[@]}" audit "${common[@]}" --public "$NAME" --receipts "$Q4_RUN/text-checks" --output "$Q4_RUN/$NAME.audit.json"
```

collect 会真实发送测试请求并执行一次完整周期。它采集基线、开启、业务波次、具名查询、关闭、恢复请求及审计。不要在同一轮再手动注入。若单独演示正式客户端，独立授权后使用 `dcat list`、`dcat show "$NAME"`、`dcat inject "$NAME"`、`dcat query "$NAME"` 和 `dcat clean "$NAME"`，在注入前、期间及清理后发送受控同条件业务。命令示例不产生采集器原件。注册表按 CFE 中完整字面参数执行，pfi_ 为 ELF 别名。注册表成功不能代签现场 ELF，还要核对 ELF 实际展开、返回、原件和同代身份。

投影三项复用 q4-combined 采集，归一化复用 q4-dp-text。两者均为协议标签。以各项预先核定的执行计划检查目标和排除项，不能按返回内容猜测应有分支。区分有效行、物理补齐、TP 内复制、DP 间偏载和本地空载接收远端专家。两 TP 组均需有真实业务用例。第 9、11 行 W13 融合后没有独立 W2 浮点源时记 FUSED_SOURCE_UNEXPOSED。还需记录逐层实际命中、消费者、缓存处理、输出及恢复，不能用启动绑定数代替。状态、逐 token 一致性、自由生成和固定参考评分分开。缺分不填零。

## 清理、留档与回退

失败、超时、未知状态、未清除标记或结果分歧时保持入口隔离。不得自动重发写操作、移除隔离标记、强行放流或恢复其他维护者的暂停。先保存首错和所有成员状态。可证明是本代本会话时按现行流程核对具名 query 与 clean。若未证实恢复，停止后续验证，交由现场授权人员对账。重启需另批，不能记为在线恢复。

保留原始启动参数、清单和摘要、版本、start-0、预检与各操作回执、text-checks、实际库与 ELF、恢复和退出记录。许可、测试流量和运行凭据留在受控位置，外送前另审。退窗按原有服务管理规范仅结束本次专用实例，核实四卡和端口释放。先确认无运行实例依赖本环境再执行 `python -I -m pip uninstall demoncatpfi`。按记录恢复原专用镜像或用保留的原版 wheel 离线安装，核对入口和正常推理。不得影响原业务、覆盖原发布包或修改 LATEST。

`scope-41.csv` 从原 41 行及历史入口目录导出。仅列本清单实际开放的四项，其余各行标注历史和缺口。测试计数存在交集。设备与资格字段为空或 false 表示本包没有以该项授予资格，实际结果以另附同版原件为准。
