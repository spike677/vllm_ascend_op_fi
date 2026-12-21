# Qwen4 四成员蓝区验证包使用说明

这份离线复核包对应 dev179，供 .84 的 8181 同配置独立测试实例做安装和验收准备。仅在蓝区整理，尚未发布。包中没有模型、镜像、业务中间件、ELF、运行密钥或许可。安装、预检和模拟结果均不会签发资格。不要接入现有 8181、8182 或其他业务服务。

## 先选操作

| 目的 | 入口 | 可得证据 |
|---|---|---|
| 收包 | `preflight.py inventory` | 检查目录文件集合、文件 SHA 和制品配对 |
| 安装 | `preflight.py check` | 核实当前安装、14 个独立任务和 132 条 CFE 动作与 dcat 的参数对应 |
| 参数初审 | `preflight.py compare` | 本地比较已审参数值，不依赖 vLLM，不代表原生解析或启动通过 |
| 原生解析 | `preflight.py config` | 在目标镜像调用随包客户端的原生解析、配置和源码校验，不启动服务 |
| 核对四成员 | `preflight.py census` | 只读核对另行批准后取得的原生启动参数及 start-0，不连接服务 |
| 采集 | `q4-validation.pyz collect` | 仅在已批准实例，按一个任务、一个名称、一个入口采集 |
| 复核 | `q4-validation.pyz audit` 或 `audit-held` | 检查本地回执，不能停服、重启或解除隔离 |

包内 `scope.tsv` 的每行对应一个任务和一个公开名。先按任务选目录。44 组共 35 个公开名、30 个库行，其中 20 组有同版蓝区证据，22 组仅有历史版本，2 组需整服换代验证。39 组走各自在线检查，3 组用有界快照，2 组需重启。14 份配置固定在启动时，同一配置下逐项切换前须有上一项清理、恢复推理、全员空闲和缓存回执。切换配置须用另一获准实例。不要在运行中改环境变量切任务。

## 离库安装和完整性

先通过独立渠道核对整个 ZIP 的 SHA256。解包至新的私有目录，包内文件保持只读，所有命令从包根执行。日志、许可和输出放在包外。以下命令用于已准备好的 Linux 参考镜像及专用隔离环境。先确认无旧版安装、无开发目录和包覆盖。基础镜像需有配套的 vLLM、vLLM-Ascend、Torch、CANN 及驱动依赖。保留原镜像以便回退。不要在业务服务使用的 Python 环境里安装。

```sh
set -eu
umask 077
unset PYTHONPATH
sha256sum -c SHA256SUMS
python3 -I -B preflight.py inventory
: "${WORK:?请指定包外的全新私有目录}"
python3 -m venv --system-site-packages "$WORK/env"
. "$WORK/env/bin/activate"
python3 -I -m pip install --no-index --no-deps --no-cache-dir ./demoncatpfi-0.5.0.dev2026122009-py3-none-any.whl
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -I -B preflight.py check > "$WORK/check.json"
```

预检在没有 DCAT 环境变量的干净终端运行。关闭后端自动加载只用于离线命令，不要导出给实际服务。预期 exit 0，14 个 profiles，actions 总数 132。安装实现摘要应为 `7591f4634dd8cc395bbffd33680ad9fddd7842f9ec99c6178c04c8fe62861c92`。若报 `TORCH_RUNTIME_REQUIRED`，先在当前解释器核实 Torch、动态库及后端依赖，再用新报告文件复查。非零退出时保留首个错误和新目录，核对安装记录、同名残留和包哈希。升级先在新的独立环境复现旧安装，再切换到干净的新环境，不合并旧工具和新 wheel。

## 范围、入口和权限

`index.json` 的 tasks 下逐任务列出环境声明、封存导出摘要、语义位置、候选函数、执行范围和蓝区记录。每个 records 项的 dcat 和 registry 是命令行参数数组。先匹配任务、名称、原语版本、目标过滤、读者和恢复方式，使用同目录的 `exports/<任务>/commands.json` 与 `paired.cfe`。同名跨任务须分别核对。ELF 的 pfi_ 别名与 registry 的编码选择器分列，不能替换。现场实际 ELF 要独立采集版本、SHA、展开参数、每次退出码及 JSON。

* `projection` 的分母单位为模型清单中的逻辑权重键。先看全部候选，再看当前任务涉及的族、显式选层、可见的读写边界。另一个任务已覆盖同一族时不得重复相加。非量化项留空，按语义和具体位置查验。
* 第 2 行 W8 码偏移 +96 限 3、11、19、27、39 层，覆盖 20/40 个逻辑键。W4 专家为独立 +6 码偏移，需重启。两者均未证明错误重量化。第 21 行选普通尺度、与局部权重同任务的普通尺度、专家尺度时分别取相应导出。五层限制只适用于权重。
* W4 专家主干共 30720 个逻辑键。融合分支看不到 W2 量化前浮点生产输入的五种操作只能核 W13 边界。未路由或只到读者入口的槽均不能登记为实改。W2 的原址操作和乘数另核。第 10 行只按同一调度步、同一编码域内不同有效请求实际共同改码及尺度计数。
* `blue` 中每个原件保留原 wheel 和拓扑。能关联的历史授权只留摘要、原目标和读者。空值代表缺记录。该记录不能用作新实例的许可。当前现场许可与实测均为空。

## 现场只读核对

以下服务步骤仅供另行获准的独立专用实例。先核实保留的模型来源、镜像、框架补丁、设备分配和现场业务类。使用 `reference-argv.json` 查看原生 `vllm serve` 的完整参数。将实际 argv 原样另存为 JSON 字符串数组，前两项是 vllm 和 serve，第 3 个元素是已核实的绝对模型路径。使用已批准的独立回环端口。样例端口仅作解析对照。保留原文件和 SHA256。参数初审比较已审选项及其值，接受独立参数换序、0.90 与 0.9、JSON 缩进与键顺序差异。重复关键参数、重复 JSON 键、业务中间件次序错误、改变缓存或容量等均会拒绝。保留显式配置，未审选项和缺少已审声明须逐项核对。不得为通过工具改变业务配置。

在干净检查终端先做 compare，再在匹配的目标栈做 config。后者使用与 collect、audit 相同的封存客户端 `paired_accept.launch`、`paired_q4.configuration` 及已装产品 `validate`。只加载参考框架插件，遇到未审插件或版本差异应保留并核实。预检不改原服务。census 会再次走相同的原生解析并核启动记录。输出保留原始文件 SHA，原生解析成功时另存 argv。标准输出为单份 JSON，框架及驱动日志写标准错误，请分开保存，不要合并重定向。matched_reference_tokens 为 false 时查看判定细项，不能只据字面差异判失败。运行时异步调度、生效进程和组仍以实收为准。

```sh
TASK=q4-dp-queries
python3 -I -B preflight.py compare --serve-argv "$SERVE_ARGV" > "$WORK/compare.json"
python3 -I -B preflight.py config --task "$TASK" --serve-argv "$SERVE_ARGV" > "$WORK/config.json"
```

结果 `reviewed_values_only` 只表示已审参数值匹配。只有 `native_parsed=true` 才能确认目标镜像已完成解析。失败时 `different` 表示已审参数有变化，`unreviewed` 表示需要补核的选项或目标运行环境，`rejected` 表示格式、重复、身份或其他检查失败。不得据此放宽原生保护或签发许可。

* 单 API、双 EngineCore、DP2×TP2、EP4，容量 32，eager、前缀缓存及共享专家 DP 保留，专用实例关闭 MTP。先传 AnomalyMiddleware，再传专用 Middleware。保留已审框架插件名单，显式排除 `dcatpfi_service`。禁用旧启动器。按实际分派核 SP、FlashComm、有效行和合法补齐。
* 由现场协调者配置唯一的测试流量源、试验窗口及资源边界。任务环境按 index.json 的 environment 核验。每代使用新的 32 位小写十六进制 `DCAT_DISCOVERY_RUN_ID` 和属主私有的 `/tmp/<运行号>`。由已有安全流程注入 64 字符的 `DCAT_TESTER_KEY`，勿写入报告。设置该目录内的 `DCAT_SERVICE_SOCKET` 和指向该目录 `permit.json` 的 `DCAT_SERVICE_TRIAL_FILE`。不带开发测量、旧控制开关、LD_PRELOAD 或外接 KV。许可由原审批流程提供，包不生成。
* 由已授权运行人员按已核对的 argv 数组原样调用原生入口，保存原始 argv、初始注册文件 `start-0`、四成员身份、调度和组信息。不要用 shell 拼接数组。先做正常请求、流式、取消、异常、前缀冷热、两侧偏载与单侧空载对照。业务入口仅接受私有测试头的 chat completions，探针与控制不得混用。

在干净的独立检查终端提供记录路径。以下示例不启动服务，不发 RPC，不切换状态。

```sh
TASK=q4-dp-queries
EXPORT="$PWD/exports/$TASK"
INSTALL_SHA=7591f4634dd8cc395bbffd33680ad9fddd7842f9ec99c6178c04c8fe62861c92
python3 -I -B preflight.py census --task "$TASK" --run "$RUN" \
  --startup "$START_0" --serve-argv "$SERVE_ARGV" > "$WORK/census.json"
```

核对两个有序 TP 组、各列 DP 成员、EP 实序、boot 和任务名。预检只判断保存的启动记录。逐项查看 candidates 的 reason 和 has_witness，缺见证、延迟加载、实际路由和未实测项应分别记录。即使 exit 0 也不能据此开启。授予许可前再次核实当前实例、读者、设备消息、缓存及目标。第 15 行按原流程在未许可时做正常解码，用 gdn-preflight 复查延迟加载，不用启动期的缺失记录冒充实调。

## 已批准的普通实例操作

仅限另获写入许可且仍在有效窗口的本代。切回专用实例的受控操作终端，核对 `TASK`、`EXPORT`、`RUN`、`SERVE_ARGV`、`INSTALL_SHA`、`WORK` 和启动环境。先读 `dcat list`、`dcat show "$PUBLIC"`。普通任务在独占空闲、两引擎都已排空后，用以下方式一次采一个入口。每次使用新的报告名。采集器会实际发业务请求并操作故障，禁止在原业务实例或未授权环境执行。

```sh
python3 -I -B q4-validation.pyz collect --export "$EXPORT" --installed "$INSTALL_SHA" \
  --run "$RUN" --serve-argv "$SERVE_ARGV" --public "$PUBLIC" --program "$PROGRAM" \
  --output "$NEW_REPORT"
```

第一次 PROGRAM 为 `dcat`。结束后核实 clean、缓存隔离、两引擎全部 Worker 字节/绑定/租约/在途、原业务恢复和资源回执，再独立取 `dcatpfi-registry`。蓝区 registry 与现场 ELF 另列。不得与手工 inject 叠加。复核双入口可使用同一命令改为 `audit`，去掉 `--program` 并加入 `--receipts "$TEXT_CHECKS"`。保留生成的 `text-checks` 全目录，原始许可及请求仅留受控位置。部分提交、取消未结束、失联、角色或代际变化、恢复不明时维持隔离，核查全部成员，不自动重发或恢复未知暂停。

手工核验时，按同任务的 dcat.enable 数组开启一次，经原业务 API 连续提交单题、同一波的多题，再提交一波，分别保存请求编号、输入、返回、真实调度和每个 query 的增量，最后用对应 disable 数组清理。多客户端请求可能分流，按实际消费的组统计，组内 TP 副本只算一次。共享尺度没有合批时记跳过。两个 TP 组均需有业务覆盖，不要求步数相同。对 26/28 同步留存基线、开启和恢复的请求映射、有效行、位置、采样掩码、首个不同位置的两列分数，缺项保持未定因。

## 恢复、回退和缺证

在线清理须验证变更对象、派生对象、实际缓存处置和业务恢复。快照不得扩大预算或将权重落盘。两项 `RESTART_REQUIRED` 路径不进入普通 collect。停写回执 exit 5 要继续关流，未经独立授权不得重启。另获授权后按新代核原加载来源、旧代已退出、缓存无继承、重新绑定、两组新请求和全组审计。只读审查已存回执可将上述操作改为 `audit-held`，保留 `--program`，增加 `--receipts "$HELD_DIR"`。有独立新代原件时再传 `--replacement "$NEW_DIR"`。整服恢复与在线 clean 分列。

回退前先保留原件和首错，确认无在用任务及未恢复写入。仅对本次新建且已退出的验证环境运行 `python3 -I -m pip uninstall demoncatpfi`，复查包元数据、两个入口路径及安装残留，回到先前保留的独立环境。未恢复的实例不能靠卸载放流。不要覆盖旧包、切换 LATEST、授予资格或发布。

尚未开放的 11 行保留在 index.json 的 descriptors 中。1、4、5、36 为配置项，8 缺 PCP 恢复路径，25 按决定不支持，27 引用 15，29 限其他硬件，33、34、35 分别缺实际分区、指定融合和同数学输入下的归约对照。两次控制入口、现场实际 ELF、业务类、双组消费与失败恢复必须分别留证。第 38 行只核两个 TP 组各自的业务 SUM。控制 MAX、EP、ReduceScatter 和 Native 实调分开记录。
