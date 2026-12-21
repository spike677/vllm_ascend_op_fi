# R0　dev179 构建及依赖基线

2026-12-21 · PLAN v1.8 §4.4、§6.2 · 只读离线复核 · 基线 `3c43f0182`

**可以开始原地等价迁移。** 版本能力策略另交独立变更验收。旧包照原行为保留。此次没有生成新 wheel、切换服务、开启设备窗或发放资格。[机器记录](r0-build-dev179.json)保存完整摘要、模块依赖、函数定位、清单差异和测试 ID。

## 先分清四份身份

| 边界 | R0 复算和可复用依据 | R1 继续要求 |
|---|---|---|
| 发行制品 | 既有[构建证明](build-dev179.json)来自 `73f408005`，两次构建字节相同。本轮使用原件重放归属、依赖和机理检查。修订 ZIP 中 wheel 的 SHA256 为 `6ea97385b97cdb15626552ddc217aa6b712c868e780c2cdbf81ebc416a8ebeb1`。 | 新版本从明确提交取源。按 `build-dependencies.json` 核工具版本，两次构建一致，复核源码、入口、清单、实装和回退。上游框架指纹政策不改变这些检查。 |
| Python 安装身份 | 真实 wheel 566 个成员。逐一核对 RECORD 集合、565 个非自身项的大小和 SHA256，RECORD 自身校验列为空。临时解包重算的 542 个 Python 文件摘要为 `7591f4634dd8cc395bbffd33680ad9fddd7842f9ec99c6178c04c8fe62861c92`。 | `service_install.py:12–52` 核唯一安装、重叠发行、RECORD、额外 Python 文件及已加载路径。新代码须有新身份。仅 Python 摘要不足以覆盖新增配置、Native 或外部修改。 |
| 非 Python 资源 | 另有 11 个头文件、6 个 inc 和 2 个 JSON。投影清单 `projection_targets.json` 由 `service_projection_plan.py:61–98` 验证资源路径、RECORD、版本、契约值和公开名。V4.1 参照文件 `v41_stack_034.json` 由 `gate.py:157–164` 与 `service_v41_stack.py:24–32` 核自身完整性。 | 保留产品资源校验。新增版本化清单优先复用既有资源链，若分文件须同步 package-data、构建缺件反例及安装读回。清单自身可信和清单内上游文件指纹的运行用途应分开。头文件入包不能证明目标库 ABI 和实调。 |
| 用户验证材料 | 从[归属原件](paired-provenance-dev179.json)和 PYZ 实算，41 个真实模块与 `ebeb2dfca` 全部一致，另有 3 个生成入口或包文件，FILES.json 独列。产品代码未夹带。 | 保留 [dev179c](paired-client-dev179c.json) 和[修订包](paired-kit-config-dev179.json)原始摘要。新包分开生成客户端与导出，贯穿启动、准入、回执及审计复测。禁止把旧任务、旧许可或新源码归入另一版本。 |

[客户端记录](paired-client-dev179c.json)的 origin 字段含 `71e3fa8cf` 及其后增量。只拿该提交会漏 7 个客户端模块变化。用 `3c43f0182` 的工作树直接重打，则 `visual_cases.py` 多了区分 QSA 与专家的 6 个独立临时操作选择逻辑。封存版的审查以 41 个模块逐一对齐的提交为准。修订包只替换 README、preflight 和校验清单，wheel 与 PYZ 身份保持原值。

## 构建与运行的边界

* `tools/service_release/inventory.py:53–85,137–154` 从构建提交读取[原始归属表](modules.tsv)和源文件。旧表 2917 项内有 798 个明确禁导。实际重算的 dev179 清单有 4206 项、3234 个禁导，和 `.codex-tmp/artifact-dev179/modules.tsv` 逐字节相同。数字是快照，后续构建重新求集。旧路径仍保留禁导记录。安装产品 561 个文件中 fault_injection 488 个、dcatpfi_tools 70 个、demoncat 见证 3 个。
* 构建提交至本次父提交，归属范围内变更 57 个文件，其中构建 9、验证 24、测试 24。产品源变化 0，实际 561 份产品输入逐项与当前内容一致。工作树未跟踪的 `fault_injection/b3/service_qsa.py` 未进入 Git 构建快照或原 wheel。保留现场文件，勿在工作树直接按目录打包。构建工具和带入的模板须按新提交重新核对。脚本、测试、临时探索和设备编排不进产品，验证客户端独立交付。
* `tools/service_release/gate.py:43–133` 对全部 542 个 Python 文件复核直接、相对、传递、延迟导入、别名及字面量循环。静态图有 3089 条边，两个命令和 12 个必备类共可达 408 个模块。其余 134 个不在上述入口闭包，仍受全包检查，不能据此判定可删。5 个模块含可解动态引用，其中 `vision17_group` 在入口闭包外，引用独立 providers。外部库、可选分支及动态分派实际可用性须由运行核实。AST 不覆盖任意反射或底层库加载。
* `gate.py:135–179` 和 `setup.py` 的宿主模块清单、见证模块及数据文件边界须保留。旧 `service_native` 仍可因检测旧扩展状态被静态引用。实际入口只有 dcat 和 dcatpfi-registry，没有旧启动器及插件注册。原生 vllm serve 和已审 Worker 扩展、中间件的准入不变。

## 第 9 行首片的最小影响范围

原始输入、审查脚本和产品计算必须同源。`build.py:43–93` 绑定本次输入和工具，`mechanism_check.py`、`implementation_map.Index` 按实际 wheel 与构建提交逐函数对齐。已逐段比对 248 条构建索引及[四成员绑定](paired-binding-dev179.json)的 96 条函数记录，重合 18 条内容一致，合计 326 个不同函数。前者覆盖 41 行与两模型各 35 个目录变体，后者增加 22 个文件内的具体入口与读者。两个索引都不能单独证明实际分派、首读、回传或恢复。

| R1 触点 | 基线与回归范围 |
|---|---|
| 计算与契约 | `service_catalogue`、`service_quant_roles`、`primitives.activation_quant`、`service_projection.transform_projection`。第 9 行 `activation_scale_contraction` 版本 2.0.0，用 float 1/256 重新编码。按计算和边界等价对照，核饱和、原输入和权重不变。catalogue 有 53 个直接导入者，不要在公共层嵌入版本、设备与组宽。本步保留 V4.1 的契约对照。 |
| 清单与适配 | `service_projection_plan`、`service_projection_binding`、`service_qsa_input`、`service_qsa_production`、`service_qsa_replicas`、`service_projection_events`。实查 `service_qsa_replicas` 在构建函数索引中为零，但配对索引有 8 条。`service_projection_binding` 和 `service_projection_plan` 在两表中都没有直接函数记录。R1 增补实际清单读取、方法与存储绑定、失效和调用选择的关联。读取产品清单与比较现场小文件分别留证。新补丁、新配置或新层先记 unverified，允许运行只读核实，写前按实际量化结构、布局、分片、别名、消费者与授权证明逐项准入。 |
| 同名隔离 | `q4-dp-queries` 的 `*.self_attn.*` 与 `q4-ep-stack` 的 `*.mlp.experts.routed_experts` 都有 `quant.saturation`。普通链核 QsaProduction.dq、qmm 和真实读者。专家链核 `service_expert_binding`、`service_expert_packets` 与 `service_ep_stack_call`，禁用交叉借证。不同角色、任务、层或恢复范围不得静默合并。W2 后排。 |
| 入口与验证客户端 | `service_dedicated`、`service_replica_target`、`service_paired_commands`、`paired_kit_check`、`paired_accept`、`paired_q4`。先对齐任务、过滤、许可、实收和恢复，保留缺成员、错角色、缺读者、无恢复证明等拒绝。上游文件仅指纹变化的行为调整单列，入口、Worker、组比较、预检与审计同时复核。禁止以固定摘要集合改名、反查路径、签名存在或一次 CPU 成功替代实际能力。 |
| 构建与归档 | 新增产品模块按现有职责原地注册。宿主文件按需更新 `setup.py` 的 HOST，新增动态入口同步 `gate.py`、缺件负例和离库检查。重新核对 `mechanism_check`、`implementation_map`、`contract_trace` 和配对绑定、导出。当前 `paired_kit.py:15–22,165–220` 的 SEAL、VOCAB 固定历史证据和安装输入。R1 自己生成新证据配对，不能替换旧常量并沿用旧资格。 |

## 离线复核与退出条件

* 本次使用原 Git 提交的 `BUILD_INPUTS` 在临时目录展开源码，仅放入已有 wheel。调用 `inventory.snapshot`、`gate.verify` 复算依赖，调用 `build.check_mechanisms` 后比较既有 JSON 全部字节。首轮临时目录只有 dist，缺 `primitives.py`，按源码对齐要求补上相同 Git 归档后通过。保留原校验。
* 另将相同 wheel 临时解包，用隔离 Python 前置该目录，测试工具从仓库读取，前后均核安装身份和已加载产品根。首轮无 Torch 引起 7 个导入错误。使用已有 Torch 2.10.0+cpu 重新执行，`test_service_release` 6 个、`test_mechanism_check` 3 个、`test_implementation_map` 6 个、`test_contract_trace` 29 个，共 44 个通过，零跳过。含禁导和传递依赖、缺类、旧插件、歧义或变更的产品函数、无读者证明、跨代证据等反例。用例数和任务组合数计量不同，不叠加此前测试。独立安装与卸载沿用[双镜像实录](paired-kit-config-dev179.json)。
* 先通过原地等价回放，核对新旧契约与数值、选择范围、真实读者边界、字节保护和安装身份。等价阶段仍保留旧指纹拒绝结果。后续独立变更才验证仅注释或等价上游补丁不因指纹误拒、实际调用不兼容仍限域拒绝、证据缺失不写。归属不明、产品字节漂移、误认读者、漏打包、权限扩张或状态无法证明，均阻断相应迁移。回退使用原封存组合与独立环境，不能在未清理实例内覆盖安装，不能借重启声称在线恢复。
* 本轮工具和测试的未提交变动不属于基线 `3c43f0182` 的 57 项差异。R1 以届时明确提交和工作树分别核对。本次临时复核不授予四卡、真实 ELF、Native、重启或发布资格。
