> 2026-12-02 晚：本稿暂停，代码保留但不接入 v1 验收。以 v1-evening-task-20261202.md 为准；守卫非致命处理延至 v1.1。

# A：模型步骤守卫与返回边界（负责人条件批准后的修订）

2026-12-02：本稿替代原先按错误字符串预分配 A/B/C 的方案。3998 处静态候选只保留为检索索引，不作为模型步骤守卫数量，也不作为恢复分类依据。共享失败处理尚未实施，先完成本稿的边界核对和实测清单。

## 分类与实测范围

仅覆盖本轮 49 项的前向、采样、KV 读写和 collective 包装。控制面、构造和初始化维持原有结构化拒绝，不纳入 A/B/C。错误字符串仅作诊断。

正在运行的 p1-1796215668890246130 是不可变的旧开发快照。它没有逐行 guard tracing；其调用/消费者回执可以证明某些算子路径执行过，不能证明函数里的每一个条件分支执行过。不得事后把 AST 推断标成实测。当前逐行实测清单状态为待采集；后续开发演练加只读、按机制/owner/rank/步骤分组的行覆盖记录，保留源码 SHA。raise 行只代表异常分支实际进入；条件检查是否执行必须记录 if/assert/require 的检查位置，不能混同。

所有未实测的模型步骤路径默认不获软恢复资格；仍列 C。下一轮完成逐行回执后再缩小范围。

## 动态判定（全 rank 取最严重结果）

1. 区域账本完整证明本次及此前未清理的故障状态没有写入：A，记录结构化拒绝。
2. 已写入且边界能保留合法执行：记录首次失败，关闭新增故障写入；继续当前已调度步骤，到全部 rank 必经的固定边界统一停止新请求。按既有协议排空在途读取、核验对象代际/设备/stream/合法更新、恢复并核验字节、清零租约/包装、用新请求跑金丝雀。所有 rank 全部证明通过才定为 B；本项永久 FAILED，服务可继续下一项。
3. 任一步失败或证据缺失则 C。标准恢复本身的存储复用、合法写入、消费者顺序保护不放宽；“尝试恢复”不是无条件写回旧快照。不能提供合法输出的边界直接传播原异常，记 C，框架可能因此退出。

不再静态认定 CONSUMER_INCOMPLETE、NORM_PREVIOUS_FORWARD_NOT_CONSUMED、INPUT20_REAL_QMM_MISSING 必然 C。它们先进入上述结果判定；已有恢复协议无法证明安全时才落 C。第一次异常不得被后续恢复异常覆盖。

## 已核对的边界（静态核对，逐行实测待补）

| 边界 / 源文件 | 能保留的合法值 | 限制与暂不能软化的情况 |
|---|---|---|
| norm18 的模型/模块前置 hook；rope22、vision17 等前置 hook | 原 args；with_kwargs 时原 args/kwargs；单纯观察 hook 返回 None | 必须确认失败前没有更改输入结构、没有中断应成对退出的 dispatch mode。不能把 None 当成算子结果。 |
| norm18.output / NormConsumerMode，projection39 的输出 hook | 已执行的模块输出/func 结果 | 若同时修改了返回张量，它仍是合法的故障结果；不得伪称已恢复。只在共享边界持有结果且处理程序未遮蔽原始算子异常时软处理。 |
| qwen38/weight_body_provider.py Reader.__torch_dispatch__（row2） | 调用前检查失败时原算子执行一次；调用后证据失败时保存的 result | 对照 QMM 是额外本地算子，不含 collective。不能在外层 execute 捕获后猜测结果；原 QMM 自身失败则无合法输出，C。持久权重 enable 已写入，不能按“消费者前”直接定 A。 |
| qwen38/kv_rows_provider.py writer / Consumer（row14），kv_misdirect_provider（row40） | writer 已返回的原结果；FIA 已返回的 result | 保留正常 KV 生产者写入；不能回滚后续 token 的合法写入、复用页或错代际对象。after_writer 的证据失败不等于字节不可恢复，交标准恢复判定。 |
| native_input20.py scheme.apply / quant / qmm | apply 后检查保存的 result；量化/QMM 后保存的返回值；调用前仅在明确尚未执行时调用原函数一次 | Native 读写状态/独占消费窗口不明、原算子失败时无合法回退。现有 context/parents 必须成对收尾，不能只吞异常。 |
| qwen38/lm_head_sampler.py、采样 dispatch | 已完成的 cast、logits 或采样结果 | 结果尚未产生时不能捏造 token/概率；不能调用原采样第二次。 |
| collective38.py reduce / collective38_native.py | 所有 rank 已完成同一 collective 序列且保留真实输出时才可返回 | 第一调用有额外 reference all-reduce。任一 rank 在其前或两次 collective 之间拒绝，简单回退 original 会造成序列错位。未经全组顺序证明的 guard 不能软化；传播异常属于 C，可能引擎退出。 |
| runner.execute_model / sample_tokens 总包装 | 只有原调用已经返回才有合法结果 | 不可在任意内部异常后返回 None/空输出或重放整个步骤。前向内部原算子异常、collective 中途故障明确列 C，可能引擎退出。 |

这些是边界家族清单，不是已经完成 49 项逐 guard 清单。每个 soft boundary 必须链接到具体 callable、源码 SHA、guard 检查行和两 rank 实测记录后才能获得资格。外层返回合法值仍不证明内部 collective 顺序安全。

## C 的对外行为（实施方案）

选择拒绝普通推理，不能让可能受污染的权重/KV 继续提供服务。共享宿主在固定边界锁存整组不可用状态：readiness 返回 HTTP 503 / PRODUCT_RECOVERY_REQUIRED；status/audit 保留 recovery_required=true、首次失败和全部 rank 明细；新 enable 和普通推理入口均结构化拒绝。诊断、审计和受控恢复操作保留。

部署 HTTP adapter 必须在请求进入调度器前检查此锁存状态；不能只把 /health 改成 503 而继续接收直接 HTTP 推理。恢复金丝雀只能由内部恢复 authority 放行，不能借普通用户请求绕过。若现有宿主无法拦截该部署的普通请求，启动时拒绝声称支持这一恢复契约；执行单要求上游摘流，不能静默继续。已在途的同组步骤只在合法返回且全 rank 顺序可证明时排空。无法返回的 C 保留原异常，允许框架退出，不主动 kill，也不承诺掩盖驱动退出。

## 实测门禁

保留原 row2、row14、18、Native20 的 A/B 强制失败测试和一项 C。新增：仅 rank1 失败、另一 rank 正常，验证无挂死且最终整组结论一致；row2/row14 各一次已写入但证据不足，标准恢复成功后下一项三循环完成。强制失败只能使用测试 authority，不经公开 FaultConfig/环境变量/普通 RPC 开放。

此改动属于共享核心，完成后 49 项全部重跑。控制面和未进入的模型分支不得靠静态数量冒充实测覆盖。

## 本轮已取得的首批证据

`experiments/q38_a2_full_20261201/guard-event-path-review-20261202.json`：5 项、22 条“机制—检查位置”证据（20 个不同源码位置），每项两个 rank。row2 两种变体各有 2 个 QMM 读取前检查；row14 有 9 个真实 KV 写入/读取检查；row40 有 7 个写入/槽位检查；LM-head 有 2 个采样检查。LM-head 的非归属 rank 不执行权重区域检查，所以没有把 rank0 的权重检查冒充两 rank 证据。

文件逐条记录 callable、行号、源码 SHA、原件 SHA、JSON pointer、owner、generation 和 request_id。证据来自本轮不可变开发快照的成功事件及其必经源码检查；这不是直接行覆盖，也没有证明错误分支的恢复行为。其余 44 项和这些机制的其他分支尚未取得逐条证明；`guard-model-coverage-20261202.json` 保留全部 49 项及其未完成状态。

已新增开发用 `model_guard_trace.py`，只对显式提供且 SHA 匹配的模型步骤检查行计数；不读取张量、不更换原算子、不吞异常、不接管已有 tracer；达到记录预算标记 truncated。尚未接入 NPU 演练，不声称已有逐行实测。控制面不在采集作用域。

## 只读采集准备（不改变运行中的窗口）

`model_guard_plan.py` 从受审安装源码产生检查位置，区分条件求值、assert/require 调用和真正进入 raise 分支；不把静态候选直接归入模型步骤清单。`WorkerModelGuardTrace` 只有在显式的真实模型/采样入口执行期间才计数，控制和初始化调用排除。安装源码须与窗口清单逐字节相符；已有 tracer 不接管，记录预算溢出或观察错误显式标记，不能当作完整覆盖。

当前窗口没有安装该 tracer，因此仍按成功事件与必经源码位置记录证据类型，不追写“实测行覆盖”。后续开发窗口将使用这套只读工具补齐实际守卫清单，之后才实施共享失败处理。
