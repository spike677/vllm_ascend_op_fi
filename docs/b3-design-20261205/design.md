> 最新执行以 [语义范围与两窗口顺序](scope-policy.md) 为准（f0e63623）。首窗口仅 18/2、正常缓存、无 NLL/PPL；旧的尾层/全 cache 方案已撤销，下文未改写段落仅为历史设计。

> 当前执行以 [五项试点](pilot.md) 为准。负责人 33edddb3 已批准实现及卡位释放后的 A2 验证；下文历史设计中的待审阅状态已撤销。47 配方仅五项进入本轮试点，其余不扩展。

# B.3 原语、双运行模式与快速路径设计（五项日常模式试点已批准）

负责人附件6befd6c3已同意两种模式和快速路径。本稿仍是接口和实现计划；新配方、固定范围和预算见修订后的 variants.md / scope-policy.md，负责人已批准五项试点。B.2 截图服务已正常停止，发布版本不变。

## 1. 同一故障实现，两种启动模式

候选配置字段 `execution_mode: daily | acceptance`，B.3 新部署默认 daily。该字段属于启动配置 SHA、Worker 启动握手与资格绑定的一部分，不能通过每条 dcat 命令或热修改环境变量切换。所有 rank 必须一致，缺 rank/模式不一致时不开放控制入口。B.2 配置迁移必须生成新部署身份，不能让旧配置被新默认值悄悄重新解释。

切换：完成当前测量 → clean → 全 rank 审计归零 → 停服务 → 修改启动配置并生成新身份 → 重启核验。故障开启、测量未关闭、恢复未证实时禁止切换。用户仍使用 `dcat "show/inject/query/clean <机制>"`，测评仍由 dcatpfi-effect 独立控制。

| 检查/行为 | daily 默认 | acceptance | 为什么可移动或不可省 |
|---|---|---|---|
| 模型/软件/Native/技术模板完整身份 | 启动时、身份变化时全量核验，缓存不可变结果 | 每次控制操作按现有完整路径核验 | 缓存只在同一 Worker boot ID、对象代际和文件身份下有效 |
| inject | 目标配方、会话owner/代际、目标对象/存储、hook归属、资源预算及组一致性 | 上述检查加全量身份/目录核验 | 目标动态信息不能缓存成永久许可 |
| 目录 | 启动构建只读目录；list只读缓存；inject不枚举其他48项 | 保留完整审查目录 | 目录与目标启动证明分开，避免反复生成全目录 |
| 许可/资格 | 从验收生成的登记验证精确配方与部署；未登记仍按明确的未验证环境/许可策略，绝不自动授予 | 正式登记或适用的验收许可均验证；资格写入仍只由验收证据批准 | daily不等于绕过准入；失效、过期、模式不匹配不能跳过 |
| 调度暂停 | 只在持久权重/KV改写的控制边界使用本宿主 pause(wait) | 保留验收边界 | 瞬态站点仍要安全发布和排空，见下节 |
| 热路径 | 同一原语函数；设备计数和完成事件，固定内存环，禁止逐调用cpu/item/tolist/哈希/对照算子 | 同一原语函数加 TraceSink，逐次CPU参考/字节/消费者证据 | 观察代码不能修改输入、消耗业务随机数、改变原语参数或调度次序 |
| query | 固定控制摘要＋设备计数一致快照；离线详情路径 | 有界摘要＋分页/落盘详细证据 | query允许汇总同步，不把该同步挪到每个token |
| clean | 排空读取，物理字节恢复校验，解绑/租约清零，全rank结果；不自动生成测评请求 | 同样恢复加独立测评工具 off/health 精确恢复证明 | daily缺少测评证据，不能声称本轮完成资格验收 |

身份缓存防失效遗漏：Worker 重启、模型重载、quant_method/forward更换、对象或storage代际变化、软件/Native文件变化、加载新adapter/plugin时立刻撤销启动证明。非受控热加载部署不开放缓存快路；缺少可靠变更通知时必须退回全核验，不能靠“PID没变”判定未变。所有控制请求含 call_id、owner、generation、mode、recipe_sha 和 expected_ranks，回包按 rank 交叉核对。

## 2. 共享原语接口

建议新增模块边界（尚未写实现）：`primitives/numeric.py`、`bits.py`、`precision.py`、`indexing.py`、`structure.py`；上层 `recipes` 承接49条B.2映射（相同整数位宽档已批准去重为47个新名字）；`targets` 仅解析真实模块/区域；`lifetimes` 管理权重、KV和瞬态对象；`observers` 分 daily 计数与 acceptance 取证。原语不读owner、不找模块、不调RPC、不决定资格。

概念签名：`apply(tensor, frozen_recipe, selection, stream) -> replacement, DeviceCounters`。原始dtype、shape和device明确；是否原地修改由目标/生命周期层决定，不由原语私自更改。CPU参考是测试实现，不在daily前向调用。所有参数写入配方SHA，无用户强度档位或任意表达式入口。

| 原语组 | 唯一实现的数学定义/固定参数类型 | 必测边界 |
|---|---|---|
| 数值 | x×a、x+b、x+noise、常数/零、clip(lo,hi)、-x | 零、±0、非有限、溢出、strided张量；噪声用独立seed派生，不消费采样RNG |
| 位级 | 按dtype整数视图 XOR/AND/OR mask；选择符号、指数、尾数或定点位 | BF16/FP16/FP32端序与掩码、NaN payload、越界位拒绝；数值转换与存储bit操作分开 |
| 特殊值 | 选择区写 NaN/+Inf/-Inf | 非目标字节不变；模型传播允许但API输出路径需能结构化报告非有限，不能杀引擎 |
| 精度 | cast往返；fp8 E4M3FN/E5M2 明确饱和/舍入；int8/int4量化反量化；保留k位尾数；nearest_even/trunc/floor/ceil | int4 packed存储与fakequant区分；scale零、subnormal、BF16穷举位模式；只改变声明目标 |
| 索引/地址 | 有界gather/roll/置换；已有归属范围内的scatter重定向 | 绝不生成任意指针；shape/别名/页面代际验证；重复目标写入顺序固定 |
| 结构 | 选定token行、head或专家贡献的mask置零 | 不删除张量维度、不改collective参与者；Qwen稠密MLP不冒充MoE专家丢失 |

“最高档”按故障库行的类别和位置定义一个强效果配方，不受B.2名字里的0.5、k=3、int8等弱参数约束。B.3用新名字，固定参数和最小候选范围写入recipe SHA；不提供用户强弱档。先尝试强参数加少量站点，未达短请求效果则在完整恢复后修订固定配方继续验证，不直接以仅NLL/PPL变化收口。保留真实类别，不能给重量化等项任意追加NaN。旧B.2名字不静默重定向，新资格另验。

## 3. 目标与恢复协议

**权重/scale/LM-head**：启动时锁定所有真实消费者和派生副本；inject预先核算全部物理storage字节、快照校验空间和替换工作区。全rank预算通过后排空，拿独占租约，按块保存原始字节，在启用时只写一次；开启期间所有请求读修改后的权重。daily不安装每个token的读者对照hook。已有框架执行事件提供读者排空；若无法证明相关stream全完成则该项不能快路。clean按同一storage代际恢复、验证原始字节、刷新/恢复所有派生副本、清租约。不能在重载的新对象上强写旧快照。

row2撤回全量权重方案。首个固定候选只改最后两个full-attention o_proj，快照先以64MiB/rank、工作区256MiB/rank做预算；以真实物理分配及派生副本核算，不能用逻辑tensor字节替代NZ分配。范围超预算或有未知副本时写前报告，不能少备份。强效果不足时先clean，再修订配方/范围与SHA，最多8层的预定候选梯次也要重新核算；不自动扩成全模型。

**激活/瞬态scale/logits**：在已有真实调用边界使用private replacement，能用私有参数直接交给真实消费者时不修改共享输入；需要原地语义的项保留租约与同stream事件恢复。无全局调度暂停不等于在半个前向中修改Python hook：采用启动预装的轻量dispatcher、固定模型步骤边界发布配方版本、原子切换active generation；同一步全rank一致。在途旧generation读者完成后再退役hook/缓冲，clean可等待这些读者但不调用全局pause。无法证明步骤边界的站点标 UNSUPPORTED_FAST_PATH，不靠并发重试碰运气。

**KV**：仍限定现有16层full attention、prefix cache关闭、已验证串行组合。先证明请求→逻辑slot→物理page→分配代际；生产/故障改写/消费用同stream顺序。污染持续到同一请求的后续token是预期效果。请求结束/释放屏障先停止该请求读写，再还原租约区域并校验，然后才允许页回收；不能覆盖合法后续token写入或新owner复用页。daily可去掉全cache每步CPU哈希，不能去掉区域归属、合法写入冲突、恢复字节校验。KV的控制启停才用pause，不能每个token暂停整个服务。

**通信**：只变换已审真实通信输入/Native缓冲，保持TP组、dtype、count、调用顺序和collective种类不变。错误flag在预定组边界汇总，不由某rank根据计数改变collective分支。一个rank拒绝时其余rank不会继续进入未配对collective。通信恢复及计数在完成事件后，不能在异步HCCL仍读内存时释放。

## 4. 日常计数和失败边界

保留八计数定义 observed/eligible/attempted/applied/changed/consumed/restored/failed；另列 changed_elements。设备计数用固定int64 buffer，事件记录只保留有界状态，不增长逐请求tensor快照。静态eligible由元数据判断，数据相关验证由设备布尔flag决定：非法时原语返回原值/合法已计算结果并记失败，不用 `.item()` 决定前向分支。query在固定边界读一份已完成epoch快照，各rank分别可追溯，再展示汇总。applied按写入次数；持久权重每次启用写一次，consumed按真实读者调用计，不能拿token数估算精确QMM次数；若缺少无需Python hook的真实读者计数，返回unavailable，试点不冒充计数齐全通过。

性能模式也不能削弱A/B/C：写前确定未改动为A；已写在标准边界成功排空/恢复/清租约为B，项目仍FAILED；未知或恢复失败为C，readiness不可用、拒绝新enable及普通推理。控制面仍可status/audit/clean；回显说明原因与clean/重启下一步。原语失败只在能返回合法值且不打破rank同步的边界软处理；否则继续按C隔离，不能吞掉异常假装成功。模式比较采用同输入和同配方的fault数学结果，取证多少不得改变故障值。

普通激活不暂停调度，但C隔离必须是实际入口/Worker执行屏障，不能只改health字段。接入直连vLLM API时需在现有可信入口提供失败拒绝接线；若只能在宿主报错而无法阻止普通流量，该站点不准发布daily。这是B.3需改Worker/宿主共同设计的部分，不沿用B.2“只改显示”的范围。

## 5. 性能和测评的区分

源码可见开销：`approved_quant.py` 每次拷CPU算参考/哈希/paired_output；`activation_quant.py` 同一QMM执行control和fault，频繁同步；`weight_body_provider.py` 的Reader每次计算control；`kv_quant_loss.py` 在CPU上量化并拷回。这是静态定位，不等于已经测出各自耗时百分比。

日常性能路径不运行这些逐调用参考。只安装目标配方，启动结果复用，全rank启停采用单一协调call_id而不是两次重复建客户端和目录。恢复及身份变化仍可耗时；目标“几秒到十几秒、接近正常”是试点要测的目标，不是先写成保证。

`dcatpfi-effect` 独立开启后会增加取证开销，即使服务处于daily。试点先在测评关闭时测真实短请求tokens/s，再开测评取得原4题的ΔNLL/PPL，分两列报告；不能用测评时的慢速证明daily快路失败，也不能拿无测评速度掩盖测评成本。测评不授资格；acceptance＋L3才授资格。B.2当前工具有“只打印详情路径但不打印失败原因”和缺少长任务进度两项工具问题，B.3计划增加阶段/完成题数/退出码摘要；不在截图期间热改现有服务。

## 6. 资格、8 token和验证范围

B.3改动原语/范围/模式核心，必须新实现SHA、配方SHA、技术模板、登记身份；不直接沿用B.2的49项资格。第2步仅开发证据。4/8 token在B.3试点部署中显式列明；超过该配置的请求仍按它的范围拒绝，不能修改B.2门禁。第38行历史16-token部署另保留补充对照，不把短试点的范围写成所有部署的统一限制。

设计后先跑纯CPU数学参考、两模式同值对比、存储/页面代际、单rank拒绝、foreign pause不恢复、动态身份失效、计数溢出/查询并发/清零、数据flag失败不重放等负例。四代表实机后负责人确认再改49项；最终按原语和目标选代表实测，并用服务器队列完成49项acceptance单循环与新L3。设备计数必须与验收计数对齐；不接受为速度减少命中范围却不记录。
