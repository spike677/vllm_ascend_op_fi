# R0 · dev179 上游指纹、能力和许可的传递路径

本次只复核蓝区基线，未改动执行代码。起点为 `3c43f0182`，依据[修订包与回执](paired-kit-config-dev179.json)、[44 个组合](paired-dev179.md)和 [22 个历史组合](paired-reuse-dev179.md)。以下位置均指该提交，文件名省略 `.py`。B 表示 `fault_injection/b3`，T 表示 `dcatpfi_tools`，V 表示 `tools/service_validation`，R 表示 `tools/service_release`。正式目标仍为 Qwen4 专用单 API、双 EngineCore、两组有序 TP2、跨组 EP4。此处的目标、分组和具体方法属于部署适配。

## 离线反例

从外层 `outputs/blue-review-20261221/qwen4-dev179-config-review.zip` 解出 wheel、客户端和预检脚本，先验 ZIP 和 wheel SHA。用隔离 Python 和 CPU Torch 直接导入临时解包的模块，执行原函数。上游类用模块桩提供导入路径和无补丁的 EngineCoreProc，只验证判定链。没有安装新产品、加载模型、申请许可、调用设备或开启服务。

* `T/service_dedicated.verified_stack` 使用真实的 8 份 vLLM 文件副本。相对内层工作树，`config/parallel.py` 取自 `.codex-tmp/q4full/vllm`，另外 7 份来自 `.codex-tmp/source20/vllm`。8/8 摘要与 STACK 相同，原函数通过。仅在临时副本的 `v1/engine/core.py` 末尾追加 `b'\n# R0 fingerprint-only replay\n'`，两版 `ast.dump(ast.parse(bytes))` 相同，摘要从 `7d1fd5b0f520a087e26459a06f9161e5ad710f71e9e39b5c1d8380d72c32a973` 变成 `9c154beba6d0b110b9d0f7a5b4f8fcb4c3ccc09444350d08879970b79caaf2ea`，原函数抛 `DP2_SOURCE_DRIFT_v1/engine/core.py`。临时文件不可见时直接抛 `FileNotFoundError`。AST 仅用于说明本例编辑内容，不可用它替代运行时检查。
* 用原 `preflight.py` 的 `census`，输入 `.codex-tmp/paired-config21-a5c74a90/synthetic-startup.json`，SHA256 为 `d518231cd7d2e464d9f469b405828ac44dbab829d98c3b54ba0789d6aaee2dab`。运行号为 32 个 c，任务 `q4-dp-queries`，安装摘要、配置和 records 取包内 index.json。每例从原夹具的独立深拷贝开始。原记录通过，TP 成员按序为 (15,7) 与 (19,11)。只换 `scheduler_sources['v1/engine/core.py']` 为上述注释版摘要，报 `SCHEDULER_SOURCE`。删除一条 status 报 `DP2_API_WORKERS`。第四名 Worker 的 software.sha256 改为 64 个 0，或 runtime.capacity 改为 8，均报 `DP2_DEPLOYMENT`。仅给该 Worker 的 versions 新增 vllm 模拟版本也报同错。后一例说明版本字典参与比较，不能推断两版本兼容或排空能力相同。
* 向四成员夹具补最小模拟投影清单与单个虚拟站点，单测 `T/service_resident_recheck.layout`。单独修改 scheduler_sources 或模拟 dispatch.sources 均改变布局摘要，仅改 dispatch.binding 不改变，改 capacity 则改变。单测 `B/service_admission.location_identity`，保持同一身份、站点、方法、owner，仅将 operands.dispatch.sources.module 的 64 个 a 换成 64 个 b，得到两个不同的 witness。**当前两项重启任务**的实际 `T/service_ep_resident:57–61` 没有 dispatch.sources，直接进入布局的 scheduler_sources 已是风险。模拟 dispatch.sources 是防未来回归的反例。未调用 verify_origin 或签发许可，不能把这些单测当作实机换代验收。

## 从启动到回收

| 现有检查与影响 | 迁移时核对的事实和处置 |
|---|---|
| T/service_dedicated:31–47, 50–81, 991–1006, 1031–1045, 1054–1063。启动时在建立发现对象之前读取八份源码，任一不同直接中止。成功返回预设字典，写为 scheduler_sources，注册汇总还要求相等。Q4 和 V4.1 的入口共用此路径。 | 能力检查与可选文件采集分开。只记实算路径、指纹、缺失或差异及版本线索，不将新来源改写成旧常量。保留拒绝旧 EngineCore 补丁、专用实例、单 API、eager、独占和 T/service_dedicated_gate:60–99 的真实中间件链。不能证明控制契约时只允许发现与诊断，禁用相应写事务。缺源码和缺当前执行必需的方法分别登记。 |
| R/paired_kit_check:182–186, 236–254，V/paired_accept:59–75, 99–111，V/paired_q4:30–78。config 与 census 先走原生 launch → validate，collect 与两种 audit 也走 launch。另有 census 对保存视图的 STACK 等值。仅修改启动处仍会在离线复核失败。 | 保留 compare 的已审参数边界及原始 argv 摘要。原生解析只验证可解析配置和已装接口。保存的记录核采集端的实际能力与代际，审阅端的库指纹单列。单独验证预检、collect、audit、audit-held 的新旧证据格式。历史包原样保留，不用修改记录来适配新代码。 |
| T/service_replicas:108–151, 270–348，B/service_worker:37，B/service_projection_binding:194–215。组比较含 versions 字典（包版本字符串）、runtime、hardware。generation stamp 也含版本。后续阶段绑定启动原件。 | 将版本证据与执行兼容性分开。比较任务所需的能力、拓扑和有效配置，按真实成员映射分片及读者。不同版本的同一接口需逐端证明兼容。不能只比较首组或把两个 TP 组合并。保留软件安装身份、启动原件摘要、代际、成员有序性、进程身份、授权和旧绑定失效检查。 |
| B/service_admission:103–141，T/service_dedicated:516–571, 670–681, 775–781。location_identity 连同 versions 和 operands 计算摘要，多处 operands 含 dispatch。permit 逐 rank 校验 boot、时限、作用域与目标，回执再核。 | 版本化区分可审查原件和执行承诺。只把经核实的适配契约、实际角色与读者、物理闭包、调用约定、分片、安装制品及本代身份纳入新的目标证明。完整原件继续校验，不用删除任意同名字段的办法裁剪。发生实对象或分派改变须重新绑定和核许可。旧格式许可不自动沿用，新证据不足不写。 |
| T/service_dedicated:691–792, 834–958。暂停前后核双侧与全部 Worker，额外有快照预算、缓存、回滚和恢复。源码摘要不能证明这些动作完成。 | 核全引擎调用的真实符号、参数、并发和逐引擎返回语义，关流排空、原有暂停归属、前缀及编码缓存污染域、同代恢复与放流。单侧拒绝或未知结果保持隔离，禁止补发写操作。撤销已有绑定不依赖新的开启许可。原位快照保留预算、读回、局部失败回退和字节证明。 |
| T/service_resident_recheck:26–43, 53–77，T/service_ep_resident:40–82。跨代比较的 layout 会混入来源字典，参考记录、全组 boot 和字段读回另有检查。 | 未来比较可兼容的部署语义、原始加载来源、专家放置、实际对象与读取约定。参考件摘要及旧代退出、新代不重合、缓存、全员校验和新业务恢复仍为硬要求。第 2、21 行专家全范围保留 RESTART_REQUIRED，停写后保持关流。未验证换代不得算在线 clean 或通过，不增加大规模备份。 |

## 14 个任务中的直接和间接依赖

下表按修订包 index.json 的任务范围合并相同路径。列的是复核点与迁移要求，不能据此把当前原语扩到所有层、所有内核或其他机型。

| 现有任务 | 会导致误拒或掩盖分派的路径 | 需保留或补足的判据 |
|---|---|---|
| q4-dp-queries、q4-dp-persistent、q4-dp-scales | B/service_qsa_replicas:88–116 的 runner_signature 同时要求两个 Runner 文件摘要和真实方法。B/service_qsa_input:18–35, 65, 86–92 以 QSA 摘要选 direct_apply 或 module_call，另验依赖。B/service_qsa_prebound:64–92, 139–149 将 source、branch 放进 readers，汇入 dispatch、witness。B/service_qsa_replicas:138–168 再做全员相等、逐 rank witness 和分 TP 核验。 | 先核 Runner、execute_model 的真实绑定、参数含义、dummy/profile、有效行和调用时机。运行时按实际模块或直接 apply 路径区分读者，融合、热路径、共享量化输入、旁读、逻辑片和别名分别验。第 9 行先走普通分离投影与同名专家隔离。保留分片、快照、临时恢复和显式选层。 |
| q4-dp-text | B/service_text:43–47 和 service_text_replica:47–48, 71, 93 复用 PATHS、来源常量和 runner_signature。 | 分别查归一化和旋转的实际生产阶段、位置读行、参数、有效跨度和首读者。改动 QSA 文件中无关的索引分支不应单独关闭已经独立证明的读者。 |
| q4-dp-cache | B/service_qsa_cache:33–34、service_gdn:47–70, 112–113、service_cache_replica:76–83, 119 校验 Python 来源、QSA、GDN launcher 和 Runner。 | 核独立或融合写、页槽、对象/流、代际、真实后继读者和快照恢复。GDN 延迟加载应留未绑定，正常解码后再核加载路径、映射、实际提供库、ABI、符号、所选后端与实调。不能只把 .so 摘要判断删除，缺 Native 证明时限制该角色。 |
| q4-dp-head | B/service_vocabulary_site:34–35、service_head_replica:58, 98 复核固定源码表与 Runner。 | 分开核真实 LM Head 权重归属、有效分片和 padding，按两个 TP 组分别验投影、汇聚和首读。TP1 缺汇聚留缺证。权重小块回滚和瞬态操作恢复独立保留。 |
| q4-dp-roles | B/service_gate:62–69、service_mlp:55–57、service_sampling_site:50–51, 103–127，B/service_local_roles:90–115 还跨成员比较 dispatch 和 Runner。 | 各自核共享专家分片裁剪和 down_proj、实际 MLP 输出与后继、随机行真实计数与最终消费。第 24 行 Qwen4 计数复用、V4.1 指数噪声分开。同名不代表读者和计算一致。 |
| q4-dp-attention | B/service_destination_site:35、service_attention_replica:54–55, 91 对 sources、QSA 和 Runner 共同判定。 | 分开核门控前真实输入、HC 或 o_proj 的具体读边、实际有效行、物理补位和未写区域。保留已有第 26、28 行输出差异记录，本轮不增加归因实验。 |
| q4-dp-sum | B/service_tp_site:99–111, 126–152, 178–183 用 PATHS 判投影，并要求投影、读者、通信器、基类和 dist 的来源相符。B/service_tp_replica:23–45, 49–81 还比较去掉组字段后的整份 dispatch，并在 try 之前核 Runner。 | 组内核实两组有序 TP 的真实进程组、设备、操作、发收、dtype、count、流完成和投影后首读。组间只比任务所需语义，组名和成员按各自实测。排除控制 MAX、EP、ReduceScatter 和预热。Python 入口命中不证明 HCCL 实调。 |
| q4-ep-stack、q4-ep-routes | B/service_moe:91–104, 135–149, 197–203 只读路径会因摘要不同略去注册表结果。V/replica_routes:175–186 还检查来源及 source_matches_registration。B/service_moe:235–259 与 service_expert_binding:198–216, 231, 270–279 以模块名和 SHA 校验第一处，再以类和格式限制其余层。sources 进入 dispatch、ticket 和 witness。B/service_expert_replica:131–175 校验整份 dispatch。 | 只读发现分开报告注册、实际分派和消费。按实际层和步核选择器、prepare 行映射、逻辑到物理专家、W13/W2 参数、逆排、组合、回程与读者。源 DP 有效、TP 复制、空载承接远端和 padding 分列。AllGather 的证据不能代替 AllToAllV、MC2 或融合路径。缺内部写读关系只限制该分支，融合 W2 补证后排。 |
| q4-ep-resident-codes、q4-ep-resident-scales | T/service_dedicated_worker:370–389 在 identity 阶段建立专用 Resident。T/service_ep_resident:40–82 校验 manifest、专家布局和实际绑定，跨代路径见上表。区别于同名临时专家和普通尺度。 | EP 放置、权重来源、W4 码域或尺度派生、受影响物理区、未改字段、真实持有与消费保持硬约束。全范围仅允许预声明的独立重启恢复流程，无权自动重启。 |
| visual | B/service_visual_site:34–68, 81–106, 109–123 先比来源，再判模型、Conv3d 或 Linear。组内和 T/service_replica_target:33–79 的跨组比较、witness 均含来源。 | 真实类与方法链、投影形状、stride、bias、权重别名、图像额度、有效图块、位置读者及局部编码缓存逐项证明。Qwen4 Conv3d 与 V4.1 Linear 不共用布局判据。仅视觉不兼容不应拦截无关文本。 |

**共同影响面**　runner_signature 由多个角色调用。上述三项普通投影及 text、cache、head、roles、attention、sum 共九个任务复用它。T/service_dedicated_worker:360–369, 390–415 在 Worker identity 阶段构造库存，故应先验证发现和启动入口，不能等到 inject 处再补。保持运行期分支复查，任一必需成员能力不足时拒绝该项整服切换，不能把未核实份额当零命中。

**版本与身份不同层**　B/service_projection_plan:72–96、T/service_install:16–52 的发行包归属、契约、RECORD、清单资源摘要保留。B/service_projection_binding:35–42, 316–332 的模型元数据、几何和显式 dummy 是目标来源判断。新配置或新层先留 unverified 和缺失项，允许只读解析，按受影响角色核实几何、量化和绑定，不沿用其他制品的许可。T/b3_host_entry:7–37 和 T/service_api:60–72 的版本分支属于既有启动器路径，不能将其误计为专用实例的原生 vllm serve 路径。B/service_v41_stack:86–127 为 0.34 静态比较，runner_candidate 的摘要匹配本身不能证明适配，0.32 的验证也不能代签现场。

## 拆分后的退出条件与回退

1. 等价迁移先重放封存成功、失败、首错、任务和恢复策略，包含上面的注释版误拒。独立记录该阶段基线。改变指纹行为时另开提交和测试，不能用新预期替换初版测试或调整旧回执摘要。
2. 新判断至少覆盖“只改注释，实际能力不变”“文件不可见但已加载能力可核实”“同摘要下实际方法被替换或布局改变”。前两例继续发现并标出证据差异，完整能力和当代许可具备后才走写入。最后一例必须拒绝受影响写入。另核缺算子、共享旁读未隔离、别名、读者布局改变、缺第二引擎成员、过期许可、恢复不明和安装制品不一致。只看到签名、库已加载或注册条目不能计实收。
3. 先核对应的整服控制能力，再对同一任务核公共计算、位置和部署契约。未知分支明确列出缺的是哪个能力、应观察的对象及下一步。缺真实消费时不能授予资格，已有写入则按既定回滚与隔离执行。
4. 回退基点为原 dev179 wheel、封存客户端和修订验证包。只在无在途或已安全收尾后换回原组合，按原身份重核，不能用旧许可恢复新代，不能靠切换代码解除未恢复的现场隔离。未申请新的设备、现场、重启或发布权限。
