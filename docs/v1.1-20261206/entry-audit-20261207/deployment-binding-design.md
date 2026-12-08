# v1.1 共享入口契约与部署绑定设计 v2（已批准实施）

2026-12-07 附件11d7bd49已批准本设计及A/B/C范围。实现位于独立分支codex/blue-v11-contracts-20261207；rc1冻结不变，不打标签、不切LATEST。A先做，B/C静态和CPU可并行，底座未通过的部署不注入。当前状态见implementation-state.json。原审计证据保留。

## 1. 单位、去重及四种报告

|单位|数量|唯一用途|
|---|---:|---|
|故障库行|41|覆盖：29执行、2配置、10本版未执行及原因。覆盖计数不等于新部署通过数量。|
|公开名|65（内部67）|用户能力与四态；同名的三个视觉内部配方不能漏验或多算三个公开名。|
|入口契约|38|共享适配工作量、绑定及变更影响。由原清单74条文字描述规范化，保留全量追溯。|
|公共底座|1套|启动器、全局拦截与控制面（C23/C36/C37/C38）；任一失败禁止所有名字。C20页屏障只影响KV依赖。|

74条是字面去重结果，包含16种角色发现描述、同协议的多种环节写法，也包含division/collective等复合描述；不是74个独立可适配协议。此次归并、拆分得到38个契约，逐条见[契约清单](entry-contract-catalog.md)与[机器映射](entry-contract-catalog.json)。原[335格审计](entry-inventory.json)保留不改，335和守卫数量仅为审计索引。覆盖原因见[四口径报告规则](reporting-units.md)。

## 2. 一契约一绑定，配方只引用

契约定义输入/输出角色、消费者、恢复、失效条件和固定执行层；**不包含某个部署的指针或某个公开名的私有副本**。共享契约的实现与审查按版本入库。

```text
配方：数学/参数/版本 + role_ids + contract_ids + 受审条件分支
                          ↓ 引用
部署：environment_identity + role_bindings + contract_bindings[contract_id]
                          ↓
        公共底座通过 → 按依赖推导65名状态 → M2开启/恢复验证
```

部署内以 `(deployment_identity_sha256, contract_id, contract_version)` 为唯一键；一个绑定列出所有实际 site、分支和 rank。65个名字不各自复制schema、地址或恢复协议；逐配方五环节仅是指向同一绑定的审计视图。多个配方可绑定同一契约的不同target子集；子集由角色规则选择，不让用户传裸地址。

档案结构见[示例JSON](deployment-profile.example.json)。关键字段：

|层次|字段|
|---|---|
|environment|镜像digest、框架/torch_npu/CANN/驱动/芯片、源码/二进制/模型量化制品SHA、真实TP/EP/CP/PP组、启动和插件选项|
|role_bindings|完整类型/MRO、实际forward函数、签名、I/O与配置约束证据、候选/排除清单、模型族声明覆盖的SHA|
|contract_bindings|固定层、选中site/分支/rank、完整schema和参数角色、生产/消费关联、恢复协议版本、证据SHA、失败原因、失效依赖|
|recipe_references|内部ID、公开名、数学身份、角色ID、契约ID及受审分支；不复制contract_bindings|
|validation|本部署baseline→fault→clean→恢复、负例和全rank回执索引；只读通过与注入命中分开记录；不自动授L3|

同一契约绑定失败，要能列出受影响名字；不把65项重复改写当作适配。缓存依据是契约版本、实现/环境/角色身份和依赖图，不是“上次同名成功”。重启可复用静态审查，live对象/指针/owner/代际必须重建。

## 3. 执行层固定，不跨层自动降级

配方的执行写入层由机理确定，模块/dispatch/native/control各司其职。角色发现所在层不等于写入层。已在用的效果代理如row28/39继续按原身份记录，不能更名成原机理复现。

- 同层重定位允许自动发现候选；完整契约和所有前提通过后才绑定。找到同名算子不算通过。
- 换层必须建立**新配方版本、负责人批准、标注“效果模拟”**，并独立验收；不能沿用旧资格。此轮A/B/C不含跨层授权。
- 没有可观察的同层边界，标“不支持”并给原因；禁止默认下沉Native。维持某种dtype/shape的输出也不能证明存储丢写、KV错位或原生通信机理。
- 20/26/41去Native评估仅是后续候选。即便Tensor.copy_看起来同数值，切层也按上条处理；本轮继续使用已审Native协议。

## 4. 分派层按真实数据流匹配

获批实现后，先用不注入的受控请求录下**实际执行**的算子。各profile和实际分支分别覆盖；一条短文本不能代表B8、视觉、长prefill和decode。名字/后缀/regex只缩小候选集，不能单独触发binding或放行。

每条事件至少记录：完整namespace/operator/overload/schema（含默认值、返回与alias/write annotation）、实际参数角色和位置、dtype/device/shape/stride/storage offset、真实producer与consumer的调用ID、copy/alias链、site/frame/request/owner/gen/rank-group、有效/padding行、stream/event和生命周期。live地址仅用于该次关联，跨运行记录身份摘要而非可复用地址。

匹配顺序：候选 → 参数角色与schema → producer/consumer链 → 固定执行层 → 消费/恢复边界 → 全rank一致 → 只读绑定结果。歧义为unknown，已证明语义不同为unavailable。非法namespace、同名不同overload、缺producer、复制被误当消费、异请求/异代数据、未观察的融合分支都要有负例。

例如DQ→QMM要求同一次量化值与scale成对消费；Prepared要求保留真实浮点producer，不从INT8倒算。FIA与PA分契约；噪声division与collective分契约；MLA `written_kv`不能作为“多余参数”忽略。

## 5. 模块角色识别与前提

不按 `self_attn`、`language_model`、`o_proj` 等属性名决定角色。按类型/MRO、真实forward签名/函数对象、观察到的输入输出及其与模型config（hidden、head、vocab、patch、quantization等）的关系共同判定。模块路径保留作定位结果，不是语义证明。

模型族可以提交**声明式角色覆盖文件**：角色ID、候选类型/签名谓词、I/O/config关系与排除规则。它不能执行任意Python、提供原始地址、覆写契约层级或跳过消费者证明。覆盖文件进入身份；结果冲突/多义时unknown。

W8A8/真实INT8、GDN、M-RoPE、视觉塔、固定3072/5120宽度、特定ND布局等是配方前提。已证明不存在就unavailable+具体原因；证据未取得是unknown。无GDN的模型不因此阻塞不需要GDN的配方，但专用GDN依赖不能假装满足。generic20也不能绕过MLA当前白名单与cache/物理权重前提。

## 6. 状态派生与公共底座

按以下优先顺序计算，输出阻塞契约ID、环节和具体原因：

1. FND01的C23/C36/C37/C38任一组件失败/未知：全部禁止开启；失败为unavailable、未查清为unknown。C状态另外报告readiness不可用、recovery_required及处理办法。C20缺证只阻止KV依赖，这是负责人39839cdc批准的依赖拆分。
2. 配方前提不满足或必需契约已证实不支持：unavailable。缺rank、未知绑定或需要的分支缺证：unknown。条件分支由真实运行配置/数据流决定，不能挑能通过的一条。
3. 底座与角色/契约只读绑定全通过，但缺本部署完整故障+恢复证明：available_unvalidated；按已批准M2有界验证开启。零命中/消费不足标准clean；无法恢复则隔离。
4. 在同一精确身份下完成全rank效果/消费/恢复/审计及范围负例：validated。一次inject命中仍保持开启，不能立即提升成恢复已验证，更不等于L3。

公开名引用多个内部配方时，按声明的完整集合聚合；`vision.compute_precision`的三个内部ID不能只验一个就宣布全名validated。部分支持只能明确列子范围并经版本审查，不能默默缩小原公开名。脚本原因码稳定，人读版不输出内部审计计数充当能力数。

## 7. 换环境及 .87 工作量

|变化|先做什么|复用边界|
|---|---|---|
|仅换模型|角色/制品/前提只读普查；重绑定实际数据流|不能只因镜像相同就复用原张量布局、消费者或页归属。语义不变的源码/ABI审查可复用。|
|仅换镜像|公共底座优先，再审受影响契约与Native ABI|无须重做65份adapter；旧SHA不符可按规范AST/完整语义审查，不仅换白名单。|
|模型镜像都换（.87 V4）|完整只读普查并给38项绑定报告|未得到绑定结果前不给注入指令；新MLA/MoE/压缩cache不强套Qwen角色。|

[逐契约估算](onsite87-contract-work.md)：6个复用候选、17个参数/契约复审、4个同层位置/分支复审、2个ABI检查后决定是否重编、9个未知前提。13个拒绝守卫实际关联11个契约，不能当作所有工作量的上限；.87全38项现场绑定均未在本轮验证。

现有M5-r2已经提供HCCL/postwrite构建和无设备检查，无需再造相同工具。先查架构、ABI、符号与依赖，不兼容再重编；版本号变化本身不构成重编证据。INT8物理恢复直接依赖ACL，即使没有自建.so也须审查。

## 8. 第一批 A/B/C（已批准）

详细契约清单、依赖、完成标准和暂不实施项在[批次确认单](first-batch-approval.md)。A共4个底座契约，B共19个计算/存储契约，C共15个KV/attention/Native契约，互不重算，合计38；各契约固定前提不成立的部署绑定允许以不可用闭合，不要求硬适配全部模型。

每批先CPU/只读证据，再A2旧组合回归，再由负责人安排.87现场。全局底座未通过前，后批可并行做静态设计和CPU，但不开放现场注入。无法适配的契约保留原因及影响名字，不扩大执行层、数学或范围；新需求另列。

A新增独立模型能力清单：实际配置、模块树、attention/MLA/MoE/GDN/视觉/量化及存储布局/RoPE/词表/关键宽度/TP、EP、CP、PP，未知字段保留unknown；不按模型名字决定可用性。每契约列依赖公开名，每部署报告绑定x/38及65名四态。B优先C01/C02，再C04–C07、C32–C35、C08/C09、C10、C13–C15、C22、C24；C03按实际GDN消费需要处理。无语义随机扰动仅是后续新类别候选，不给现有配方提供降级路径。


## 9. TP修订（附件39839cdc，优先于原v2口径）

C20不再是全局底座，只被C16/C17/C21/C31及generic KV依赖。当前b3_engine在TP≠2时不安装页屏障；不影响非KV运行。待页屏障/归属的N-rank协议验证前，KV保持unknown且禁止开启。词表、KV、TP4/TP8通信和B8不能仅因未验证而记不可用。TP1通信、max_num_seqs=1的B8、固定宽度不符按实际事实记不可用。正式L3登记仍限定TP2。

B补C33的N-rank实际词表范围和C23/C24组检查，C补C17头/页归属及C25实际组。成员来自实际组，不按0..N-1假定；执行前全rank元数据一致性门禁保持。

2026-12-07 状态展示补充：底座未知仍禁止全部开启；单项已有确证的机理不成立（TP1通信、B8容量1、已知宽度不符、无视觉塔等）保留unavailable及具体原因，不被底座unknown覆盖。没有确证的项继续unknown。该修正只改变拒绝原因的精度，不开放任何入口。

## 2026-12-08：数据化边界

契约维度标注与只读环境影响报告见 [deployment-impact-report-design.md](deployment-impact-report-design.md)。目录中的生命周期与恢复字段仅为说明，不参与执行。暂不建立模型族、CANN 或硬件档案，不使用配置放行；未来确需模型族档案时采用封闭格式、SHA 身份绑定、随候选回归、归档回放和无继承组合。
