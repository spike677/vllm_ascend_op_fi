# A2组件模型审批稿

状态：DESIGN_ONLY_PENDING_APPROVAL。依据负责人附件936a7dbe，先设计、后批准，再改产品。已启动的RunnerAdapter未提交草稿保存在 `.codex-tmp/af-runner-draft-before-a2-20261209/`，产品工作树已恢复；未打包或上卡。A阶段已推送ff49e1b2。

本次交付是接口与离线夹具验证。38个契约、29个数值原语声明、65个公开名的原目标集合已列出。新目标解析器尚未实现，不能把保存旧目标集合称为新旧解析器等价通过。原语数学、现有适用条件、现场绑定和恢复协议均保持当前产品行为。

## 1. 统一数据模型

组件分为九个功能维度和一组共享控制条件。模型名、镜像版本是证据标签，不是选择分支。

`ProbeInput`：安装源码/实际函数对象身份、inventory的config/modules/parameters/geometry/topology、原始执行帧与算子事件、运行配置、证据SHA。每项事实记录 `source_kind`（source/config/live/review）、rank、boot_id、frame、现场字段和SHA；缺字段不填默认的通过值。

`ComponentCandidate`：`dimension`、`implementation_id/revision`、`matched_facts`、`missing_facts`、`reason_codes`、`confidence`、`semantic_role`、`proxy`、依赖契约、失效条件。confidence仅排序，不能授予通过；多个候选无法消歧时返回UNKNOWN，不能挑最高分静默启用。

`DeploymentProfile`：分层/分site保存组件候选与状态，允许一个模型混用多种attention、量化和布局。每个site绑定rank、参数角色和真实函数，不设全模型单一“W8A8=true”来代替逐层匹配。

`ImplementationBinding`：接口版本、实现版本、源码闭包身份、实际函数对象、site/rank/boot、消费/恢复证据及失效条件。源码相似只能生成候选；当前进程的完整证明才能形成绑定。接口定义不含任何预置PASS。

## 2. 维度接口与probe判据

| 维度 | 输入事实及接口 | 选中实现的必要判据 | unknown原因代码 | 所属契约 |
|---|---|---|---|---|
| Runner | 实际类/MRO/函数、scheduler notice、prepare后的batch/state slots、logits indices；`begin_step / prepared_rows / begin_sample / logits_rows / end_sample / drained` | V1真实input_batch与inverse一致；V2真实prepare返回、idx_mapping与状态槽一致；frame/请求代际及采样顺序完整，非草稿有效行与logits行可精确对应 | RUNNER_IDENTITY_UNREVIEWED、PREPARED_ROWS_UNPROVEN、SAMPLE_FRAME_MISMATCH、LOGITS_PADDED_ROWS_UNPROVEN、RUNNER_NOT_DRAINED | C09/C22/C36 |
| Attention/cache | 实际backend、writer/reader schema、cache张量、metadata、owner组；`describe_cache / writer_rows / reader_regions / before_release` | FIA、paged、QSA、GDN等分别给实现；真实writer→slot→owner→reader→release全链，不能凭算子名字判等价 | BACKEND_IMPLEMENTATION_MISSING、CACHE_OWNER_GROUP_UNKNOWN、WRITER_READER_JOIN_UNPROVEN、RELEASE_PROTOCOL_UNPROVEN | C11–C21、C29；C31跨Native |
| Storage | 参数dtype/逻辑shape/物理format/stride/offset/packing；`logical_view / read / encode / write_owned / restore_exact` | ND连续与子区域边界；NZ的实际物理映射；int4位序、符号、分组、scale和共享字节；BLNHC的各维/slot映射均有证明 | PHYSICAL_LAYOUT_NOT_OBSERVED、PACKING_UNKNOWN、SHARED_BYTE_OWNER_UNPROVEN、LOGICAL_PHYSICAL_MAP_UNPROVEN | C32–C35；依赖C16/C26等 |
| Quantization | 实际scheme.apply及量化元数据、DQ/QMM事件、输入/scale配对；`describe_quant / pair_operands / prepared_input` | W8A8 dynamic与prepared两条已审路径；W4A8、groupwise、MXFP8各需独立实现，不能只替换类名或dtype | QUANT_METHOD_UNREVIEWED、SCALE_ROLE_UNPROVEN、GROUP_QUANT_IMPLEMENTATION_MISSING、PREPARED_CONSUMER_UNPROVEN | C04–C08 |
| Topology | 模块树、父子关系、config几何、真实I/O和producer/consumer；`role_candidates / target_spec` | 识别full/GDN/QSA、dense/MoE、独立norm/gated residual、视觉；等价角色与代理分开，JSON只补充候选 | ROLE_AMBIGUOUS、ROLE_GEOMETRY_UNPROVEN、OPAQUE_FUSED_ROLE、MODEL_COMPONENT_ABSENT | C01/C10及其他契约的角色依赖 |
| SpeculativeFrame | 草稿/目标batch、draft count、accepted/rejected映射、回滚通知；`draft_rows / target_rows / commit_rows` | 本批只定义接口；MTP关闭可识别为disabled，开启没有完整实现时unknown | SPECULATIVE_FRAME_IMPLEMENTATION_MISSING、ACCEPT_REJECT_ROW_UNPROVEN | 扩展C17/C36，不删现有拒绝 |
| Determinism | 部署/请求/配置身份、重复基线、同历史logits、开关实际生效证据；`baseline_profile / compare_effect` | 描述确定、非确定或资料不足；N2阈值须另批，不能影响字节/lease/审计的严格条件 | DETERMINISM_PROFILE_INCOMPLETE、NONDETERMINISTIC_BASELINE、COMPARISON_POLICY_PENDING | 跨数值验收；不伪造新L3契约 |
| Operator | 完整schema、参数角色、alias/copy链及真实读取；`classify_reader / alias_edge` | 算子类别必须带schema与角色审查；名称字符串仅定位，保留现有Consumption | OPERATOR_SCHEMA_UNREVIEWED、NUMERIC_READER_UNPROVEN、ALIAS_CHAIN_BROKEN | C02/C03/C24 |
| Native | ABI、真实库/符号/函数、参数槽、region限额；`describe_binding / acquire / consumed / release` | 固定ABI与实际库、schema、参数槽匹配；不同算子不能靠通用hook替代Native语义 | NATIVE_ABI_UNPROVEN、PARAMETER_SLOT_UNPROVEN、NATIVE_REGION_LIMIT | C25–C28/C30/C31 |
| SharedControl | TP组、宿主入口/owner、排空、fence、审计 | C23/C37/C38仍为所有名字的共同前提，两个rank完整证明，保持首次错误 | TP_GROUP_UNPROVEN、HOST_OWNER_UNPROVEN、RECOVERY_REQUIRED | C23/C37/C38 |

### Cache描述必须覆盖的内容

`cache_id, cache_group_id, owner_group_id, logical_axes, physical_layout, writer_signature, reader_signature, slot_to_address, page_generation, request_generation, valid_rows, lifetime, alias_regions`。QSA主cache、压缩cache、环形尾部不能共用一个推断owner；GDN/KDA循环状态不是普通K/V页，不可套用FIA租约。压缩索引的整数编码必须先解释，不能把原始多重集相等当语义选点相等。

### V1/V2 Runner样板

V1现有包装流程逐点搬迁，不改运算或消费证明。V2仍有scheduler.num_scheduled_tokens，变化在prepare返回和采样关联；sample_tokens会清空execute_model_state，所以入口必须保存并校验本帧batch。LM-head补齐行和prompt-logprob额外调用必须单列；不能靠行数相近推断归属。空housekeeping不增加TP collective；prepare或sample的单rank拒绝必须在固定边界全组同退，不能一个rank抛出、另一个继续进模型collective。

## 3. 契约拆分

完整38行见 [contract-split-38.md](contract-split-38.md)，机器版 [contract-split-38.json](contract-split-38.json) 保留每个实现的原始source refs、SHA、消费/恢复条件和依赖名字。

例如C16的接口是“真实新K/V writer、有效token、slot与owner、post-write字节”，当前实现是FIA相关scatter writer及其已审schema；QSA不是把FIA实现里的类名换掉，而是新实现证明同一接口的全部条件。C12/C18中的FIA名称移到实现绑定，不能由此放宽数据语义。Native与硬件故障要求仍保留在相应实现中。

## 4. 原语适用条件与目标规格

`primitive-applicability.json` 包含 primitives.py 的全部9个公开数值函数与20个generic组合；函数guards直接从AST提取，保存源码SHA。它不代替各handler的额外条件；67个配方仍引用原有契约要求，任何未声明的handler条件继续保留，不能因新表遗漏而被绕过。

| 原语组 | 当前dtype/粒度 | 生命周期/布局 |
|---|---|---|
| norm_output、activation_precision | BF16，元素 | 私有输出；后者需要位视图 |
| weight_requant、bit_flip_sign | INT8，元素 | caller管理持久快照和物理恢复 |
| nonfinite_row | BF16，二维最后有效行 | 私有结果；有效token行需另证 |
| mantissa | FP16/BF16/FP32，元素 | 位截断保留当前非有限值语义 |
| key_integer_token_post、key_quant | 前者BF16，后者三类浮点；三维token/head | cache写入由caller管理；返回valid不能代替提交门禁 |
| activation_quant | 实际DQ输入及一行一个scale，输出INT8 | 私有QMM操作数；token/batch语义按原模式 |
| generic weight 4项 | **当前仅INT8**；符号翻转每矩阵4元素，其余全范围 | 物理快照、真实权重读取、精确恢复 |
| generic activation 7项、KV 6项 | FP16/BF16/FP32；稀疏每调用1元素，其余全范围 | 前者私有返回；KV持久生命周期 |
| generic logits 3项 | 三类浮点；NaN/Inf每行1元素，random全有效范围 | 真实请求行及词表边界，采样消费 |

**纠正附件的一点：** BIT_LAYOUT包含BF16不等于generic weight支持BF16。`generic.transform` 明确存在 `target == weight and dtype != int8` 拒绝。扩展BF16权重既要调整这一适用条件，也要验证物理快照、derived weight、真实读取和恢复；本批设计列为后续单独审批，不删除守卫。

`TargetSpec`：`role_category, exact_role_priority_0, candidate_predicates, preference_order, all_sites_or_subset, proxy, semantic_difference, prerequisites`。Qwen3.8优先精确命中旧角色，范围和顺序保持；无精确候选时才考虑经批准的其他候选。相似度不允许把all-sites缩成少数容易命中的层。gated norm、MoE输出代理必须显示具体数学/位置差异，不能只标“代理”二字。

当前 `target-specs-baseline.json` 保存两个rank、65个公开名/67个内部配方的原始目标集合及SHA；拒绝项也保留。批准后新解析器必须逐项比较路径、对象角色、顺序、几何、dtype、rank范围和拒绝原因。目标一致只证明选点不变，**不足以自动继承旧资格或恢复证据**：源码/原语/布局/控制协议改动仍按影响工具决定补测。

## 5. 四组夹具及归因

四组是三个实测部署，加一个源码夹具包；源码包内含V4.1、GLM两个模型，所以不是四个现场部署。`fixture-profiles.json`记录输入文件SHA和实际字段。源码夹具只得到候选类型，实际runner、tensor、量化制品和恢复结果保持unknown。

| 夹具 | 已证实/识别到的事实 | 组件缺口 |
|---|---|---|
| 0.26 + Qwen3.8 ca63 | 双rank bootstrap的67配方与目标；历史V1；已完成61项的独立复核另存 | bootstrap发生在底座绑定前，不把后续历史PASS倒填此时点；新适配器尚未测 |
| 固定Qwen4开发镜像 + Qwen3.8 V2 | 实际NPUModelRunner及源码SHA；64层、48 linear/16 full，W8A8 dynamic304处、unquantized48处，TP2/eager；MTP关闭 | C36/C37未绑定，C23/C38待复用验证，物理布局不可仅凭逻辑shape确认；文本实例未加载视觉 |
| 同镜像 + Qwen4 V2 | 40层、30 linear/10 indexed，20 W8A8线性、40 W4A8 MoE、573 unquantized；hidden2048；MTP关闭；N1观测非确定性 | C36/C37、gated/MoE语义、QSA/GDN cache、W4A8布局、确定性档案分别归因；不能统称模型不兼容 |
| 0.32rc1源码包 | V4.1配置展平、压缩MLA/index cache；GLM的MLA/index/tail/KDA和MHC、dense/sparse配置类 | SOURCE_ONLY；没有实际权重制品、live runner和消费/恢复证据，不声称可注入 |

状态模型为“已知适用条件 × 组件证明 × 现场确认”，不能只用前两项就开放。结果分 `unavailable`（明确不满足）、`unknown`（缺证据）、`candidate_confirmable`（可安排有界确认，仍未开启）、`available_unvalidated`（本次确认已证命中和消费且恢复/控制条件成立）、`validated`（完整登记另议）。新增中间态只作为设计字段，本轮不修改公开CLI。

离线计算对照：Qwen3.8 V2的65项与原状态完全一致（59 unknown、6 unavailable）。Qwen4有6项差异：weight.bitflip_sign/precision/random/requant_bias/sign_corruption/zero；新计算先检查真实INT8条件，判当前scope不适用，而旧运行时先遇到FOUNDATION_UNPROVEN。这是**诊断顺序差异**，不是新禁用或新开通。其余59项一致。逐项原因见 `name-state-reconciliation.json`。

## 6. 不能遗漏的横向维度

1. TP/PP/EP/PCP/DCP拓扑、分片归属归SharedControl及各数据接口，不塞进模型名规则。
2. eager/graph、prefix共享页、并发批、MTP属于执行配置/生命周期条件；可与任一模型组合，不能由一个探针的结果推及其他配置。
3. PLE embedding、MHC残差多路状态、GLM KDA属于Topology与AttentionCache的新子实现。若发生跨组件状态同步，增加明确依赖边，不能仅靠角色匹配解释。
4. Runtime/torch_npu/CANN/Native实际身份与恢复协议属于共同证明链。当前九维能容纳这些差异，但这些子实现尚不存在；“可以归类”不等于“已经适配”。

## 7. 预计代码范围和实施顺序

本审批建议只批准组件接口与第一个Runner实现，不同时批准所有后端开发：

| 范围 | 预计文件 | 验证 |
|---|---|---|
| 档案/接口 | 新 component_profile.py / component_interfaces.py；inventory只增加事实引用，不产生PASS | 四组离线夹具、缺字段/冲突/单rank缺失、源码档案不能提升为live |
| Runner样板 | 新runner_adapters.py、runner_control.py；runtime仅委托控制包装；foundation_protocol/binding记录并审核V2顺序；readonly行映射复用 | V1 AST及行为等价、V2 prepared/sample/logits对齐、空步、缺rank、错行、未排空；不改变Consumption |
| C37源码生成 | 现有describe_source生成器扩展固定镜像条目、生成文件及身份校验 | 改签名/函数/闭包负例；不学习任意现场SHA为白名单 |
| 目标规格/原语声明 | 先独立声明文件及RoleMatcher离线结果；recipes/model_roles的正式切换放在65项目标等价证明之后 | 65公开名/67配方逐项目标及拒绝一致；代理另批 |
| 影响工具F | 读取38契约依赖和组件到契约映射；输出补测范围 | 公共底座变更不能只补一个名字；不同包不迁移L3 |

暂不改attention/kv_backend/storage/quant/generic/primitives/Native，不启用BF16权重、int4打包写、QSA/GDN生命周期、MTP或prefix新能力。它们各自设计实现后审批，不在Runner样板中顺带放开。

B CPU完成后仍提交逐文件清单、保护文件字节对比、CPU结果再报批上卡。V3硬件标准沿用：同候选Qwen3.8/V2普查65项对比、R1 21项完整日常循环、0.26受影响项回归，恢复逐位一致。V0手动；ATK沿用现行授权；无标签、LATEST或L3变化。

预计A2批准后的组件接口+Runner样板CPU实现4–8小时、硬件1–2小时均为估计；遇到接口之外的新差异单独报告，不以时间为门槛减测。
