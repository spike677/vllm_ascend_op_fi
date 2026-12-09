> 已被负责人 P1–P4 完整方案替代。保留为历史设计，不再作为待审批门禁；见 daily-capability-effective-plan-20261209.md。

# 临时类日常运行时证据准入：待审批设计

依据负责人 2026-12-09 的 bb9731bf、ff3eea89 两份附件。状态：DESIGN_ONLY / WAITING_APPROVAL。当前候选仍为 b-cpu-r4b-20261209，w02 已关闭，w03 未启动。逐项补源码名单的路线已暂停；本回合未出包的 record_stream 修正已撤回产品文件，补丁和测试结果保留为设计资料。

## 目标与边界

保留 Topology 找位置、Runner 执行帧/请求行、SharedControl 多 rank 协调、排空、恢复及审计。改变的是临时类日常模式的证明门槛，不创建另一套注入引擎，不改故障数学、参数、Native 或持久恢复协议。

两条证明路径并存：`daily_runtime` 只给所选临时配方提供本次运行凭据；`strict_contract` 保留现有全链路、源码和 schema 审查。日常凭据不能写成 C01/C02 或公共契约的 PASS，不能进入 L3。持久权重/KV、Native、通信和 acceptance 模式永远选 strict_contract；同一个进程内，临时配方的警告不能放开另一个严格配方。

首轮实施范围按配方的存储行为、角色和 kind 显式审定，不通过 public_name 前缀猜测：R1 原 21 项（文本模块 13、量化/输入 8），另覆盖现有 3 个 logits 配方的同类准入设计和 CPU。视觉、LM-head 专门累加路径、采样、RoPE、attention、row39 不因 kind 相似自动扩入。实施前生成范围表及排除原因，R1 两镜像实机验证仍为原 21 项。

## 状态与实际执行顺序

1. inspect/list/show 仍从运行模型解析角色、实际调用边界、dtype、shape、分片及所有权。无法定位目标或 runner 无法对齐时保持 unknown/unavailable。源码差异有实际路径、SHA、差异类型及原始错误，警告不能吞掉导入缺失、签名不匹配等真正不可执行错误。
2. 前置动态安全检查齐全的临时项显示 `available_unvalidated`、`validation_required=true`、`enabled=false`、`qualification_granted=false`；表示允许一次受控尝试，不能说已证明命中。源码基线差异可以警告，但本进程建立身份后再发生对象/字节变化必须使凭据失效并重新发现。
3. 使用已有 VerifiedControl：独占控制入口 → 完成健康基线 → 全 rank 对 owner/generation、角色、目标、请求边界达成一致 → 临时 enable → 执行 profile 有界请求。公开 inject 在验证结束前不返回成功。内部状态为 VERIFYING。
4. 每个 rank、每个目标必须 `applied = consumed > 0`、`failed=0`，帧、请求、目标集合和代际完整对应。沿用比“至少一次”更严格的未消费残留检查，任何替换都不能悬空。B8 必须实际同批，不能拿八条串行请求替代。
5. 通过后公开状态保持 `available_unvalidated`，另列 `enabled=true`、本次消费证明摘要及未审源码/schema 警告。既有运行回归回执与 L3 分开，本次日常通过不升级为正式验收。
6. 未命中、证据不足或安全检查拒绝：保留首次原因，标准 clean、审计和恢复对照。完整恢复时返回结构化失败并继续服务；恢复不明则 recovery_required，拒绝流量。未知算子本身不构成恢复失败。
7. 正常 clean 同样校验恢复：先停止本 owner 的新注入与新请求，排空相关请求和所有设备流，确认派生 KV 生命周期，再解除临时作用、审计、健康请求对照。Qwen3.8 回答和完整 logits 逐位一致。复用本次 inject 保存的基线，不重新生成不同基线。运行时常驻 dispatcher 保留，但 owner/临时绑定解除后不得再改数据。

## 真实消费、未知算子与存储所有权

当前 Consumption 实际采用“排除少数元数据算子，其余可能计数”的逻辑；因此不能直接把它当成“已知数值算子正向列表”。实现时补一个按完整 schema 和输入参数角色匹配的已知读取者分类，针对日常临时路径启用。严格模式保持原严格证明及计数规则，并补 record_stream 不误计数的通用正确性负例。

- 已知数值读取：原算子成功执行一次后，按 owner/generation、帧、目标、分配代际、storage/offset/shape/stride/dtype 匹配实际输入，才能计消费。只匹配同一个指针数值不足以排除地址复用。QMM、linear/add 等使用已审输入角色；GDN 走已核实包装且逐次检查默认分支。
- 生命周期、分配元数据、复制、别名不计消费。record_stream 只登记生命周期；其 `Tensor(a!)` 不被解释成数值写入。合法复制/别名只能经已知映射传递来源，仍等待真正读取者。
- 未知算子只记录完整 schema、输入角色、调用位置、frame/rank、涉及目标和存储归属；不凭名字计消费，也不把未知返回值自动认成替换张量的后继。
- 在执行前解析 schema 的 write alias、返回 alias 与实际参数。所有可能被写或别名暴露的张量必须属于本 owner 的私有替换分配；原模型权重、residual、KV、共享页、其他请求/owner 的存储不在此集合。缺 schema、未知 alias 关系、无法确定存储区间或写入边界时拒绝该调用的故障参与，不把“未知”当“无风险”。未知纯读只记录；未知原地写私有张量可以执行但不计消费，后续若版本/内容来源关系无法证明，不能伪造已知读取者回执。
- 所有权集合独立于 pending-consumer 集合：第一次消费后仍要继续跟踪这块私有存储到帧结束，不能因为 consumed++ 就放弃检查后续写入或 KV 派生。已有 pending 清除逻辑不能承担这项职责，拟新增专用作用域账本。
- 不接管所有业务张量。检查仅作用于本次替换的存储及可证明的后继，且在合法模型/collective 同步边界汇总失败。不能安全返回原输入或已计算结果的边界按现有 C 路径停止服务；不重放算子，不制造合法返回值。

恢复时保留现有 `Runtime.fence()` 的 `torch.npu.synchronize()`，覆盖所有设备流。消费事件说明已提交的真实算子读取；只有排空/fence 回执才能证明允许释放或恢复存储，二者不混用。

## 激活流入 KV：不能只撤 hook

对已知 KV 写入入口记录受影响请求、层、block/slot、allocation generation、有效 token 区间、producer/consumer/fence。临时算子的直接私有替换可能经数值运算产生派生值，因此仅查询旧的 pending 指针不够。设计采用两层保障：可证明的数据流关联记录细粒度污染；另将故障期间所有请求的 KV 页面保守纳入请求级释放屏障，避免漏掉经过新分配结果的间接影响。

进入此路径后沿用持久类安全前提：prefix 必须关闭；MTP、KV 外存、PD 等未实现生命周期仍拒绝；注入请求全部结束、各 rank 对应页面已释放且代际一致之后才允许 clean 完成。结束请求的 HTTP 响应不等于页面释放，需 Worker 后端释放回执。clean 请求可以先进入 DRAINING 等待释放，但不能先返回成功。

复用现有请求结束/页释放账本和 C38 排空协议，新增临时替换到请求页面的关联；不改 KV 字节恢复算法。未知 KV 后端、缺失页归属、未知外部副本、单 rank 缺释放确认均保持拒绝/隔离。新镜像若无法提供这些事实，相关临时项仍不能开启，必须报告缺口，不能承诺 R1 必然 21/21。通用 StateLifecycle 的跨实例设计另行进行，本轮不借此扩入 PD/MTP。

源码复核发现，现有 `v11_kv_release.verify_worker_sources` 仍要求三个 Engine 文件与 0.26 SHA 完全一致；不能原封不动用于新镜像的临时类释放证明，也不能全局取消它而影响严格 KV 路径。拟新增日常临时请求的只读释放观察器，沿用有序、带代际的 before/after-free 回执形式，按实际可调用接口与运行时 allocator-returned 事实建立凭据；与现有严格 barrier 共用一个安装协调入口，禁止重复包装。严格 KV 的源码检查和恢复协议保留。只有 allocator 真正返回后的回执才能关闭票据，缺票据不是“没有污染”。这一接线属于本设计需要批准的工作，尚未实现。

## 哪些拒绝改成记录

| 检查 | 日常临时路径 | 严格路径 | 原因 |
|---|---|---|---|
| 与审查基线 SHA/AST 不同，实际接口仍可用 | 警告，记录实际身份 | 原拒绝保留 | 身份差异不自动等于本次危险 |
| 消费链中出现未知纯读算子 | 记录，不授予消费 | 原名单要求保留 | 仍须另外观测到已知读取者 |
| record_stream | 生命周期记录，不计消费 | 分类后仍需完整链证据 | 不读数值，但跨流寿命必须排空 |
| 未知写入/别名触及非私有存储 | 拒绝 | 拒绝 | 防止污染共享/持久状态 |
| dtype/shape/角色缺失、签名无法绑定 | 拒绝 | 拒绝 | 实际执行条件不成立 |
| GDN 两个非默认布尔参数 | 消费不成立，失败后按恢复结果处理 | 保留现有检查 | 新分支不能沿用默认分支证明 |
| Prepared 输入 | 必须满足现有 C06，Tensor/Prepared 分计 | 不变 | 不能把未证明的 Prepared 当 Tensor |
| DBO/ubatch、rank/帧/owner 不一致 | 逐次拒绝并按原协议收尾 | 不变 | 集体通信和请求归属风险 |
| prefix / 页释放 / clean / audit / 恢复对照 | 原标准全部保留 | 不变 | 消除持久派生状态 |

## 今天各项拒绝按新规则如何处理

| 原拒绝 | 新规则下的处理 |
|---|---|
| LM-head 三个固定 SHA | 若属本轮临时 logits 的实际依赖，改为身份警告，接口和行归属仍强检查；LM-head 持久权重/专门累加配方不因此放行 |
| vllm_ascend.sample 已删除 | 不把 import 错误变成成功。对不依赖旧模块的临时项不触发该探测；采样配方仍须真实可执行边界，缺失继续不可用 |
| 五组源码 AST 差异 | 临时路径保存差异警告，不写严格 PASS；通信、持久类和验收仍按旧严格契约审查 |
| GDN 4 → 6 参数 | 仅接受已支持的签名；每次实际默认值检查保留。非默认不计消费，不能用其他后续算子掩盖这次失败 |
| record_stream | 生命周期处理；不计消费，等待已知数值读取者并在恢复前排空所有流 |
| 批量复核发现的 npu_add_rms_norm | 它是 w02 的另一个未审 schema；设计需明确 x1/x2/gamma 的数值输入角色。不会仅因“看起来是 norm”自动登记为读取者；CPU/实际算子证据与 schema 完整核对后作为读取者类型评审 |

## 历史风险仍怎样被挡住

| 风险 | 保留/新增的约束与负例 |
|---|---|
| hook 假命中、融合绕过 | 每 rank/目标已知读取者；只 record_stream、只复制、读别的 storage、地址复用、算子抛错均不计消费 |
| 写共享 residual/原权重 | 私有分配及区间账本，未知写或别名触及外部存储在调用前拒绝；双 rank 对照不能只让一边继续 collective |
| 激活流入 KV | 请求级页面释放屏障及已知写入关联；prefix/外存/MTP/PD 未证明就拒绝；模拟 HTTP 完成但页面未释放必须不能 clean 成功 |
| rank/请求错配 | 原组成员、owner、generation、帧、行及目标集合检查；缺 rank、单边拒绝、迟到回执保持原失败边界 |
| 未知分支 | GDN 默认参数、Prepared C06、DBO 每调用检查；警告机制不得捕获并吞掉这些运行时拒绝 |
| clean 后仍污染 | 全流 fence、请求/页释放、pending=0、所有审计字段为零、Qwen3.8 新请求完整 logits/回答逐位基线 |

## 逐文件范围（拟改，未实施）

| 文件 | 拟改内容 |
|---|---|
| 新 `fault_injection/b3/daily_admission.py` | 范围审定、日常状态、警告和运行凭据，与严格 binding 独立 |
| 新 `fault_injection/b3/transient_ownership.py` | 私有分配/别名区间、帧寿命、派生请求 KV 关联；不替换持久快照 |
| 新 `fault_injection/b3/consumer_policy.py` | 已知读取者完整 schema/参数角色；未知算子写入与别名检查、生命周期分类 |
| 新 `src/demoncat/runtime/vllm_ascend/worker_extension/transient_release_observer.py` | 临时请求的只读页面生命周期观察，独立于严格 KV 的来源准入 |
| `src/demoncat/runtime/vllm_ascend/worker_extension/b3_engine.py`、`v11_contract_extension.py` | 选择/协调释放观察器、验证临时回执；不放宽已有严格 KV RPC |
| `fault_injection/b3/deployment_bindings.py` | 每个配方按运行模式选证明路径；禁止日常凭据写入严格 PASS/validation |
| `fault_injection/b3/contract_runtime.py` | before_enable/catalogue 的作用域路由；保留公共动态底座；严格检查不因别的配方 warning 被绕过 |
| `fault_injection/b3/runtime.py` | 临时替换登记、Consumption 调策略、status 警告与 private pending 审计；不改变换数学 |
| `fault_injection/b3/stack.py`、`environment_runtime.py`、`discovery.py` | 将确切 source drift 归为日常警告；保留真正接口/运行失败，禁止按错误字符串笼统吞异常 |
| `fault_injection/b3/opaque_consumers.py`、`quant.py` | 仅拆出 source mismatch 的处置；保留 GDN/Prepared/量化匹配、参数与计数 |
| `fault_injection/b3/runner_control.py` | 关联帧/请求、汇总临时所有权/释放回执，不改 runner 行映射算法 |
| `fault_injection/b3/module_contracts.py`、`quant_contracts.py`、`logits_contracts.py` | 日常与严格观测入口分流，严格 review 原逻辑保留 |
| `dcatpfi_tools/b3_verified_control.py`、`b3_inject_proof.py` | 复用有界请求，日常逐目标计数等式、失败收尾；正常 clean 增加保存基线后的恢复对照 |
| `dcatpfi_tools/b3_cli.py`、`b3_display.py` | available_unvalidated、未审 schema/源码警告及详情 JSON；命令格式保持 |
| `tools/v3_window.py`、`prepare_v3_window.py` 与对应测试 | 同候选两镜像 21 项；新候选/窗口编号，保留首次失败原件 |
| `experiments/v11_20261206/` 新测试 | 模式隔离、正/负消费、私有/共享写、KV 派生、单 rank 拒绝、clean 恢复、严格路径回归 |

预计涉及约 22 个现有文件和 4 个新产品辅助文件，最终以逐文件差异为准。`primitives.py`、`generic.py`、配方定义、`native.py`、`row26.py`、持久快照/字节恢复、原生库不改。若发现必须改这些文件，先报告。

## 实施与验收（批准后）

CPU 先测严格/日常模式隔离和全部风险负例，再做两个镜像无设备安装检查，生成相对 r4b 的字节清单及 F 影响报告。由于消费和所有权路径是共享部分，预计影响 65 项；不得把旧证据迁移成新候选资格。

同一个新候选：固定开发镜像 Qwen3.8 R1 21 项 → 0.26 相同 21 项。按原请求/seed/顺序和 B8 choice index；每目标 applied=consumed>0、failed=0；clean 后同实例逐位一致。新旧镜像输出差异单列，不能要求跨框架逐位一致替代同实例恢复。汇报两边开启数、命中/消费、效果、恢复、耗时和完整警告清单。其他 0.26 组件仍按最新代表项计划补测；与 R1 重合的四个代表不重复跑。完整 61 项留到交付候选确定后。

本次等待的是本设计的实施批准。批准后先完成代码与 CPU，再按上述双镜像验证范围继续；新增类别、共享恢复失败仍先报告。计划估时仅作参考：含页面释放观察的实现与 CPU 约 6–12 小时，两镜像 R1 约 2–3 小时，以实际进度更新，不作为跳项理由。
