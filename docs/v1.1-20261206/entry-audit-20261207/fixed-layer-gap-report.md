# 固定层契约缺口与拦截能力

A2故障与恢复累计61/65；当前无运行中的验证部署，可开启0/65。最后窗口ca63绑定10/38、开放1/65，已关闭。历史证据不授予新部署绑定。eager为已观察事实，非eager为unknown（需要 eager）。

完整入口、函数来源和失效条件见[契约定义](entry-contract-catalog.md)；实际schema、函数SHA和消费原件见[逐项证据索引](a2-65-progress.json)。下表的A2状态只适用于各项实际观测分支。

## module

|契约|入口/输入|消费义务|A2证据状态|剩余边界|
|---|---|---|---|---|
|C01|已识别语义角色、实际 forward 返回 Tensor 或 tuple[0]、有效行|C02 数值消费者；实际经过不透明 GDN 时另需 C03|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C04|语义投影模块的真实输入（浮点或C06已关联的Prepared）、bias、scheme、rank|C05 的 DQ/QMM；Prepared 分支须先满足 C06 及该 handler 支持范围|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C06|prepare 阶段真实浮点输入、量化对、owner/gen/site/frame/request|C05 的真实 QMM；按已审定 handler 选择此分支|UNKNOWN|Prepared分支未走到|
|C09|compute_logits 实际返回、gathered vocab、请求行、有效与 padding 行|实际 sample_tokens 内 C02 证明；有限/非有限均需归因|A2_BOUND_IN_CA23|已验证当前temperature=0的真实argmax；随机division由C22另证|
|C16|真实 writer K/V、slot_mapping、cache、metadata、有效 token|C18 或 C19 的实际 cache reader|A2_FAULT_RECOVERY_PASSED_CA50|当前实际头归属、writer、decode FIA cache读取、C20释放前恢复已证明；10名16组三阶段与c22逐位一致。未知其他布局不开放。|
|C21|C16 真实 post-write K/V、同主源/目的槽、原字节|C18/C19 必须读到错槽结果|BLOCKED_POSTWRITE_BYTES_PROOF|只读绑定通过；真实故障写后字节证明拒绝，已标准恢复/审计归零。两轮修复后本轮停止，原因尚未证明。|
|C24|C23 组、真实调用方 buffer、实际 reducer 路由|真实原 collective；融合路由必须证明进入此边界|A2_FAULT_RECOVERY_PASSED_CA37|真实同步SUM和私有操作数，调用者原字节不变；16组三阶段逐位等于c22；其他通信路线未知|
|C32|真实 INT8 参数、所有权、物理分配/NZ布局、实际投影角色|C02 实际量化 matmul 读取|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C33|真实 ND scale 或 LM-head 参数、词表归属、合法区域|C02 真实 QMM/linear，明确各 rank 的词表角色|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C35|C33 同身份 ND 区域、真实原字节、读取完成|恢复请求真实消费者|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|

## dispatch

|契约|入口/输入|消费义务|A2证据状态|剩余边界|
|---|---|---|---|---|
|C02|原/替换 Tensor 的 storage、offset、shape、stride、dtype、请求帧|完整 schema 标明的真实数值算子；复制和 cast 只延续关联|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C03|实际被选择的 device adaptor、gating 输入及生产者关联|真实 GDN kernel；不能以设备类型或 kind 推定|UNKNOWN|实际数值读取不需要GDN|
|C05|真实浮点 producer、量化值、逐 token scale、权重及 scale|同 site/frame/request 的 QMM 同时读到对应量化值和 scale|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C07|C05 的真实操作数、原 QMM 输出、输出行/列语义|C02 的后继数值消费者|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C08|真实 hidden、词表权重、bias、alpha/beta、global/local vocab 切分|C02 后继读取并进入 gathered logits|A2_BOUND_IN_CA23|已验证当前temperature=0的真实argmax；随机division由C22另证|
|C10|已识别视觉塔、真实卷积输入/weight/bias/stride/padding/dilation/groups|原卷积读取参数；C02 追踪输出下游|A2_BOUND_IN_CA25|5个公开名实测通过；实际Conv3d.forward_oot身份和下游消费已证明|
|C11|真实分配的 base、私有 view、impl output 参数|同一调用真实 writer 与后继 C02 消费|BLOCKED_C22_FAULT_OUTPUT_MISMATCH|ca43/ca44仅6/16故障结果等于c22；标准恢复16/16及审计归零通过；不计累计。|
|C12|真实 FIA schema、query/key/value、有效行、实际返回结构|C02 下游实际读取|A2_BOUND_IN_CA39|16组故障与恢复同c22逐位一致；C11单独验证|
|C13|真实 positions、cos_sin、head/rotary 维度、Q/K 布局|原 fused rotary 读取；查表不算消费|A2_BOUND_IN_CA28|仅真实 fused MRoPE；C14 MLA 未观测，C15 等待真实 KV writer/reader/恢复|
|C14|实际 MLA preprocess、Q/K 输入、written_kv 分支、位置/cache|真实 Q rotary 与 K writer；提前写分支须单独证明|UNKNOWN|只恢复本工具绑定和私有参数；不得重放已写 K 算子|
|C15|原 fused RoPE 输入、恒等旋转参考、真实位置/缓存|C16 使用该参考形成真实新 K；原 rotary 消费另证|A2_FAULT_RECOVERY_PASSED|仅私有参考生命周期，无原 cache 写入|
|C18|FIA 完整 schema、cache 指针/shape、block table、有效长度|原 FIA 算子完成，不用 wrapper 进入当消费|A2_FAULT_RECOVERY_PASSED_CA50|当前实际头归属、writer、decode FIA cache读取、C20释放前恢复已证明；10名16组三阶段与c22逐位一致。未知其他布局不开放。|
|C19|PA 完整 schema、cache 与 block table、真实长度|原 PA/splitfuse；不可给只支持 FIA 的 row41 代签|UNKNOWN|读取完成后 C20 恢复；新 reader 要独立审定|
|C22|实际 probs 与独立生成的 q、流依赖、有效行|同一次随机采样 division|A2_BOUND_IN_CA31|实际随机采样、真实stream依赖和原噪声不变已证明；不推及其他采样器|
|C29|真实 attention metadata actual_tokens、同层/site/frame/request FIA|C30 只消费同层/同一步捕获；不取末行代替全部行|A2_FAULT_RECOVERY_PASSED_CA57|第26行实际整块Native写入、真实norm消费、逐字节恢复及双rank零审计通过；其他Native路径需单独关联|

## native

|契约|入口/输入|消费义务|A2证据状态|剩余边界|
|---|---|---|---|---|
|C25|C23 组、send/recv/count/dtype/op/comm/stream、受信 preload|真实 HcclAllReduce 符号命中|A2_FAULT_RECOVERY_PASSED_CA55|原 c22 ELF、真实 HcclAllReduce、量化参考、disarm、buffer=0；16 组三阶段完整 logits 与 c22 逐位一致。|
|C26|连续 Tensor/Storage、owner/gen/thread/stream/version、预算|C28/C30/C31 对应真实 reader|A2_FAULT_RECOVERY_PASSED_CA57|第26行实际整块Native写入、真实norm消费、逐字节恢复及双rank零审计通过；其他Native路径需单独关联|
|C27|C26 lease、实际 reader 完成 event、版本/代际|原 storage 的后继合法业务读取|A2_FAULT_RECOVERY_PASSED_CA57|第26行实际整块Native写入、真实norm消费、逐字节恢复及双rank零审计通过；其他Native路径需单独关联|
|C28|同层 norm/residual 源、实际 DQ 浮点输入、BF16 连续且独立|真实 DQ 完成后恢复，后续 QMM 消费 q/scale|A2_FAULT_RECOVERY_PASSED_CA61|同层norm源、实际输入Native整块租约、DQ读取/恢复后QMM消费q和scale已证明；不授予C02/GDN输出消费。16组三阶段与c22逐位一致，双rank审计零。|
|C30|同层 FIA [T,3072]、连续 BF16 residual [T,5120]、T≤3276|真实 add-rms-norm residual 参数读取，返回不得 alias 该旧区域|A2_FAULT_RECOVERY_PASSED_CA57|第26行实际整块Native写入、真实norm消费、逐字节恢复及双rank零审计通过；其他Native路径需单独关联|
|C31|真实新 decode V、owned slot、尾32列/head、FIA 路由|C18 真实 paged FIA(value_cache) 完成|A2_FAULT_RECOVERY_PASSED_CA63|第41行实际新decode V尾32列/head、Native写入、真实FIA读取、新V精确恢复已证明。16组三阶段同c22逐位一致。PA、多token decode及其他布局仍未知。|
|C34|Tensor 物理 allocation、原始字节、ACL ABI、完成同步|恢复后的原投影算子和恢复请求|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|

## control

|契约|入口/输入|消费义务|A2证据状态|剩余边界|
|---|---|---|---|---|
|C17|本步 scheduler notice、实际 writer 参数、request 与页代际|C16/C21/C31 的写入必须使用本步记录|A2_FAULT_RECOVERY_PASSED_CA50|当前实际头归属、writer、decode FIA cache读取、C20释放前恢复已证明；10名16组三阶段与c22逐位一致。未知其他布局不开放。|
|C20|Engine/Scheduler/KV manager 真实 free 边界、C17 租约及已消费字节|实际 allocator/page manager；all-rank 归零|A2_RELEASE_ORDER_BOUND_IN_CA35|ca35 真实释放顺序已证实；ca50 的 10 名 post/generic KV 与 ca54 的 4 名 pre-RoPE 已完成页释放前字节恢复及16组三阶段对照。未知其他写入路径不继承。|
|C23|真实 TP/EP/CP/PP 成员、rank、dtype/layout/shape 元数据|C24/C25 collective，不能以 rank 数推定组|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C36|runner/model 实体、execute_model 调度输入、sample_tokens 与请求行|所有 contract 的本次调用；空 housekeeping 不当命中|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C37|可信启动对象、普通 bound self/function、部署身份、schema|C36 与各固定层 contract；startup/configure 的能力缓存|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C38|owner/gen、inflight、所有租约/快照/Native/HCCL状态、暂停归属|所有 rank、宿主 readiness、恢复请求|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|

