# 固定层契约缺口

累计A2故障与恢复：59/65。当前ca59尚未绑定，开放0/65。更新时间：2026-12-07T22:33:39.179156+00:00。

## module

|契约|状态|剩余边界|
|---|---|---|
|C01|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C04|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C06|UNKNOWN|Prepared分支未走到|
|C09|A2_BOUND_IN_CA23|已验证当前temperature=0的真实argmax；随机division由C22另证|
|C16|A2_FAULT_RECOVERY_PASSED_CA50|当前实际头归属、writer、decode FIA cache读取、C20释放前恢复已证明；10名16组三阶段与c22逐位一致。未知其他布局不开放。|
|C21|BLOCKED_POSTWRITE_BYTES_PROOF|只读绑定通过；真实故障写后字节证明拒绝，已标准恢复/审计归零。两轮修复后本轮停止，原因尚未证明。|
|C24|A2_FAULT_RECOVERY_PASSED_CA37|真实同步SUM和私有操作数，调用者原字节不变；16组三阶段逐位等于c22；其他通信路线未知|
|C32|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C33|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C35|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|

## dispatch

|契约|状态|剩余边界|
|---|---|---|
|C02|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C03|UNKNOWN|实际数值读取不需要GDN|
|C05|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C07|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C08|A2_BOUND_IN_CA23|已验证当前temperature=0的真实argmax；随机division由C22另证|
|C10|A2_BOUND_IN_CA25|5个公开名实测通过；实际Conv3d.forward_oot身份和下游消费已证明|
|C11|BLOCKED_C22_FAULT_OUTPUT_MISMATCH|ca43/ca44仅6/16故障结果等于c22；标准恢复16/16及审计归零通过；不计累计。|
|C12|A2_BOUND_IN_CA39|16组故障与恢复同c22逐位一致；C11单独验证|
|C13|A2_BOUND_IN_CA28|仅真实 fused MRoPE；C14 MLA 未观测，C15 等待真实 KV writer/reader/恢复|
|C14|UNKNOWN|只恢复本工具绑定和私有参数；不得重放已写 K 算子|
|C15|A2_FAULT_RECOVERY_PASSED|仅私有参考生命周期，无原 cache 写入|
|C18|A2_FAULT_RECOVERY_PASSED_CA50|当前实际头归属、writer、decode FIA cache读取、C20释放前恢复已证明；10名16组三阶段与c22逐位一致。未知其他布局不开放。|
|C19|UNKNOWN|读取完成后 C20 恢复；新 reader 要独立审定|
|C22|A2_BOUND_IN_CA31|实际随机采样、真实stream依赖和原噪声不变已证明；不推及其他采样器|
|C29|A2_FAULT_RECOVERY_PASSED_CA57|第26行实际整块Native写入、真实norm消费、逐字节恢复及双rank零审计通过；其他Native路径需单独关联|

## native

|契约|状态|剩余边界|
|---|---|---|
|C25|A2_FAULT_RECOVERY_PASSED_CA55|原 c22 ELF、真实 HcclAllReduce、量化参考、disarm、buffer=0；16 组三阶段完整 logits 与 c22 逐位一致。|
|C26|A2_FAULT_RECOVERY_PASSED_CA57|第26行实际整块Native写入、真实norm消费、逐字节恢复及双rank零审计通过；其他Native路径需单独关联|
|C27|A2_FAULT_RECOVERY_PASSED_CA57|第26行实际整块Native写入、真实norm消费、逐字节恢复及双rank零审计通过；其他Native路径需单独关联|
|C28|UNKNOWN|C26+C27；恢复输入原字节，不改 shared owned_copy|
|C30|A2_FAULT_RECOVERY_PASSED_CA57|第26行实际整块Native写入、真实norm消费、逐字节恢复及双rank零审计通过；其他Native路径需单独关联|
|C31|UNKNOWN|C27 恢复 writer 后的新 V，非 C20 的旧槽快照|
|C34|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|

## control

|契约|状态|剩余边界|
|---|---|---|
|C17|A2_FAULT_RECOVERY_PASSED_CA50|当前实际头归属、writer、decode FIA cache读取、C20释放前恢复已证明；10名16组三阶段与c22逐位一致。未知其他布局不开放。|
|C20|A2_RELEASE_ORDER_BOUND_IN_CA35|ca35 真实释放顺序已证实；ca50 的 10 名 post/generic KV 与 ca54 的 4 名 pre-RoPE 已完成页释放前字节恢复及16组三阶段对照。未知其他写入路径不继承。|
|C23|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C36|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C37|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
|C38|A2_BOUND_IN_CA21|已验证范围见各组实际目标，不能推及未观测分支|
