# rc1.1 / c23 验收证据修复工作区

负责人 2026-12-06 已批准：c22 完整摸底后汇总修复，统一出 c23；65 个公开名 / 67 个内部配方全部在 c23 重跑 L3。

当前状态（21:32）：c22 摸底已结束，40 项通过独立原件复审、25 项未通过，正式登记 0。随后 a06 日常对照原件补采 30/30 通过，完整 logits 恢复、双 rank 审计和隔离撤销已核验，用时 60.1 分钟。a07 已启动未发布的 `full-c23-diag2` 诊断候选（源码提交 `0800f6c0`，源码清单 SHA256 `5082a02c6e6300564129a3242c1262f1c887f965f25e7b5b0bbea3bdb2ef0e09`），CPU 185/185、无设备安装通过；固定 25 项诊断计划优先采 LM-head、KV 位模式和通信失败输入。该窗口不算最终 c23 日常等价或 L3。最终修复后仍需受影响项逐位对照和全部 65 项 L3；不切 LATEST。原件索引位于 v1.1 分支 `b500b643`。

基线分支提交：fcab96a0413c7250b45d8c85bc9a0907b138ae4a。冻结 c22 源码清单 SHA256：72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458。工作区创建时 93 个文件全部逐字节一致；当前草案 81 个旧文件不变、12 个变化，日常 AST 比较通过，实机逐位等价仍待执行。v1.1 的 stack / model / MLA 适配代码未合入。

摸底工具和原件索引在 codex/blue-v1.1-plan-20261206 的 docs/v1.1-20261206/rc1-registration-state.json；该表是唯一逐项统计来源。c22 合格项不能迁移为 c23 资格。

现阶段待汇总的问题：

|问题|当前事实|修复边界|
|---|---|---|
|第 26 行|整块 FIA→residual 的日常写入、消费、恢复已存在，验收适用性拒绝|补 acceptance-only trace，保留整块操作及共享 Native 函数原字节|
|KV key_quant|CPU/NPU 的 round、division、log2/pow 存在字节差异|只调整独立验收参考；不能修改实际故障数学或放宽字节门禁|
|quant.saturation / activation_requant|实际 int8 替换与 CPU 参考不一致|无模型边界诊断已复现半整数前的一 ULP 除法差异，继续用实机原件验证归因|
|LM-head accumulation_precision|验收参考不一致|复核原件和分块 BF16 matmul 的设备算术；不得改日常归约顺序|
|第 21 行 scale|两 rank 各 32 个区域已恢复；16 个 FP32 派生 scale 未观察到真实消费者|先审实际算子分支，明确未消费缓存的证据契约，不能制造消费者计数|

完整摸底结束后再确定最终文件清单。当前可能涉及 acceptance_trace.py、row26.py、新的独立参考模块及仅在 acceptance 模式调用它的接线；上述表不是提前授权扩大日常执行路径。

当前草案：row26_trace.py 从原始 residual 与 FIA 生产者独立构造参考，接现有 Native 写入/消费/恢复记录；key_quant、activation quant、output requant 和 generic precision 的参考改为独立固定设备算术。CPU 183 项通过，receipt 为本目录 cpu-draft.json。未做 c23 模型 A2、未冻结。scale 主消费/镜像写入恢复已分开；LM-head 与错写已加入首个实际失败输入取证，待 c23 诊断。

发布门槛：CPU、无设备安装、c22→c23 逐文件字节对比、受影响项日常故障/恢复完整 logits 与 c22 原件逐位一致、c23 全 65 项 L3、原件及发行 SHA。完成后发布 rc1.1，不切 LATEST，截图和测试报告仍用 c22。

最新授权 f2531720：两层验收参考见 reference-contract.md。新增 weight.precision 无模型对照已复现 max=128 时 CPU/NPU 在 ±64 的量化级差异；设备参考草案保持独立实现与严格字节门禁。kv.misdirect 的 BF16 where NaN 位模式改写只是线索，需抓实际输入再定性。最终日常逐位对照、c23 实机与 L3 均未完成。

摸底新增：activation.precision 两 rank 各3072次在写入前参考拒绝；KV bitflip_exponent 有参考与实际写入取证两类不一致，但所有已经应用的366/368个事件均消费且逐字节恢复。前者使用独立 precision 参考，后者在 c23 分开捕获写入前和写入后样本后再定性，不改实际日常写入。KV 取证大张量保存完整 SHA 和差异位置的原始字节，明确标为采样，不能伪称完整输入。

a05 新增：vision.operand_quant 和 vision.input_quant 的真实 Conv3d 输入在写入前参考拒绝，已补独立设备三值量化参考及 CPU float64 语义检查，日常 VisionMode 去除验收分支后 AST 与 c22 相同。B8 的帧身份一致，原因为参考不一致：rank0/1 各38/33次拒绝，4532/4542次实际应用全部消费/恢复，审计归零。通信入口也出现参考不一致，不能由摘要认定是 NaN。诊断草案保存变更前区域、实际替换和参考原始字节；变更前区域不统一称为生产者输入，LM-head 另采实际输入和对应权重行。所有 NaN 位模式均在设备上先转字节视图再拷到 CPU。失败判定不变。

V4 7-token 原文 SHA 已核对，三路径 post-prepare 契约及黄区下窗口观测单在 v1.1 分支 75e5a3ca；ALLTOALL 不提供 mc2_mask，改用实际切分/请求行 join。此调整不进入 c23。写入后 NaN 规范化仍待真实差异字节和同设备链重放证明，未放宽字节门禁。
