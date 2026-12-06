# c23 两层验收参考与失败输入取证

依据负责人 2026-12-06 f2531720 补充。c22 不变；本文件是 c23 草案，不是资格记录。

设备逐字节门禁继续要求 shape、dtype、完整逻辑字节 SHA 完全相同，不允许 atol、rtol、NaN 归一化或正负零归一化。独立参考从生产者原始输入的私有副本开始，用固定软件栈的算子链重新计算；实现放在 acceptance_reference.py，不导入生产 primitives，不读取注入替换值，也不把替换值当预期值。副本及计算只在验收模式调用。大型 LM-head 输入按实际失败列及不可变模型制品身份定位，不能为了诊断再复制整张词表矩阵到 NPU。

CPU float64 语义检查与上述字节门禁分开记录。允许的差异只适用于算术舍入链，不能用于消费、恢复、真实写入或身份检查。下列上限需要相应语义原件验证通过后才能进入 L3；未完成标待审，不提前算通过。

|配方/范围|CPU float64 语义核对|允许上限与边界|
|---|---|---|
|activation saturation / activation_requant / output requant，已确认二维 token-scale 布局|独立重算 scale、归一化、round/clamp 量化级、反量化|离散码最多差 1 级，且必须位于scale 2 FP32 ULP、归一化 4 FP32 ULP 的误差区间内的半整数边界；区间外必须一致。裁剪范围必须一致，不把误差用于越界或不同饱和方向。|
|KV int4，token/head、pre/post|尺度来自规定的 pre/post 生产者，按同一轴计算；检查 [-7,7] 格点与饱和|离散码最多差 1 级，仅限归一化值的半整数边界；pre_rope 饱和仍按已批准变体，不套一步输入误差上限。|
|KV fp8_coarse|分开核对 log2、floor、pow、division、round、乘法及 coarse 阶段|log2、division 最多 4 FP32 ULP，pow、乘法最多 2 FP32 ULP；每个离散阶段最多相邻 1 个量化级，且只允许跨对应的舍入边界。对实际设备阶段值逐项记录，不要求 pow 的浮点近似结果恰好等于数学格点。|
|weight.precision / 通用 precision|float64 max/7、7级离散码及 INT8 最后一次 round/clamp|第一轮最多相邻 1 个量化级且限半整数边界；最终 INT8 差值必须由这两个候选码独立反量化解释，不能误写成最多差 1 个 INT8 数值。|
|lm_head.accumulation_precision|待实际失败 hidden、权重行身份和差异列定位|暂不设容差，不归因为普通量化除法。|
|kv.misdirect / row26 / scale 主副本|字节搬移或区域恢复，不属于数值容差范围|0 字节差异。NaN payload 也按位比较；未知原因保留失败。|

L3 必须同时列设备参考实现 SHA、固定软件栈/算子链身份、严格字节审查、语义检查版本/样本与明确上限；任何语义待审不能写为已通过。当前设备参考数值原型的 68 组匹配，只证明原型，不代替最终 c23 的实机登记。

第 21 行以主 scale 的一次真实读操作为逻辑计数单位。FP32 镜像作为附属物理区域，记录独立预期、实际写入、原字节与恢复字节，明确 consumed=false；主 scale 没有消费者时整项不通过。镜像缺失、写入不符、恢复不符均不能通过独立审查。

LM-head 与 KV misdirect 已在 a07 保存首个真实失败输入及差异位置。8份KV样本的where链逐位重现现场NaN位模式，两个rank的完整LM-head输入复放也已定位CPU/设备参考差异；详见 actual-failure-analysis.md。最终c23日常逐位对照与L3仍未完成。

均匀整数格点的语义审查实现为 experiments/b3_full_20261205/semantic_quantization_review.py。A2 无模型校准覆盖 INT8 max=7/63/127/128，各1048576元素；设备独立参考四组全部逐字节匹配，CPU float64 语义均通过。详见 where-precision-diagnostic-a04.json。它不涵盖 FP8 多阶段链，也不代替最终 c23 模型验收。

后续接线：acceptance_semantics.py 在验收模式对真实生产者输入和独立设备计算的阶段值做 CPU float64 核对，记录到同一个 trace 事件的 semantic_reference。涉及整数码和反量化的最终乘法/转换另审：浮点输出不超过 1 个目标 dtype ULP；INT8 的最后一次 round/clamp 必须在乘法 2 FP32 ULP 区间允许的两个边界结果内。上述数值界限不作用于字节门禁、真实消费、恢复或身份。

2026-12-06 19:56 的 A2 无模型校准：46/46 通过，包括三种浮点 dtype 的 24 个 KV 组合、12 个激活量化组合、3 个通用激活 precision、3 个输出 requant 和4个 INT8 precision。最终设备参考与生产路径全部逐字节一致，独立语义检查也通过；仍不是模型 L3。首轮12个 FP8 失败原件保留：审查器误把 pow 中间浮点值当精确格点；阶段对照测得 log2 最大约1.28 ULP、pow最大0.5 ULP，已按上表逐阶段口径修正审查器。没有修改生产配方。

最终 L3 工具 rc1_semantic_review.py 对上述 c23 项强制要求同次 trace 的语义记录和固定上限；缺失、越界、借用整数记录给 FP8、或者声称语义检查替代字节门禁，均拒绝。c22 摸底按原记录处理，不倒填这些字段。

视觉 operand/input 三值量化新增同样的双层参考：scale=真实生产者 max(abs)/16，量化码范围[-1,1]，CPU float64 的 scale 2 ULP、归一化4 ULP、仅舍入边界允许1级、最终输出1个dtype ULP；设备参考与实际替换仍严格字节相等。只修验收分支，185项CPU通过，真实NPU输入尚待c23复核。

21:55补充：LM-head采用独立设备reverse-32点积参考。语义上每块160项BF16乘积以FP32累加，CPU float64核对gamma_k*sum(abs(products))界（u=2^-24，gamma_k=k*u/(1-k*u)），区间两端BF16最近偶数舍入；累加BF16加法、部分积截尾及结果截尾要求精确位模式。初版最终输出1 ULP口径会误拒强抵消样本，原始拒绝日志保留。语义界仅适用于参考计算，不能替代实际写入、消费、恢复及完整reference/replacement字节门禁。L3强制校验这些字段和固定k=160。

KV的参考补齐已存在的where阶段；独立CPU选点/位操作不调用生产transform，按uint8传递到设备再执行固定where链。key的prepare已在where后；value在trace中额外计算计划写入值，日常实际where位置不变。块内/跨块错写trace验证实际valid，然后对原始source与fallback重算where预期。所有NaN仍按具体位模式严格比较。通信入口的三值参考新增同样的uniform语义（scale=max(abs)，码[-1,1]），Native通信参考不改。真实样本12/12校准通过，CPU189/189通过；最终资格尚未授予。
