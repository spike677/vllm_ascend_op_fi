# rc1.1 / c23 验收证据修复状态

更新时间：2026-12-06T22:06:09.263346+08:00。65 个公开名 / 67 个内部配方：c22 采集和独立复审通过 40 项，失败 25 项，正式登记 0。c22 原件保持封存，资格不迁移。

|问题类|项数|根因与处理|
|---|---:|---|
|量化/精度/通信独立参考|18|CPU 与 NPU 固定算术的舍入、饱和、dtype、scale 或逐阶段 log2/pow 差异。新增独立设备参考和 CPU float64 语义校验；最终写入仍逐字节比较。包含 Batch、视觉两项、8 个 KV 量化变体。|
|LM-head 分块累加参考|1|真实 hidden、权重及全词表输出复放，CPU 参考重现旧偏差，独立设备参考与现场完全一致。FP32 点积使用 gamma_k·sum(abs(products)) 语义界，后续 BF16 加法和截尾严格比位。|
|主 scale 与派生镜像证据|1|FP32 镜像未由本次算子消费；主 scale 的真实消费、镜像写入及恢复分开记录，不制造消费计数。|
|KV NaN 写入链|3|kv.bitflip_exponent、kv.nan、kv.misdirect.in_block：8 份真实首次差异样本经既有 where 链后的完整 SHA 与现场一致。参考按同链重算，禁止“任意 NaN 均等”。|
|跨块测试输入范围|1|短请求未跨实际 1536-token 块；用真实 >4096-token 请求验证跨块，不改日常机制。|
|第 26 行验收 trace|1|日常机制已有，补整块写入、真实消费和恢复的 acceptance-only trace。|

逐项名单保留在 v1.1 分支的 c22-survey-summary.json / rc1-registration-state.json。原件中的失败原因不覆盖。两类真实失败复放详见本目录 actual-failure-analysis.md；12/12 校准样本通过，不替代整模型验收。

## 当前候选和文件范围

源码提交 34f482ba，候选 full-c23-r1，源码清单 SHA256 `dac257d654ad44edadddf39ec6bbc54940be4ee64676b429f3bb20d634ec2a78`。本地 CPU 189/189、无设备容器 CPU 189/189 及安装检查通过。93 个旧清单文件中 79 个逐字节不变、14 个变化，新增 18 个；Native、原语、实际存储写入/恢复及公开命名不变。日常 AST 证明已通过，最终实机逐位等价正在执行，尚不宣称通过。

修改文件：

- `experiments/b3_full_20261205/test_runtime_candidate.py`
- `experiments/b3_full_20261205/trace_review.py`
- `fault_injection/b3/acceptance_trace.py`
- `fault_injection/b3/communication.py`
- `fault_injection/b3/kv_misdirect.py`
- `fault_injection/b3/kv_trace.py`
- `fault_injection/b3/matmul.py`
- `fault_injection/b3/misdirect_trace.py`
- `fault_injection/b3/quant.py`
- `fault_injection/b3/row26.py`
- `fault_injection/b3/runtime.py`
- `fault_injection/b3/vision.py`
- `fault_injection/b3/weight_trace.py`
- `fault_injection/b3/weights.py`

新增文件：

- `experiments/b3_full_20261205/acceptance_only_proof.py`
- `experiments/b3_full_20261205/precision_reference_diagnostic.py`
- `experiments/b3_full_20261205/reference_semantics_diagnostic.py`
- `experiments/b3_full_20261205/semantic_quantization_review.py`
- `experiments/b3_full_20261205/test_acceptance_diagnostic.py`
- `experiments/b3_full_20261205/test_acceptance_reference.py`
- `experiments/b3_full_20261205/test_acceptance_semantics.py`
- `experiments/b3_full_20261205/test_actual_reference_fixes.py`
- `experiments/b3_full_20261205/test_row26_trace.py`
- `experiments/b3_full_20261205/test_semantic_quantization_review.py`
- `experiments/b3_full_20261205/test_weight_scale_trace.py`
- `fault_injection/b3/acceptance_copy_reference.py`
- `fault_injection/b3/acceptance_diagnostic.py`
- `fault_injection/b3/acceptance_head_reference.py`
- `fault_injection/b3/acceptance_reference.py`
- `fault_injection/b3/acceptance_semantics.py`
- `fault_injection/b3/row26_trace.py`
- `fault_injection/b3/weight_scale_trace.py`

## 窗口与剩余时间

|步骤|实际状态|后续估计（不作为门槛）|
|---|---|---|
|c22 日常原件补采 30 项（a06）|30/30 通过；已关闭；含启动用时约 60 分钟|已完成|
|真实失败输入和参考修复|a07 诊断目的已完成，4 项完整通过、5 项诊断失败、16 项未跑；在完整单项 clean 后关闭；实际 12 份校准通过|已完成诊断，不计资格|
|c23 日常 30 项逐位对照（a08）|22:03 启动；与 a06 同题目、参数、顺序和部署|约 60–90 分钟；结束后独立比较完整 logits|
|c23 全 65 项 L3|4 个固定有界窗口已准备，12+18+18+17 项；首窗有 10 类准入负例|约 3–5 小时，参考实测再更新；仅日常对照通过后启动|
|V01–V04 A2|CPU/无设备准备继续保留|无新增失败时最早约 12 月 7 日 02:00–04:00；c23 出现问题则顺延|

时间只是估计，全部完成标准不变。失败保留原件；不能以校准或旧候选结果替代 c23 L3。发布 rc1.1 须全部门禁通过，不切 LATEST；截图和测试报告继续用 c22。

## V4 调整状态

7-token 档案 SHA `cbea08f16c4b18e9594ba1814c5e8d2393225cf360a735da4b1050f46023d890` 已核对。三路径 post-prepare 契约与下一窗口精确观测单已提交推送。需更正：ALLTOALL 无 mc2_mask；MC2 的 SP 与非 SP 分支不同；7→8 行补齐是有条件推断，实际通信路径未定；200 空 body 可以是正常健康响应。

黄区下一步按 v4-next-window-observation.md 采 7/8 token 两请求，记录真实路径、prepare 行映射、mask/切分、dispatcher 与 finalize；该文由负责人转交。公共 8 行归属、13 行选择消费仍须现场证据，V4 变更不进入 c23。

V4 契约、观测单和执行状态位于 codex/blue-v1.1-plan-20261206 的 docs/v1.1-20261206。
