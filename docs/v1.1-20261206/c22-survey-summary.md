# c22 验收路径摸底结束汇总

更新时间：2026-12-06T20:28:40.217355+08:00。65公开名 / 67内部配方，采集通过40项、失败25项、正式登记0。视觉合并名的3个内部配方沿用同位置映射说明；最终c23仍逐项说明。

所有窗口已标准清理、双rank审计归零并撤销隔离。c22冻结字节没有修改；已通过的c22结果不迁移到c23。

|问题类|数量|公开名|
|---|---|---|
|独立参考数值/位模式，具体算术归因待c23实证|18|kv.key_quant.int4.token_post、quant.saturation、quant.activation_requant、quant.requant_path、weight.precision、activation.precision、kv.precision、vision.operand_quant、vision.input_quant、quant.batch_scale_crowding、comm.allreduce_quant.entry、kv.key_quant.int4.head_post、kv.key_quant.fp8_coarse.token_post、kv.key_quant.fp8_coarse.head_post、kv.key_quant.int4.token_pre、kv.key_quant.int4.head_pre、kv.key_quant.fp8_coarse.token_pre、kv.key_quant.fp8_coarse.head_pre|
|真实失败输入待采（LM-head）|1|lm_head.accumulation_precision|
|主scale消费与FP32镜像的证据职责|1|weight.scale_corruption|
|KV写入前/后位模式，NaN规范化待真实字节证明|3|kv.misdirect.in_block、kv.bitflip_exponent、kv.nan|
|短请求没有跨真实1536-token分配块|1|kv.misdirect.cross_block|
|第26行验收trace未接线|1|attention.destination_misdirect|

## c23范围与未解决项

当前草案CPU 185项通过，旧清单93文件中81个原字节不变；修改的生产文件均限验收分支/证据模块，日常AST核对通过。还未做最终A2日常逐位对照或登记。

修改文件：

- `experiments/b3_full_20261205/test_runtime_candidate.py`
- `experiments/b3_full_20261205/trace_review.py`
- `fault_injection/b3/acceptance_trace.py`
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
- `experiments/b3_full_20261205/test_row26_trace.py`
- `experiments/b3_full_20261205/test_semantic_quantization_review.py`
- `experiments/b3_full_20261205/test_weight_scale_trace.py`
- `fault_injection/b3/acceptance_diagnostic.py`
- `fault_injection/b3/acceptance_reference.py`
- `fault_injection/b3/acceptance_semantics.py`
- `fault_injection/b3/row26_trace.py`
- `fault_injection/b3/weight_scale_trace.py`

NaN检查：c22事件只保留hash，不能确认实际/期望是否都是NaN。c23已补首个写入前和写入后差异原始字节，通用记录保留变更前区域、替换值、参考值，不把变更前区域统称为生产者输入；LM-head另采实际输入和对应权重行。独立解析位模式后仍须同设备链重放证明；不允许“NaN均等”、容差或符号零归一化通过字节门禁。

V4：负责人7-token档案SHA核对一致，三路径post-prepare契约及精确观测单已推送75e5a3ca。ALLTOALL无mc2_mask，MC2的SP/非SP分支已分开；实际路径仍待黄区窗口。见 [观测单](v4-next-window-observation.md)。

## 接续顺序与估时（推估）

1. c22实际日常原件补采30项：约60–90分钟，启动a06；同时构建c23诊断候选并做无设备检查。
2. c23实际失败输入诊断、参考归因与修复：约35–100分钟；只改验收证据，问题未定性则继续，不提前冻结。
3. 最终c23日常完整logits逐位对照：约60–90分钟，与相同部署/题目/参数的c22基线、故障、恢复原件逐位比对。
4. c23统一65项L3：约150–210分钟，按有界窗口断点继续，c22通过项不迁移。
5. v1.1 A2最早约在本汇总5小时后进入；若诊断需第二轮或L3新问题，顺延并更新。估计不是停止或跳过门槛。

不打标签，不切LATEST；截图与测试报告仍用c22。原件索引见rc1-registration-state.json。

后续复核（2026-12-06T20:49:45.207011+08:00）：40项采集通过原件的独立复审全部通过。逐项SHA见 c22-independent-review-index.json。c22正式登记仍为0，结果不迁移。
