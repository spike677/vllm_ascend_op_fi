# 验收参考修复设计记录（摸底初期存档）

本文件保留摸底初期的设计依据，下文“尚未”均指当时状态。当前进展见 repair-plan.md：c22 摸底、30 项日常原件补采已结束，c23 诊断已启动。

产品尚未改动。下列证据只用于确定 c23 的修复方案；不能充作 c23 L3。

## 固定栈的数值参考

c22 用 CPU 执行同一公式并与 NPU 替换值逐字节比较。无模型诊断已证明，固定 CANN / torch_npu 栈的 FP32 除法、log2/pow 在边界上不总与 CPU 相同。例：CPU 的 -63.5 与 NPU 的 -63.499996185 在 round 后分别得到 -64 和 -63。改变故障公式或容忍这些差值都不符合本次任务。LM-head 的真实请求参考失败仍在定位；首轮 16 组小输出宽度的 BF16 归约未复现差异，不能把它提前归因于相同问题。

候选方案是独立的设备算术参考：只读原始生产者输入及原始 scale，以单独实现重建预期值，不读取实际 replacement，不调用故障实现。保留 CPU 阶段对照作为算术解释；正式检查仍要求 dtype、shape、全部字节完全相同。该参考证明的是已固定软件栈上的配方实现，不声称 CPU 与 NPU 的算术逐位一致。故意改错一位必须继续拒绝。当前 68 组合成对照通过，尚未接入产品或正式验收。

具体结果保存在 v1.1 工作区 docs/v1.1-20261206 的 quant-math-diagnostic-a04.json、quant-boundary-diagnostic-a04.json、device-reference-proposal-a04.json，均对应固定 c22 的独立进程，不加载模型、不修改服务。

## 第 21 行 FP32 派生 scale

实际安装方法路径为 /vllm-workspace/vllm-ascend/vllm_ascend/quantization/methods/w8a8_dynamic.py，SHA256 ac9bd6ec05356b639665ec05ae21b19e1d0f0dc6723f7568b2f0ab70821285de，与产品门禁一致。AscendW8A8DynamicLinearMethod.apply 的非分块分支只把 layer.weight_scale 传入 QMM；weight_scale_fp32 在加载后构造，不进入该分支。

a04 第 21 行两 rank 各改动 32 个区域：16 个 BF16 主 scale 有真实 QMM 消费；16 个 FP32 镜像无消费者。标准 clean 的全部快照逐位恢复，audit 归零。当前 trace 把每个镜像也当成计算输入，因而拒绝。不能简单把镜像 consumed 设为 1。

候选证据结构：以每个实际 scale 计算目标为主事件，记录 BF16 主输入的真实读者；关联 FP32 镜像作为同一操作的附属一致性区域，分别记录原字节、独立预期、实际写入和恢复，明确 consumed=false / unused_by_admitted_scheme。主事件只有在主输入实际被读且两区域都恢复时才完整。继续保留两个区域的真实物理写入数，避免把 32 次写入混称 16 次。若源码 SHA、对象绑定或分块路径不符，写入前拒绝。最终方案待全部摸底汇总后实施和测试。
