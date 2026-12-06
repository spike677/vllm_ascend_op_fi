# c23 验收参考进展

更新：2026-12-06T22:06:09.263346+08:00。以 c22-survey-summary.md 和 execution-state.json 为当前状态。

候选 34f482ba / full-c23-r1 已通过 CPU 189 项和无设备检查。实际 NaN 位模式及 LM-head 全宽失败输入已复放定性，12 份校准通过。a08 正在做 30 项完整 logits 日常对照；后续 65 项 L3 固定队列已准备，登记仍为 0。

严格设备字节门禁与 CPU float64 算术语义分别核对；旧校准或诊断结果不转为资格。详见 actual-failure-analysis.md。
