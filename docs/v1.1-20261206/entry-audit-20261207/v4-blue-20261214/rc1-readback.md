# rc1 公开名回归

[归档 65 名](rc1-receipts.json)和[新普查预测](q38-survey-r1-forecast.json)按公开名指向的实际内部实现对照。原标签是 blue-b3-text-20261206-rc1，原审查的源码清单 72c1ace8…，本次安装的源码清单 67e3e20e…，不迁移资格。以下按 0.26 镜像、真实 W8A8 权重、TP2、单条文本的当前观测统计。

|本次结果|公开名数|差异及下一步|
|---|---:|---|
|已看到绑定目标的调用|52|仅作为试验候选，不能据此声称 52 项已重新注入|
|视觉调用缺失|5|文本没有图片。用原视觉 profile 复核 compute_precision、spatial_padding、output_gain、operand_quant、input_quant|
|共享旋转模块别名|2|position_clip 和 position_row_swap 各有 16 个绑定名，默认去重只读到 1 个；需列出同对象别名并核实实际算子|
|lm_head 和 logits|5|vocabulary_collapse、accumulation_precision 与通用 logits 的 nan、inf、random。有 compute_logits 返回记录，未证明具体投影读取|
|原生依赖|1|comm.allreduce_quant.native 缺 HCCL 动态库 SHA。保留拒绝，与 entry 分开核验|

对应 67 个内部实现有 52 个 MATCHED、14 个 UNKNOWN、1 个 INCOMPATIBLE。vision.compute_precision 另两个同名内部实现不能由库 16 的回执替代。新流程还没有覆盖全部公开名。预测结合旧产品的双 rank 启动目录与本次观测，不用旧资格推断支持。