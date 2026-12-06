# rc1 其余 profile 闭环状态

更新时间：2026-12-06T04:37:46.770838+00:00。窗口 w24：READY。c22 源码清单 SHA：`72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458`。

授权：附件 1d322ecc；取消75分钟总时限，每窗口最多2小时，失败最多修两轮，范围或语义变更先请负责人决定。

|公开名|组|完整回归|日常 CFE|状态|
|---|---|---|---|---|
|vision.compute_precision|vision|PASSED|PASSED|PASSED|
|vision.spatial_padding|vision|PASSED|PASSED|PASSED|
|vision.output_gain|vision|PASSED|PASSED|PASSED|
|vision.operand_quant|vision|PASSED|PASSED|PASSED|
|vision.input_quant|vision|PASSED|PASSED|PASSED|
|quant.batch_scale_crowding|b8|FAILED|待执行|FAILED|
|rope.position_clip|8k|PASSED|PASSED|PASSED|
|comm.allreduce_quant.entry|communication|待执行|待执行|RUNNING|
|comm.allreduce_quant.native|communication|待执行|待执行|未开始|

完整回归开 logits 采集，审查效果、消费、逐位恢复和双 rank 审计。日常检查关闭采集，检验 CFE、回答效果、恢复及消费计数，不将其单独描述为完整 logits 证明。

仅使用一个服务；视觉请求串行，B8 单次八题。每条视觉请求前清空 encoder cache，处理器缓存为0，固定图片SHA。8K实际输入4659–4678 token。
