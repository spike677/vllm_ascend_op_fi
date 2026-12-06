# rc1 其余 profile 闭环状态

更新：2026-12-06T04:49:56.603485+00:00；窗口 w25：WINDOW_CLOSED。产品c22，源码清单 72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458。

|公开名|组|完整回归|日常CFE|状态|窗口|
|---|---|---|---|---|---|
|vision.compute_precision|vision|PASSED|PASSED|PASSED|w23|
|vision.spatial_padding|vision|PASSED|PASSED|PASSED|w24|
|vision.output_gain|vision|PASSED|PASSED|PASSED|w24|
|vision.operand_quant|vision|PASSED|PASSED|PASSED|w24|
|vision.input_quant|vision|PASSED|PASSED|PASSED|w24|
|quant.batch_scale_crowding|b8|PASSED|PASSED|PASSED|w25|
|rope.position_clip|8k|PASSED|PASSED|PASSED|w24|
|comm.allreduce_quant.entry|communication|PASSED|PASSED|PASSED|w24|
|comm.allreduce_quant.native|communication|PASSED|PASSED|PASSED|w24|

完整回归开启采集，审查效果、真实消费、完整logits逐位恢复和双rank审计。日常CFE关闭采集。B8在w24的基线ID工具错误及w25复测分别保留，产品不改。

最终：9/9通过，65项截图资料已通过独立ZIP审查；卡2/5隔离已撤销。B8 w25完整84.16秒、日常23.66秒，真实最大批次8；产品c22不改。
