# c22 第26行与20/41补跑结果

全部通过。第26行完整回归实耗168.1秒；8题×4/8 token共16请求，完整logits采集开启。源码清单：`72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458`。

16/16回答变化，非有限响应0；最大故障/基线耗时比2.950，全部低于5倍且低于300秒。无HCCL错误。

clean后16条回答及完整logits与基线逐位一致，同请求两个rank的logits哈希一致；双rank审计归零，native_regions=0。

| rank | 层数 | applied | consumed | failed |
|---|---:|---:|---:|---:|
| 0 | 16 | 1536 | 1536 | 0 |
| 1 | 16 | 1536 | 1536 | 0 |

日常入口补跑（采集关闭）：

| 项 | 回答变化/2 | 非有限/2 | inject秒 | clean秒 |
|---|---:|---:|---:|---:|
| attention_destination_misdirect | 2 | 0 | 0.311 | 0.320 |
| kv_tail_corruption | 2 | 0 | 0.308 | 0.301 |
| projection_input_buffer_swap | 2 | 0 | 0.327 | 0.328 |

按负责人规则冻结c22：53项直接沿用c21日常结果并附字节迁移证明；第20、41行使用c22新结果，第26行新增，合计56项文本截图就绪。此处不授予验收登记。
show公开上限为3276有效token行。上限由实际Native预算计算；CPU覆盖129行整块写入、3277行写入前拒绝、部分列/恢复/同层同一步负例。A2结果对应本次16条请求，不将CPU资源边界测试写成3276行A2实测。

详见c22-row26-release-review.json、a2-w21-progress.json、a2-w21-daily-progress.json及关闭窗口的归档SHA。
