# Scale 派生副本取证修正

未分块 W8A8 QMM 读取 BF16 主 scale；FP32 派生副本需同步改写与恢复，但不能虚构一次数值消费。已有 prepare_metadata 拒绝非零 _chunk_size。

本次将 weight_scale 的验收计数单位记为 owned_parameter_bundle：主 scale 与派生副本合为一组，主 scale 必须观察到真实 QMM 消费，派生副本单列参考值、实际改写值和精确恢复 SHA。运行时物理写入计数仍为每组两个区域。其他权重项仍使用 owned_parameter_region。

CPU 已复现旧实现将合法派生副本误报为缺少消费者。修正后 1,051 项通过、4 项依赖镜像内检查；负例覆盖主/副本恢复不一致、没有真实主消费者、写入前参考不一致。最终源码与干净测试导出逐字节一致，见 v3-scale-proof-verification.json。产品提交 f3265423d 已推送；NPU 验证待做，不登记资格。
