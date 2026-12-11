# KV 块内错写数值观测修复

w89 的 GLM/0.26 回执记录每层 applied=4、consumed=3、failed=0，恢复已证实；但数值变化表为空。源码确认 kv_misdirect.call 与 misdirect_trace 仅记录错写、归属和恢复，没有将正确写入与错写后的真实值交给 EffectChanges。因此不能把 VALUE_CHANGE_NOT_OBSERVED 等同于机制没有效果。

改动只有三份文件：kv_misdirect.py 加入观测；kv_misdirect_sources.py 更新对应精确 SHA；test_misdirect_effect.py 验证观察与实际值一致。统计读取原 writer 完成后的正确源/目标槽，对比本次错写后的两个槽。仅在已有数值观测器开启时执行；原 writer、错写顺序、租约、消费和恢复流程不变，没有重放算子。

针对性检查 28 项通过；完整候选 CPU 1174 项、失败 0、错误 0、跳过 4。独立解压核验 636 文件。双镜像无设备安装均通过（0.26 约 17.4 秒，新镜像约 39.4 秒）。源码提交 a3a2685fd，候选 p3-core-misdirect-effect-20261212，清单 SHA 066ea045d627f3d537f6eddd10940bf46ce40b6455b256f1c98199abb5106a6e。

w98 是这一验证线的第一次有原因重试，单独保留 w89 首次结果。只复测 kv.misdirect.in_block；跨块原件是零命中，未用本次块内结果替代。预测不改、无资格登记、无标签。
