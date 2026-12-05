# 通用故障能力：20项已批准清单

依据附件 `6d6b3b04-743e-4c3e-a453-9a867d197e10`。负责人于2026-12-05 23:37确认名单和范围；47项故障库实现与第14行修复继续。下面每项均为独立固定配方，无用户强度参数，list单列“通用能力（不对应故障库行）”。

| 目标 | 名字 | 固定变换/元素范围 |
|---|---|---|
| weight | generic.weight.bitflip_sign | INT8最高存储位XOR 0x80，固定少量元素（见下方当前规则） |
| weight | generic.weight.zero | 选中权重全部置零 |
| weight | generic.weight.random | 选中权重全部替换为固定种子的INT8全范围整数 |
| weight | generic.weight.precision | 选中权重按固定signed INT4重新量化，再还原为原INT8存储，不改实际算子格式 |
| activation | generic.activation.bitflip_sign | 实际浮点格式的符号位，固定少量元素（见下方当前规则） |
| activation | generic.activation.bitflip_exponent | 实际浮点格式的指数最高位，固定少量元素（见下方当前规则） |
| activation | generic.activation.zero | 全部有效输出置零 |
| activation | generic.activation.nan | 固定少量元素（见下方当前规则）写quiet NaN |
| activation | generic.activation.inf | 固定少量元素（见下方当前规则）写+Inf |
| activation | generic.activation.random | 全部有效输出替换为固定种子的[-64,64]值 |
| activation | generic.activation.precision | 全部有效输出per-tensor signed INT4 fakequant，scale=absmax/7 |
| kv | generic.kv.bitflip_sign | 新写K/V的浮点符号位，固定少量元素（见下方当前规则） |
| kv | generic.kv.bitflip_exponent | 新写K/V的浮点指数最高位，固定少量元素（见下方当前规则） |
| kv | generic.kv.zero | 新写K/V全部置零 |
| kv | generic.kv.nan | 新写K/V固定少量元素（见下方当前规则）写quiet NaN |
| kv | generic.kv.random | 新写K/V全部替换为固定种子的[-64,64]值 |
| kv | generic.kv.precision | 新写K/V分别per-tensor signed INT4 fakequant，scale=absmax/7 |
| logits | generic.logits.nan | 每条有效logits行1个词表列写quiet NaN |
| logits | generic.logits.inf | 每条有效logits行1个词表列写+Inf |
| logits | generic.logits.random | 全部有效词表列替换为固定种子的[-64,64]值 |

weight为全部真实全注意力o_proj量化投影，复用已实测约240MiB/rank的范围，快照上限1GiB/rank；不是整个模型所有13GiB/rank权重。activation为所有decoder层内input/post-attention Norm、MLP输出和Attention输出，去重实际对象，排除logits、Q/K Norm和final Norm。KV为全部全注意力层、本请求的新写K/V槽位；不跨请求、不写空闲/复用页面。logits使用真实模型输出、有效行和真实词表列，不把padding列计入。

INT8权重没有指数域，故不提供 generic.weight.bitflip_exponent；同样不提供权重NaN/+Inf。若以后要翻weight_scale的浮点指数，属于另一目标，不能冒充INT8权重指数。KV的+Inf和logits的位翻转/置零/降精度按本轮指定矩阵不提供。FP16、BF16、FP32的实际位布局分别验证：符号位15/15/31，指数最高位14/14/30；INT8最高位7。位操作使用等宽整数视图，不能通过数值强转模拟。

最新夜间规则替代原1%起步：激活和KV每个目标张量每次调用先改1个元素，调用序号参与seed42确定性选点，且不改变业务随机数；权重位翻转每矩阵先4个，inject时选定后固定；logits NaN/+Inf每有效行1列。效果不足按1→4→16→1%扩大，每次记录原因和新配方SHA；运行中不自适应。置零/随机值/降精度仍全范围。非有限值必须结构化返回、服务存活并精确恢复。

复用同一原语、位置表、分发点和恢复协议。权重一次写入+完整分配恢复；激活和logits开关+私有输出；KV页面代际+新槽位释放前恢复。CPU覆盖20组合、逐dtype位布局、固定随机性、原输入不变、非有限响应和非法组合拒绝。文本窗口各目标先选1–2项实测，通过后各组合验收单循环重新登记；通用项与47项分开统计，均使用各自的新L3。

参考公开源码的分层方式：[PyTorchFI core](https://github.com/pytorchfi/pytorchfi/blob/1acb34294c5aaa2618e892be6a7c1d31ae9b8cfe/pytorchfi/core.py)、[官方示例](https://www.pytorchfi.dev/example)。现有研究已固定四个项目的源码提交和SHA，见research.md。DemonCAT FaultInjector相关源码仍未在本地获得，不能据文字材料声称已核实其实现或性能。本产品自行实现Ascend位布局与在线恢复，不复制整模型deepcopy策略。

比例升级需要实测记录；1%为阶梯末级，非默认值。
