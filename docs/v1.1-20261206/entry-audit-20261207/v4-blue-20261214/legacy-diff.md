# 两版实测差异复核

按已审查的最后一次变体回执比较。67 个内部变体包含通用原语，不按库行相加。旧预测不授予或撤销实测资格。历史窗口有绑定和审计摘要，缺少当前匹配器所需的双 rank 完整模块、别名、参数与消费事件。下列差异不外推为模型缺少能力。

## glm

0.26 通过 31，Qwen4 镜像通过 17，共同 17。

|变体|通过镜像|另一镜像所缺证据|
|---|---|---|
|b3.row14.key_floating_quant.head_post|0.26|工具未适配，需现场 KV 页布局和读写证明|
|b3.row14.key_floating_quant.token_post|0.26|工具未适配，需现场 KV 页布局和读写证明|
|b3.row14.key_integer_quant.head_post|0.26|工具未适配，需现场 KV 页布局和读写证明|
|b3.row24.sampling_noise_bias|0.26|工具未适配，原角色门禁拒绝，待实例重匹配|
|b3.row40.kv_misdirect.in_block|0.26|工具未适配，需现场 KV 页布局和读写证明|
|generic.kv.bitflip_exponent|0.26|工具未适配，需现场 KV 页布局和读写证明|
|generic.kv.bitflip_sign|0.26|工具未适配，需现场 KV 页布局和读写证明|
|generic.kv.nan|0.26|工具未适配，需现场 KV 页布局和读写证明|
|generic.kv.precision|0.26|工具未适配，需现场 KV 页布局和读写证明|
|generic.kv.random|0.26|工具未适配，需现场 KV 页布局和读写证明|
|generic.kv.zero|0.26|工具未适配，需现场 KV 页布局和读写证明|
|generic.logits.inf|0.26|工具未适配，缺采样计算消费|
|generic.logits.nan|0.26|工具未适配，缺采样计算消费|
|generic.logits.random|0.26|工具未适配，缺采样计算消费|

按两镜像分别补同制品的发现窗口。长输入、随机采样、KV 跨块和直接权重读取按机制触发。先取两个 rank 的实际绑定和消费者，逐项复核 pending_discovery，已通过的配置不重复登记。

## v2lite

0.26 通过 22，Qwen4 镜像通过 23，共同 21。

|变体|通过镜像|另一镜像所缺证据|
|---|---|---|
|b3.row19.accumulation_precision|Qwen4|工具未适配，保留原拒绝，待补现场证据|
|b3.row24.sampling_noise_bias|0.26|工具未适配，原角色门禁拒绝，待实例重匹配|
|b3.row38.communication_quant.native|Qwen4|工具未适配，保留原拒绝，待补现场证据|

按两镜像分别补同制品的发现窗口。长输入、随机采样、KV 跨块和直接权重读取按机制触发。先取两个 rank 的实际绑定和消费者，逐项复核 pending_discovery，已通过的配置不重复登记。

