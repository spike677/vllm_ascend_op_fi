# C10 视觉组准备记录

状态：源码核对完成，尚未实现、未上卡；顺序在C08/C09之后。当前权重和采样候选不包含视觉契约绑定。

已安装0.26源码核对：vllm_ascend/ops/conv.py 的 AscendConv3dLayer.forward_oot 实际返回 self._forward_conv(x)；vllm/model_executor/layers/conv.py 的 Conv3dLayer._forward_conv 调用 F.conv3d，真实参数是input、weight、bias、stride、padding、dilation、groups。不能依据旁边的BatchMatMul注释把它算作linear。_forward_method与forward_oot必须核对同一函数对象、同一实例。

需要采集：真实视觉请求的Conv3d前置输入和参数引用；完整aten::conv3d或aten::convolution schema及本次options；模块实际返回到下游数值读取（view/transpose/cast只延续关联）；当前框架函数对象、源码、有效patch和请求帧。基线的输入/权重核为2×16×16，步长2×16×16，padding为0、dilation为1、groups为1。故障态按未修改的vision.py核对私有参数：padding输入变为2×31×31、原卷积参数不变；compute_precision使用私有FP16参数；input_quant/operand_quant保持形状和dtype并使用私有副本。原权重不可写。

公开项四个直接依赖C10：vision.compute_precision（对应三个内部配方）、vision.input_quant、vision.operand_quant、vision.spatial_padding。另有vision.output_gain依赖C01/C02和同一vision.patch_conv3d角色；本组必须补视觉返回到消费者的真实证据，再选择observed_consumer_only分支，不能因文本C01/C02已经通过就自动开放视觉项。

实现时保留现有文本C01/C02的证据和角色；视觉入口变化只撤销相关视觉角色，不能将一个视觉故障推断成所有文本不兼容。C10绑定与视觉C01/C02补证均来自当前进程实际图文请求，不能用离线配置或CPU PASS取代。

验证沿用冻结c22的真实图片SHA、请求、4/8 token和命名，逐个正式inject、消费证明、standard clean、完整恢复和双rank审计，另作源码字节比较。故障数学、参数和名称不变。未观测到卷积或forward_oot身份不一致就拒绝，不改用linear代理。
