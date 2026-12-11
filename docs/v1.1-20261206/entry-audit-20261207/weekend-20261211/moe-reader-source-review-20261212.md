# 新镜像 MoE 消费证明

依据：w83 实际安装文件，经 docker cp 只读导出，逐文件 SHA 见 moe-reader-source-manifest.json。源码不是旧静态包的 default_moe_runner，而是 runner/moe_runner.py。

链路：DeepseekV2MoE.forward 第 414 行把 hidden_states 交给 experts；AscendMoERunner.forward 第 222 行调用 _forward_entry；moe_runner._moe_forward_shared 第 166 行按当前 context 找到 runner，调用 _forward_impl；AscendMoERunner._forward_impl 第 663 行把 hidden_states 交给 routed_experts.forward_impl；后者第 563 行经 prepare 后调用 quant_method.apply(x=hidden_states)。只在原算子成功返回后，确认输入数值已消费。

新 reader 校验三份消费者源码、当前 no_compile_layers 与 static_forward_context 中同一对象、真实模型成员、runner/routed 的准确类型与 bound method、TP2/EP1/DP1/CP1、非空二维输入及非 dummy 上下文。只读取当前 MoE index，不调用会递增 index 的 get_layer_from_name。未知来源、包装、输入布局、分组或分支继续拒绝。

这仅证明 hidden_states 数值输入，不能证明 route/combine 的行归属，也不对 router_logits、input_ids 或 shared output 授予消费证明。旧 MLA 和其他消费者路由保持不变。

源码提交 4fa773d5；23 项针对性 CPU 通过，完整 1151 项、0 失败/错误、4 项依赖跳过；双镜像安装检查通过。NPU 结果待 w85 结束后另开有限复测窗口。
