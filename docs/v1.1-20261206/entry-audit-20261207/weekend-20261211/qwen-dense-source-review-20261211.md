# Qwen3.8 密集层源码关联

覆盖两个镜像的 3 个 Norm 变体、SwiGLU 尾数代理和 MLP 输出代理，共 10 项。只替换这两个模型的 6 个角色证明；其他角色值不变。

0.26 的 AscendQwen3_5DecoderLayer 仅定义，未安装；实际继承 Qwen3NextDecoderLayer.forward。新镜像才安装 Ascend 的 forward，并带有 dense SP 初始化包装。运行时核对实际函数身份，要求完整 dense 层、SP 关闭、layer_scale 关闭、无额外 hidden-state 消费者。

新版 MLP 经过 maybe_fused_act_quant。SwiGLU 变体必须证明实际 input quant key 为空、选择器确实调用 act_fn；有融合 key 则拒绝沿用此证明。整体 MLP 输出代理不依赖这个内部选择，仍核对其输出进入下一层 input Norm 或末层 Norm。Norm 同时关联 full attention 和 GDN 两种实际层，不把 GDN 假定为普通 attention。

产品提交 df1132cc4，独立导出完整 CPU 1060 项通过、4 项待镜像内检查，回执 v3-qwen-dense-cpu.json；文件 SHA 已逐个核对。新候选尚未做 NPU 回归，不登记资格。回溯校准当前 110 条命名观察中 32 条已挂接新的 v3 源码证明，其余仍明确标注旧 M1，不能算作预测准确率。
