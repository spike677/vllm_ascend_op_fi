# Qwen4 共享 DQ 回溯校准

产品 e01ca4f85，完整 CPU 1086 项，0 失败/错误，4 个服务依赖项跳过。只替换新镜像 Qwen4 的 dynamic_quant_projection 角色证明，其他角色值不变。

实际量化制品的 INT8 线性投影只有 10 个 full-attention 层的 QKV 和 indexer QK。主投影读全行，indexer 读实际 token 行前缀；运行时按 owner、代际、模型步骤、请求与精确 tensor view 维护双消费者账本。共享包只变换一次，两次真实 QMM 都必须被观察到。长输入进入上游独立 DQ 分支时按各自的 DQ/QMM 关系核对，不伪造共享命中。

正向源码推导包含六个变体：row9、row10 两档、row11、row31.scale_transfer、row37。row7.projection_input_loss 与 row31.requant_path 的共享包处理器尚未适配，精确名称守卫拒绝，不能继承旧的整角色放行。PCP、融合加宽 QKV/indexer、MXFP8、LoRA 和 MTP 不沿用本证明。

A3 当前共 110 条历史观察；107 条完成回溯语义核对。103 条带正向源码连接，7 条带负向源码审查；其中 3 条历史观察没有完整收尾证明，保持不完整，因此不是 110 条实机通过。历史错误（共享 rotary 误拒、采样走 head 守卫、旧 M1 证明过泛）保留原归因，不修改历史回执。回溯不计前瞻预测准确率。

新协议尚未通过 NPU 候选验证；B/C 的下一轮候选将使用同一产品注册表及门槛。
