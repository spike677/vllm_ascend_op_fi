# Qwen 输出与量化消费链

两个镜像各补 7 个通用激活、8 个动态量化、7 个参数、1 个末层投影变体的源码证明。通用激活覆盖 input Norm、post Norm、MLP、full attention 或 GDN 的实际输出，并映射所有立即消费者。量化链核对 DQ 的 INT8/scale 进入唯一 QMM，再回到实际投影调用；预先核对完整目标集合、实际 TP、函数、独立存储及 unchunked/custom_op 分支。

另补两个镜像各 2 个标准 TP 通信变体和旧镜像 1 个采样变体，沿用现有 collective/sampling 协议。TP 数据组不替换成全 Worker 控制组；新版 V2 sampler 仍因没有已适配的 Python 随机噪声操作数而关闭。

产品提交 de5864844。最终完整 CPU 回归为 v3-qwen-shared-cpu.json：1065 项通过、4 项待镜像内检查，文件 SHA 已核对；v3-qwen-projection-cpu.json 是加入通信/采样前的中间候选，不能替代最终回执。11 个模型/镜像/角色值改变，其他角色值一致，详见 v3-qwen-shared-registry-impact.json。该批尚未做新候选 NPU 回归，不登记资格。

回溯校准仍在进行。110 条独立命名观察中 82 条已有 v3 源码关联；未完成的 KV、视觉、RoPE、Native/local-column 关联继续保留旧证明标记。旧版 sampler/rotary 的两次拒绝保留原件，归因为当时适配器缺陷，不将后来成功覆盖旧记录；其余静态过度放行已有源码否定说明。这些均不是前瞻预测准确率。
