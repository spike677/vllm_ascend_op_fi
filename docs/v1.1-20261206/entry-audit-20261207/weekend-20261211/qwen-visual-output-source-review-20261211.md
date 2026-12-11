# Qwen 视觉与 attention 输出组合审查

产品提交 `0eb668be8`；两个镜像各补 7 个视觉、3 个 attention 输出命名变体。

视觉由实际 `AscendConv3dLayer.forward_oot` 进入继承的 `_forward_conv` / `F.conv3d`，再经 patch hidden view、位置嵌入加法进入视觉块。不能用没有视觉塔的文本对象证明此链。门禁检查 OOT 真实函数对象、原始参数及 2×16×16 几何；新镜像 raw/stock 像素预处理在此之前汇合，预计算 image_embeds 或 encoder cache 命中不构成真实卷积调用证据。

Qwen attention 输出经过可选 sigmoid gate 乘法后才交给 o_proj，已明确区别于 GLM 的直接消费者。alias 要求自然 base/view、真实写入一次且返回原 base；denominator64 仍标注输出效果代理。Native 第26行是同层、同一步 FIA 输出主动替换 residual 前缀的注入关联，不声称这是自然模型数据流。当前 3072/5120 宽度明确保留，C3 后续再做实际几何通用化。

完整 CPU：1078 项通过，4 项跳过，无失败；六个文件 SHA 与回执一致。登记只有两个模型×两个角色的证明值改变。生成文件采用每条 proof 一个紧凑 Python 字面量，排版调整前后完整 REGISTRY 值逐项相同（单独回执）；不改变资格或执行逻辑。

A3：110 条命名观察中，95 条有正向 v3 源码链，7 条有已重新编译并核对原始源码/配置的负向审查。100 条回溯观察已完成定性；不完整原件继续保留，不把它们计作失败或成功，不计算前瞻准确率。还需 Qwen38 Native 输入/局部列矩阵，以及 Qwen4 shared-DQ 的源码关联。

新候选 NPU 回归未执行；没有冻结预测、登记资格、打标签或切换 LATEST。
