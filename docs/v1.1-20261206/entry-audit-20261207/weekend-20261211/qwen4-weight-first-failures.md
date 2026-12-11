# Qwen4 权重首轮与修复复测

w58 原件和独立审查保留，结论为两个变体均未通过，不能登记或计作完成。

| 项目 | 定性 | 处理 |
|---|---|---|
| weight.requant_bias | 两 rank 在写入前报 B3_WEIGHT_LAYOUT。实际 o_proj 是 BF16、AscendUnquantizedLinearMethod；本命名变体要求 INT8 | 当前选点不适用。保留拒绝，不把 INT8 变体扩成 BF16。转用已有 LM-head 权重变体验证持久权重路径 |
| lm_head.accumulation_precision | 计算在 prepared runner 的 sample_tokens，原采样包装没有收集 matmul 的真实消费者和帧计数，出现 M2_COUNT_FRAME_JOIN_UNPROVEN | 新增 matmul_sample.py，只把真实采样增量加入当前 execute 帧；不重放计算、不合成消费计数 |

修复提交 `5c053493c48c7a0365f0c833a43ccd1f7ad2eea5`。28 项相关 CPU 通过，独立导出候选完整 CPU 970 项、失败 0、错误 0；4 项服务依赖留给镜像内检查。026、新镜像各自无设备检查通过，来源与候选清单一致。4 个受保护恢复/读取者文件逐字节不变，见同级候选 identity.json。

候选 `p3-core-head-sample-r1-20261211`，源码清单 SHA `e149a284e42d305ee42b9103ab8eef6af04b0136742f0cfc0d6431cfd36dad5e`。

w59 在模型启动前 4 秒内失败：工具把两个 LM-head 公开名当作旧 21 项请求原件的索引。无注入、无模型启动；原件保留。修正工具后按一次有原因重试进入 w60，同一产品候选。逐变体模式覆盖两个 LM-head 变体，不按同一 role 合并。实际请求仍由封存的 validation profile 选定。

w60 已完成，独立审查：LM-head 权重通过（rank0 写入并逐字节恢复 12288 字节；rank1 为合法非所属词表分片），本题回答未变化。矩阵乘尚未通过：两 rank 都实际执行 4 次，all_gather 未传递读取谱系，因此消费 0、失败 4；输出虽变化也不据此通过。采样帧计数修复有效，但仍需补通信搬运后的真实数值读取和数值变化证据。两个变体工程恢复均独立核实。本结果未授予资格。
