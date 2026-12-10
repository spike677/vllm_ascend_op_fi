# 新镜像后续窗口：保留失败，分离定位与其他角色

依据：w20 的 Batch 关闭返回 M2_FULL_OUTPUT_NOT_RESTORED。双 rank 仅 choice 1 的四个位置完整 logits 不同，其他七题相同。w15 是 language-model-only；w20 是加载视觉塔的完整实例。不能把前者的预热结果迁移成后者的恢复证明。

先完成正在运行的原镜像 w21（r6b，21 项日常循环加 validation4），不打断。下一窗口仍使用固定 r6b 与新镜像完整模型，先做无注入控制：原启动文本预热 → 一次 B8 预热 → 与 w20 相同的文本请求 → 三次 B8。固定次数、choice index 对齐、两个 rank 的完整 logits；每段审计归零。无论是否漂移，本阶段都不调用 enable，不覆盖 w20 失败。

随后检查其余角色。Batch 明确暂缓注入，不将另一个量化代表项的通过当作 Batch 通过。`decoder.dynamic_quant_projection` 可使用同角色的非 Batch 配方，回执保留真实名称。KV、采样等若被新栈门禁拒绝，保留具体原因；恢复未证实立即停止。窗口仍限制 7200 秒，保留原件，退出撤销隔离。

工具：`prepare_p3_full_profile_control.py` / `p3_full_profile_control_window.py`。控制与试验的判定分开记录，产品代码、恢复规则和候选源码清单均不改变。
