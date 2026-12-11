# GLM 新镜像剩余证据边界（w94）

25 个变体：7 通过、5 失败、13 改写前拒绝。与 w91 合并后全部 67 个内部变体均已有观察；首次和修复后分别统计。

- Native V-tail：直接索引真实物理槽，不再将带 stride 的 V cache 整体 view。w94 新镜像与 w95 旧镜像均独立通过；不将这个结果扩展到其他 KV provider。
- 通用 KV 六项：两个 rank 均在改写前以 B3_KV_STRIDED_ROUTE_UNREVIEWED 拒绝，审计资源为零。这是冻结组件规格漏列适配器布局边界，预测保持原值。
- logits inf/nan/random：两个 rank 的 lm_head 均 applied=4、consumed=0、failed=4；原件证明改写和恢复，但没有真实数值读取证明。当前消费者观察不能覆盖本次采样链，不能将 all_gather、alias 或 copy 记成数值消费。
- 激活 NaN/zero：全部位置有四次改写和消费、无运行时错误，但 NaN 的下游 318 个位置、zero 的 MLP 80 个位置没有观察到额外数值变化。该统计说明全站点同时注入不等于每个位置独立有效；保留逐位置门槛，不把总体输出异常替代逐位置效果。

源码复核：保存的框架 sampler.py 第 275–367 行走 apply_sampling_params / apply_top_k_top_p / gumbel_sample。它提示还需结合 Ascend 运行实例证明采样内核入口，单靠该静态文件不能证明本次实际读取。后续应在实际采样函数边界核对输入存储、请求映射、读完成与恢复；本轮不通过盲目加名单或重复运行弥补证据。

原件：w94-position-failures.json、w94-independent-review.json、w94-v3-observations.json；完整原件保存在 .codex-tmp/p3-live-20261210/w94/originals/w94。

采样源码 SHA256：984b334c4d996550481d9bae4d9ccd57b3c208ad3fe1579d9c9f794e0be58b40
