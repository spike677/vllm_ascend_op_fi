# C16–C19 只读准备及后续实际验收

顺序：C11 当前窗口收尾 → ca43 安装包单独只读窗口 → 审查真实写读/头分片/页归属 → 缺口修正并 CPU/无设备 → 实际 KV 故障与恢复。只读观测不增加 43/65 的故障通过数。

只读窗口启用已在 ca35 验证的 Engine 页协议，选 c22 的 4/8 token 基线各一条，不开启故障。保存实际 `reshape_and_cache` 和 `forward_impl` 的函数/源码、真实 scatter/FIA schema 与全部 options、slot tensor 与 block table tensor 身份及整数内容、每层 K/V 写入前来源字节和写后槽位字节、Engine 请求代际与最终释放回执。记录 qkv_proj 的真实头数/副本数/tp_rank/tp_size，不先猜头归属。

当前公开源码判断：0.26 BaseDeviceAdaptor scatter 显式 cache_mode=Norm；当前 eager 非 FULL_DECODE_ONLY 且 head_size=256，因此 PA 路由不能仅凭名称纳入通过。现场需保留实际配置、来源函数和调用证据。尚未观察的 C19/MLA 路径不授予绑定。

后续注入仍逐项证明原配方写入、真实消费者、标准恢复与 c22 完整 logits/回答一致、双 rank 审计零。C15 的 pre-RoPE 参考、C21 错槽和 Native row41 各自单独补其依赖，不能用通用 writer/reader 片段代签。Native、数学与公开名不改。
