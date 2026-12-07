# C15 / C21 剩余接线

本页记录源码审查后的实施顺序，不授予绑定。C16/C17/C18 的 ca50 故障恢复验证先完成。C14 MLA 在本实例未观察到，继续 unknown。

## C15：pre-RoPE 私有参考

现有 `rope.RopeMode` 已在 pre 变体中执行：真实 fused RoPE 一次；以相同输入、只将 cos/sin 换为恒等旋转，再生成私有参考；将真实 key 与参考按 site 保存；真实 writer 取出该对并检查指针和元素数。量化使用参考的尺度，传入 writer 的仍是真实旋转后 K 的量化结果。不能把 C13 的普通旋转证明直接当作 C15。

观测需要记录同一步、同一层、同一请求的 fused schema、所有标量选项、真实 qkv/权重/cos/sin 身份及版本、真实 K 与恒等参考的身份、shape/dtype/device、参考的独立存储，以及 writer 实际取出的 key/reference 对。参考仅私有生命周期，不写回原输入或旋转 cache。C15 明确允许恒等重算；不额外重放业务前向，不改变现有数学。实际模型、kernel、原始方法及 cache 身份均纳入失效检查。

只读阶段证明实际入口和参考生成可行；故障阶段还须证明该参考确被本步 C16 writer 使用，之后接现有 C17 slot、C18 reader、C20 页释放恢复链。四个 pre 公开名各 16 组完整对照。不满足真实 reference/writer 关联时保持 unknown。

## C21：同请求错槽

现有 `kv_misdirect.call` 先让真实 writer 完成，保存正确 post-write 值，然后将源槽恢复为旧值、把新值写到同请求目的槽；`supersede_by_legal_writer` 保障合法后写优先。不能用普通 C16 writer 的前后值证明错槽完成，因为错槽发生在 writer 返回之后。

观测边界需要覆盖 `kv_misdirect.call` 的实际执行：Engine request/generation/group、当步 slots、held slots、实际 source/destination、in/cross-block 关系、无目的槽的 skip、原 source 字节、真实 writer 完成后的 source/destination 字节、错写后两处字节。按实际 head/块几何计算，不使用固定 TP 或固定页号。

独立复核须证明：源/目的同属真实请求；目的不在 held 集合且关系正确；正常 writer 仅调用一次；错写后源等于旧值、目的等于 intended；真实 C18 reader 读到对应 cache；合法后写优先；C20 释放前恢复的是正确 post-write 值。两变体各 16 组完整对照，双 rank 审计归零。写入后原件不完整属于共享恢复风险，不靠跳过审查继续。

C25–C31 的 Native 接线排在上述 KV 契约后；不修改 Native 20/26/41 的实现或 ABI。以上待做项不计入当前 43/65。
