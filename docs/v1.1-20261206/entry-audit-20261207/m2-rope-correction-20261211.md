# RoPE 旧拒绝原因更正

w29 的 `b3.row6.position_clip` 原件不支持“融合入口没有命中”的旧判断。旧失败保留，归因更正为测试配置未满足 4096 阈值。

- `validation.json` 将该配方映射到 `text`，实际请求为解释天空为什么蓝色的短句，生成 4 token。
- `p3-role-trials/b3.row6.position_clip.json` 的 rank 0 首站点 `effect[0]` 明确记录 `cos_sin_operand` 调用了 4 次，比较 4992 个元素，变化 0；应用/消费/失败均为 0。两个 rank 的完整目标表仍以原件为准。
- `rope.RopeMode` 已经拦截融合算子。它校验 `cos_sin == cache[positions]`，再以截断后的 position 选择 cache；只有 position >=4096 才计应用。短请求零应用是预期结果。
- 旧 `p3-w29-discrepancy-review-20261211.json` 中该项“rotary_emb.forward zero hits → 缺入口”的推断撤回；不修改 w29 回执，不将其改成通过。

后续复测使用既有封存 8K 原题和真实 tokenizer 确认阈值，记录 position、cos/sin 选择和融合消费者关联。当前实现的精确范围是“经校验的 position→cos/sin 查表替换”；它不修改请求的其他 position 用途，也不等价于任意修改 Q/K。是否满足该配方的原语义按此明确范围审查。
