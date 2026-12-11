# Qwen RoPE 与全注意力 KV 的源码组合审查

产品提交：`4a0c4cc07`。两个镜像各 19 个变体（RoPE 2、KV 17）；只替换四个 model/role 证明值，其余角色值不变。没有修改机制、恢复数学或 Native 库。

- RoPE：绑定不同的全注意力父模块，允许只读 rotary cache 共享。实际 fused split/QK-normalization/MRope 消费私有 cos_sin 替换值，再把 Q/K 交给 Attention。旧版共享 rotary 对象的误拒仍作为历史适配器缺陷保留。
- KV：只选配置中的 full_attention 层，排除 linear_attention/GDN。两个写入入口与 FIA/PA 缓存读取关联，仍要求实际请求行、slot、分配代际和写入代际证明；fresh-prefill 直接读 K/V 不计作缓存读取。
- pre-RoPE：当前机制用 cos=1、sin=0 做私有参考运算，得到归一化后、旋转前的 K，用它确定量化尺度；实际改写的是旋转后的 K。这不是直接篡改原始 pre-RoPE 输入。旧 C15 单独取证路径有自己的固定源码身份，本次不据此声称 C15 资格已更新。
- 第 41 行：当前是 V-cache 当前行的每头末 32 列代理，仅允许真实 paged FIA 消费，随后原位恢复。不是历史 K-cache 机理的证明。

验证：干净导出目录仅覆盖本轮四个文件，完整 CPU 1072 项通过、4 项跳过、无失败；回执 `v3-qwen-attention-cpu.json` 与四个文件 SHA 一致。专项覆盖两个镜像、共享 rotary、目标遗漏/重复、错误父模块、prefix/外部 KV/sink/window/共享缓存和 Native 独立分支。

A3 回溯：110 条命名观察中，89 条已接入 v3 源码组合证明；这是回溯审查，不是前瞻准确率。新候选 NPU 验证仍待执行，未登记资格、未冻结预测、未改标签或 LATEST。
