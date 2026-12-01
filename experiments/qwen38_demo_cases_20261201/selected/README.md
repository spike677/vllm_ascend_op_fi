# 异常推理最小交付清单

从 ecd51308 的已验收证据中离线筛选；不重跑、不改原件，不改变 A2 TP2 适用范围。

| 案例 | 提交的请求 | 现象 | 统计包 |
|---|---|---|---|
| C1 under4 | 仅 P1：Name a city with a river. | 首 token 起乱码；logits 有限但变化 | [h22 P1，2.71 MB](h22-P1-msprobe-mix-prefill-decode1.zip) |
| C2 39op | 仅 P1，同题 | 输出 !!!!；logits 全 NaN | [h23 P1，2.79 MB](h23-P1-msprobe-mix-prefill-decode1.zip) |
| C3 alias | 原八请求批次 | Q1–6、Q8 异常，Q7 正常 | [h26 全批，3.32 MB](../artifacts/h26-msprobe-mix-prefill-decode2.zip) |

C1/C2 不需要再交四道题。各保留 P1 的 baseline/fault、prefill/decode1、64层、双 rank；原 step 编号 0/1（baseline）、8/9（fault）不改名。每个子包均含8个 dump 窗口及相应 stack、construct、配置、源码清单和新 MANIFEST，保留成员与原包逐字节相同。P1 来自原四题执行流程，这次没有另起单题实例验证。

C3 不能删减执行批次：单独 Q8 曾给出正确答案，而原八请求批次出现异常。其统计覆盖全批，不能切成单题统计；Q7 保留为上下文，不能记为异常。推理结果展示可重点看 Q8（第2 token 开始异常）和 Q1（第27 token 开始异常），完整八题输出仍见 [h26 输出证据](../artifacts/h26-output-evidence.json)。C3 保留 baseline/fault 三步、64层、双 rank；统计归约使用只读CPU副本，透明性已通过。

“只交异常推理”指只选能展示异常的案例，不是删除 baseline。正常对照是证明变化所需的证据。

- C1：[单题输出、效果、恢复与透明性](h22-P1-evidence.json)
- C2：[单题输出、效果、恢复与透明性](h23-P1-evidence.json)
- C3：[审查](../artifacts/h26-review.json)、[逐请求张量差异](../artifacts/h26-tensor-effects.json)
- [机器可读清单](selection.json) · [SHA256](SHA256SUMS) · [完整原始交付报告](../QWEN38_THREE_FAULT_CASES.md)

最小统计交付量约 8.81 MB；原始四题包仍保留供追溯，后续转交使用上表三个包即可。完整张量仍只在本地和124，不在这些ZIP中。
