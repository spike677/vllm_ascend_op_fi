# Qwen3.8 三个推理异常案例

主报告：[QWEN38_THREE_FAULT_CASES.md](QWEN38_THREE_FAULT_CASES.md)。

本轮按 2026-12-01 新口径：msprobe statistics + mix，全模型、rank 0/1；C1/C2 采 prefill、decode1，C3 采 prefill、decode1、decode2，并要求覆盖第 8 题的首次异常 token。产品 under4/39op 保持 4 token；alias 使用 g22 的研究 ND 语义，按追加授权保留原 8 请求批次、512 token，重点分析第 1、8 题。单题 h24 与旧门槛拒绝的 h25 原件不改写。只验证 A2 BLUE_COMBINATION，不代表 A3。

- [采集计划与接线修正](capture_plan_mix_20261201.md)
- [逐案例交付记录](mix-delivery.json)
- [尝试与失败记录](mix-attempts.json)
- [卡位独占和释放记录](mix-isolation.json)
- [433 个产品文件逐字节对照](mix-product-byte-comparison.json)
- [L1 对照重打包来源](l1-controls.json)
- [原件存储位置、大小、SHA](raw-storage.json)
- [公开文件 SHA256SUMS](SHA256SUMS)

`evidence/` 被 Git 忽略。几十 MB 的 report.json、source.tar.gz 与失败采集原件留在本地及 124，不上传。公开 ZIP 只含 baseline/fault 的 statistics、stack、construct、配置和源码 manifest；off/health 只验证恢复。完整张量不进入 Git。旧 h1–h14/g 系列原件不改写。复现需要原件参考与固定软件栈，命令详见主报告。

历史 `g22_source/` 副本按目录级 `.gitattributes` 保持原始字节（含原有 CRLF），并保留原 MANIFEST；新生成文档和脚本使用 LF。
