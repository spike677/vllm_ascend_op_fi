# 映射勘误

|库行|本轮结论|截图与报告|
|---|---|---|
|6|当前实现按 4096 阈值截断 RoPE 位置；旧 22.wrong_row 摘要过时|采用当前实现说明，旧原文保留|
|7|主变体为 external.mlp_output_rows；投影输入增益为第二变体|主变体重新实跑，既有增益效果单独保留|
|28|denominator_replay 未实现|移出覆盖数和截图计划；query32 仅计第 35 行|
|39|39.matmul_range 拒绝非有限结果|现象代理：数值偏差，不产生 NaN/Inf|
|41|已找到采用 41.tail_column 的后续决定；未找到更早的库原始条目|按尾列扰动说明，原文核对保持待补|

## 第 41 行核查

`v1-ledger-scope-D032.json` 的 `qualification_boundary` 写明“负责人本轮明确映射41.tail_column；旧台账41→20作废”。同一记录的 `original` 仍保留旧的 20.buffer_substitute 摘要。

本地存档 `D:/CodexArchives/20261201/fault-library-record-6f7f5108/故障库逐行说明_原文.txt` 第 41 行也是这份摘要，且注明根因、定位和修复原文缺失。因此可以确认后续映射决定，不能据此认定原故障库文字已核实。源码/台账位置及 SHA 见 ledger-errata.json。

## 统计

41 行计划中有 30 行指定主变体，去重后 29 个主变体；49 项说明仍保留。第 28 行不计覆盖。逐项状态及汇总见 typical-rows.json 和 coverage-counts.json。

## 显示分类

原机理复现：在真实位置复现对应的计算或写入机理。机理模拟：在真实位置施加构造性变换。现象代理：复现目标现象。49 项归类见 descriptions.md，内部 coverage.type 保留在 JSON。

## 报告口径

NLL 基线/故障值取同前缀 teacher-forcing 的参考位置均值，PPL 为其指数；变化列分别为差值和比值。与原摘要逐项校验，缺值显示“—”。非有限值按各 rank 的 logits 原件计数。SHA、位置及详细边界留在 JSON。
