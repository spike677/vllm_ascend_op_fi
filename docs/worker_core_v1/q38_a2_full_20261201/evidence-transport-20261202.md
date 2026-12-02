# 原件传输与可移植审查视图

不同服务的原件都引用容器内 `/evidence/service-baseline.json`，但这些基线的 Worker 身份、请求及 SHA 不同。最终包不能让它们共用一个同名文件。

`portable_effect_refs.py` 只用于离线归档：原件逐字节复制到 `originals/<原SHA>.json`，另生成 `views/<视图SHA>.json`。视图仅重定位清单中已核对 SHA 的 path/SHA 引用；没有展开基线，没有改测量值、计数、身份、状态或任何结论。原件 SHA 与视图 SHA 分开登记，视图不称为原始回执。

每个 transport 清单记录逐字段 JSON pointer、变换前后的 path/SHA。独立 verify 将这些替换反向恢复，要求整个 JSON 与原件相同；无引用变更的基线/收尾文件必须字节完全相同。原件传输 SHA 错误、引用缺件、引用链不符、改写数值都拒绝。此工具不授予资格，也不修改冻结产品或安装包内审查器。

针对性 CPU 三项通过：两个服务同名文件不串用；原件篡改拒绝；重新计算视图及清单 SHA 后的数值篡改仍拒绝。另以新冻结身份 B8、8K 的真实原件生成传输视图，使用现有完整审查器重审均通过，指纹与原件审查一致；见 portable-final-6fca-review.json。跨进程结果尚未生成，不能据此宣称 L3 已通过。
