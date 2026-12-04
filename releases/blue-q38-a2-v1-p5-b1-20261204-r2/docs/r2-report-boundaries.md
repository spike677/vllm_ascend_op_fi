# r2 报告补充：推理入口、代理口径及 2.2 已知问题

## 推理入口

请求经测试宿主持锁转发，一次只处理一个。只接受 temperature/seed/max_tokens/logprobs，HTTP max_tokens 范围 1–64，默认 temperature=0、seed=42；max_tokens≤4 时保留 ignore_eos=True 和 min_tokens=4。视觉请求固定附带经过 SHA 核对的一张图片。B8 是一次请求带八个 prompt，不是独立客户端并发。截图命令使用标准 JSON，现有 text/plain 自动演练原件不改写。

## 代理与原机理

| 库行 | 用例名称与展示口径 | 证明边界 |
|---|---|---|
| 7 | MLP 贡献变化（现象代理） | dense Qwen 的 MLP 路径代理贡献损失；不复现 MoE 路由、容量溢出或 combine。 |
| 23 | 输出 +Inf（现象代理）；非有限值与回答变化 | 39.output_proxy 主动写 +Inf，不是自然累加溢出；NLL/PPL 不可定义，不把 null 改成默认值。当前新包手动测试未完成。 |
| 28、35 | query 分块（现象代理） | 使用同一变体及同组证据；不能写成原 tiling 机理复现。 |
| 30 | RMSNorm 方差变化（现象代理） | 仅为命名方差效果代理，不能写成原始故障条件复现。 |
| 39 | 数值偏差 | 当前局部列有限值重算并拒绝非有限结果；不能写成溢出导致 NaN/Inf。 |

## 2.2 已知问题与后续验证

1. 注入时已观察到约 0.3–0.4 token/秒，属于工具开销；不同机制和请求不保证相同速度，不作为故障效果或门禁。v1.1 单列性能测量与优化，保留消费者及恢复检查。
2. 长输入/分段 prefill：夜间普通路径与通信出现 PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，EngineCore 退出，恢复未证明。第四窗口归档 SHA `d4f7238781897e7c1d2e3279f74aaf6c0a000fafc8bad6a228bf9a87f4bd92ae`；通信第22窗口 SHA `70a5d3e7b72b85a6909a95fe06d5abe84577c277896fc0b0325da69666855d38`。原日志、审查副本及 SHA 在 boundary-evidence/index.json。属于历史扩大范围观察，不计入 r2 新资格。
3. 持久类快照增长：历史 row14 256-token 场景每 rank 8079642 / 8078948 字节，recommended_additional_requests_before_clean=0；当时 clean、恢复通过。宿主回包有界与 Worker→Host 快照增长是两个边界。及时 clean，不宣称内存固定；分页和容量管理放 v1.1。
4. 一次完整 dcat "list fault" 曾超过 60 秒；这是查询开销，不是故障效果。v1.1 单列测量与优化。
5. max_tokens=1–3 时仍带 min_tokens=4，可能被底层拒绝；此为源码确认的冲突，具体退出表现本轮未增测。r2 只写明建议4–64及机制范围，不改行为。
6. B8 曾因只传一条金丝雀在两个 rank attach 时 exit4。仅修改 serving_start.py 与 qwen38/bootstrap.py，传完整真实 token 组并串行 B1 金丝雀；业务八题仍一次提交，Worker 门禁不变。修复后正式 dcat 入口 B8 已通过；7/14/18/40、视觉九项及8K/通信均按新 wheel 身份复测，最终结果以发行回执为准。
7. 绕过宿主向普通机制发送两个并发请求，可能触发 Worker require 导致请求失败或引擎退出（源码推断，待专门实测）。截图全部完成后在独立实例测，不在截图服务测试；失败按真实恢复证据处理，不能先标记可软跳过。
