# 冻结 B8 profile 复测通过

A2 / Qwen3.8 W8A8 / 0.26 / CANN 9.1 / TP2，卡 2、5。窗口 `p1-1796199031479807963`，exit 0，墙钟 671.532 秒。原件独立审查 `frozen-batch-7e9e-review.json` 为 PASSED、issues 为空。

- 冻结产品：`57943a09c8773838b1e39b34f2e13cc32ece371229b3c6e03972d77d11ce43fd`
- 窗口源码：`7e9e6f0ec6d3f05ddb4b083bbd084d1474b65c67e09c100681755cbff1e28b3c`
- 工具清单：`3b138b797f51ba19dfe1a58dc73fe7c58c3345bc9d04cc3ff88da553ea07fd48`
- 最终 effect_batch 原件：`06ae781601b2e555d606b8b2348980693ded65d0ff31439745b4a60142c74346`
- 服务基线原件：`5350af1820aecf81e596e6d1e9f64832d9691d58542f630da4d45a29bf82ec76`
- 服务收尾原件：`95242755a5341f1471de203b3dfceba990e222abee2bbe88865487a7bc99e063`

同组 Worker 三循环 A/B/B：第一 owner `worker-group-46e0c131d8cb4b08ab08874e9e4105c7`，后两循环复用 `worker-group-b110d19bc6554fc6830aab6458549a8f`。完整 hidden 指纹 `190af573…3f8d`、logits 指纹 `6f5b0e57…61a9` 和实际命中指纹三循环精确一致；每循环自由生成部分有 1824 个双 rank 命中位置。

| 循环 | rank | observed | eligible / attempted / applied / consumed / restored | changed | failed |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 5472 | 1824 | 1820 | 0 |
| 0 | 1 | 5472 | 1824 | 1816 | 0 |
| 1、2（各自） | 0 | 1520 | 912 | 910 | 0 |
| 1、2（各自） | 1 | 1520 | 912 | 908 | 0 |

首循环含 fault_tf，后两循环不重复它，因此完整覆盖计数不同；自由生成故障阶段的命中指纹仍完全相同。changed 小于 applied 表示部分重算结果恰等于原值，不算失败。真实 QMM 消费、每循环 OFF/health 完整恢复、服务收尾基线及 CPU 参考缓存清零均通过。B1 不注入负例和非串行金丝雀负例保留在服务原件。

隔离 UTC 08:10:32.251653 至 08:21:58.185690（北京时间 16:10:32 至 16:21:58），本轮没有外部停止事件，结束后已撤销监控；未修改派发器配置。首次冻结 B8 原 exit 2 保持历史，退出映射修复已由本轮 exit 0 实机验证。

最终 49 项目前有 1 项完成本进程三循环；跨进程代表项、最终 dcat/L3/CFE/P5 仍待闭合，不授予 FORMAL_PASS。后续已启动 `p1-1796199770823500353`：修复后的 8K profile 成功后串行运行 36 项文本 profile，失败则停止本窗口并恢复。
