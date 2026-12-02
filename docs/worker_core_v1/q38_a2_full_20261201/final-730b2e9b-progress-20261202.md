# 新冻结身份回归进度（2026-12-02）

组合：A2 / Qwen3.8 W8A8 / 0.26 / CANN 9.1 / TP2，卡 2、5。
产品身份：`730b2e9b5c341c41f56f0873cc924a7d4ada94be4071c24bec6b3b58b0352c9d`。
本窗口源码清单：`6fcaa72a82ae9cad3095f06316d61427582fb5993dd345899c3dfbd972cded1e`。

| Profile | 新身份本进程结果 | 窗口总耗时（含服务启动） | 审查 |
|---|---|---:|---|
| B8 | 三循环及服务收尾通过 | 653.833 秒 | final-batch-6fca-review.json |
| 8K | 三循环及服务收尾通过 | 575.528 秒 | final-rope8k-6fca-review.json |
| 文本 36 项 | LM-head 消费证明失败；35 项补跑已按负责人要求停止、作废 | 首窗口 1277.492 秒，失败 | text-6fca-failure-20261202.md |
| 视觉 9 项 | 待运行 | — | — |
| 通信 2 项 / 16 token | 待运行 | — | — |

两项已完成的三循环均为 owner A、owner B、同一 owner B 重开。六份标量原件的 implementation_sha256 全部等于上述新冻结身份；独立审查均为 PASSED，无 issues。完整 hidden/logits、命中位置和 OFF/health 恢复由原件审查；服务基线、收尾原件均保留。

`final-6fca-controls-review.json`：B8 单请求负例、非串行金丝雀负例通过；后者 exit 4，健康检查 200，两 rank 资源清零。8K 短请求、缺许可、未登记阈值负例通过。8K 使用 Worker reference forced decode，不请求 API prompt_logprobs，不更改部署参数。

原始审查器输出保留其历史 scope 标签，不改写原件。本记录仅确认新冻结身份的本进程审查，**不授予资格**；跨进程、L3、登记和 P5 尚待完成。旧身份 B8/8K 结果不计入本轮。

49 项入口普查已全部通过，见 `all49-entry-census-20261202.md`；本轮最终回归当前完成 2/49 项本进程审查。文本前 5 项完成后再按实际耗时估算，不以 B8 耗时外推。

更新：文本失败窗口的前四项缺少服务收尾，均不计入最终通过数。窗口 p1-1796212129382567119 已停止，isolation_removed=true。因 14 项执行代码不在冻结产品内，旧身份下 B8/8K 仅保留为开发证据；49 项均须在修正冻结范围后重跑。
