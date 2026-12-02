# 首个冻结 profile：B8

组合：A2 / Qwen3.8 W8A8 / 0.26 / TP2，卡 2、5。产品身份 `57943a09c8773838b1e39b34f2e13cc32ece371229b3c6e03972d77d11ce43fd`；窗口 `p1-1796197861474798971`；源码清单 `bf0c6d3ff8075d51cbfecba04c9d1b9c3469ff94fe01653a09aac8f3d77cc744`。

## 结果与退出码缺陷

最终 `effect_batch.json` 独立审查 PASSED，issues 为空；原件 SHA256 `82836ac9e4661188fccdd970b8a032c29c763070d09aec2dae5d50c166965f7a`。两个 owner，第二个 owner 重开，三个循环完整 hidden、logits、命中指纹精确相同，每循环 1824 个双 rank 命中位置。服务开始只采一次 baseline/repeat1/repeat2，服务结束收尾基线通过；两个 rank 各释放 15,892,480 字节 CPU 参考缓存，余额均为 0。

原进程 exit 2，不能改写成 exit 0。原因是采集器末尾仅接受旧 `HTTP_PRODUCT*` 状态，漏掉已经完成的新状态 `HTTP_FROZEN_BATCH_THREE_CYCLES_COMPLETE`。这是窗口工具退出映射缺陷，未改变故障机制或审查门禁。已补显式完成状态和不完整状态拒绝的 CPU 回归（10/10），B8 profile 仍安排重跑确认工具修复；本窗口不单独授予最终资格。

全量拉回保留了 `effect_batch.pending.json`，它是收尾之前的中间原件，审查返回 `SERVICE_BASELINE_HASHED_ORIGINAL_REQUIRED`。不得将它冒充最终结果，也不删除。只针对最终 `effect_batch.json` 的独立审查为 `frozen-batch-bf0c-final-review.json`；完整原件映射在 `evidence/frozen-batch-bf0c/sources.json`。公共审查工具中的历史 development scope 标签不授予最终登记资格；最终身份、跨进程、安装和总门禁仍须另行闭合。

## 首个 profile 墙钟与估算

实际作业墙钟 662.814 秒，约 11.05 分钟（包括启动与收尾，不是纯 NPU kernel 时间）。按每项均耗时相同作粗略线性外推，49 项约 9.02 小时；这不是承诺或上界：文本/视觉共享服务会摊薄启动开销，8K、持久区及不同方法耗时不同，跨进程代表项和失败重跑另计。后续以各实际窗口结果修正，不添加计时或专用测量窗口。

## 隔离与衔接

隔离 UTC 07:51:02.255419 开始，08:02:20.069200 结束（北京时间 15:51:02 至 16:02:20）。停止仅映射卡 2/5 的外部容器，完整名称、镜像和返回值保存在原 `isolation.jsonl`；不删除容器、数据或队列，不改变派发器配置。结束后监控已撤销。

下一独立 `full_rope8k` 已先于原件回收启动：`p1-1796198604789133934`，源码清单 `08b1ecd4eac115d48e0d0432706300418dce2e98815aa6c5a3381abc0c67885a`，产品身份相同。此次后续窗口没有运行中的代码替换。
