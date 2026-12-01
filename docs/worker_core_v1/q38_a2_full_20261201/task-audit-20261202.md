# 2026-12-02 任务复核与继续执行

依据：附件 a57b8418-ceaf-43f2-be1d-963286a3094d，SHA 与 input-index.json 一致。继续在 codex/blue-q38-a2-full-20261201 工作；不合入 main，不覆盖冻结标签，不读取黄区实现。

|阶段|已有产物|还缺什么|
|---|---|---|
|P0|41 行 spec-matrix、来源 SHA、文字契约对应表、问题清单|6 项局部语义/协议决定尚未收到；没有把原文冲突推断为批准|
|P1|集成 r1/r2.1/31 与公共基线，18 和 38 的 A2 开发证据|这些结果不是最终身份回归|
|P2|registry 九命令、L0–L3、cfe、会话、兼容层及 CPU 向量|参数透传、验收会话摘要与逐机制登记摘要的文字冲突；真实 dcat 用户路径未闭环|
|P3|量化、视觉、模块输入/输出、采样、持久权重的开发证据见 checkpoint|库3、库10外部变体、库11、库32输入转换尚待语义决定；公共 Batch 与32 internal_recompute不因此关闭|
|P4|49 个命名条目的回归计划；本轮补公共调度与严格恢复审查|尚未固定最终身份；全项统一身份、正式 L3、公共/外部/持久 dcat 用户路径仍未完成|
|P5|交付规格已明确|最终ZIP、manifest、双cfe、安装检查和A3合入说明未交付，不拿开发目录充当完整v1|

## 本轮新增发现与修正

旧 product_http_probe 的关闭金丝雀只有一个完整输出观测。它可以支持旧审查器的单次恢复检查，不能独自证明本任务要求的 OFF 和 health 两次完整 hidden/logits 恢复。历史结果保留原结论，不追认成 P4。

补充 `--full-recovery-trace`，仅影响测试工具：复用已审查的 RowsExtension 只读模型/LogitsProcessor hooks；在故障前按最多6次请求找到连续两次全有限且完整输出一致的基线，在 disable/detach/移除许可后各发 OFF、health 新请求，比较每rank所有4步（B8串行金丝雀为32步）的完整张量摘要。HTTP异常也尝试移除观察hooks。机制、产品生命周期和恢复实现不改。

新审查器保留基础产品审查，额外检查 Worker 生命周期身份、不同owner、每rank八计数、两次完整恢复。`changed < applied` 仍合法；写入相同值不是失败。审查器不授予 L3，明确保留算子三层效果、最终身份和 dcat 用户路径门禁。

公共调度按部署分组：18/22共享服务；15因效果请求HTTP400独立排查；39op/39mr因前者效果请求返回NaN序列化错误改为独立服务；18两个方差变体分别运行；Batch和视觉各自独立。Native41/26fia/20共享已审查库与服务，库和构建回执以及源码均在加载模型前核对。每个独占窗口最多两个job，下一job开始前必须确认隔离进程仍存活，结束后撤销监控。

## 验证记录

- 新增针对性CPU检查16项通过。
- 固定0.26镜像中的集成CPU门禁327项，325通过、2项既有研究入口带理由跳过。原件 `experiments/q38_a2_full_20261201/cpu-1796150338391558600.json`，内含逐文件SHA。不是A2实测的替代。
- 首个公共对照窗口源码清单 `df3a3ff2722186caf1aa1ebe4cdc4f323dee3e1d064bad64594f5c8922a76379`，在补充恢复采集前启动，不能沿用为修正版验证。最终实测结果另记，不覆盖该窗口。

首窗口的18/22通过旧口径审查，但缺单独health完整观测；15两owner产品请求和关闭完成，后续效果工具的fault HTTP请求报400。旧HTTP错误未保留正文，暂不能定性。`public-contrast-review.json`明确全部不满足最终P4，原件保留。窗口在2026-12-01 18:41:20 UTC结束并解除隔离，没有外部停止记录。

修正版窗口源码清单 `1e03b2c675e867e04ba914ff8f87340af56f573236f32376e4d07da8c5e42212`：18/22共432.94秒，同组Worker各两个owner，逐rank完整OFF/health恢复已独立审查通过。18每owner/rank applied1932、changed1931、failed0；22均192、failed0。两个owner的最终top5概率均有变化，token/文本未变。见 `public18-full-proof-review.json`、`public22-full-proof-review.json`。它们仍是开发证据，不是最终冻结身份证据，也未验证dcat用户链路。

补充HTTP拒绝正文取证后针对性CPU16项通过；Native作业配置增加后的本地检查17项通过。Native只读核对结果：库SHA `d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274`，原构建回执SHA `e9b36098fe658dc2de1ef3ba3e894cbc2dcfd6845771c926ed5c8f4764f643eb`，与已审查基线相同。

## 必须保持的边界

### 继续执行补充

- 15 独立服务开发审查通过，耗时338.68秒；两个owner的token、文本和top5概率均有变化，完整OFF/health精确恢复。首窗口HTTP400未复现，没有据此声称首轮根因已修复。见`public15-full-proof-review.json`。
- 39op 主产品请求的两owner及恢复通过，随后效果工具的fault请求返回HTTP400，服务器正文为`Out of range float values are not JSON compliant: nan`。这不能填写成合法概率结果，整体保留FAILED。首轮原件位于124的`p1-1796151454011237343`与本地ignored evidence。该窗口370.09秒，2026-12-01T19:03:58.227778Z解除隔离，无外部停止记录。
- 效果工具另有清理缺口：fault/off请求异常后会disable，但跳过detach。已修正为disable成功后仍尝试detach；disable本身失败时不强制拆除。新增错误路径CPU检查，连同公共审查工具33项通过。该修正只在工具，不改变机制、产品生命周期或准入。尚需新快照的A2错误路径验证。
- 39mr 独立服务开发审查通过，耗时395.97秒，源码清单`0ce12e93e064e3f31d398d85dbaa08080ff6139acdaa94edca6312ca956d4956`。同组Worker两owner、逐rank八计数、消费者、独立完整OFF/health恢复及效果页审查通过，见`public39mr-full-proof-review.json`。本快照早于上述清理修正，不混称新修正的验证。
- 第31行原验证入口为GroupClient；新增测试侧的`quant31_options`可信配置，复用已有两个公共31路由和`QuantRowsOptions`，在attach之前明确配置并写入回执。未知选项、其它机制、活跃binding重配置均拒绝。未改产品协议或实现语义；相关CPU40项通过，产品HTTP实机待跑。

未答复的6项决定见 issues-and-plan.md，不能因为“继续任务”而默认为允许改变机制或协议。能够独立推进的准入、测试工具、实机对照、证据审查继续执行。卡2/5沿用授权的有界独占；不改变其他卡、宿主驱动或Docker入口，不删除外部实例或数据。
