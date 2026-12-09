# A 类目录隔离完成情况

依据负责人附件 `6f37888c-90f7-4f8f-a43d-a07b81452680` 的批量授权实施。B 类源码契约仍待审批，尚未生成后继候选。

- 产品改动 4 个现有文件，新增 `discovery.py`；核对范围内另 411 个产品文件逐字节未变。详细函数级对比见 [字节核对](v3-source-review-20261209/a-byte-review.json)。
- Runtime 的逐配方初始化与只读环境评估捕获普通 `Exception`，保留类型、消息、traceback；失败项 unavailable，移除缓存目标。
- 可选 GDN 只读探针失败仅下传给依赖它的配方；实际安装、共享身份、控制边界保持严格。`KeyboardInterrupt/SystemExit` 等进程中断不吞掉。
- bootstrap 逐配方状态计算/条目构造隔离失败；绑定存储保留首次失败并拒绝该项，避免只有一方失败而另一方开始写入。
- list/show 同时展示 provider 与 foundation 原因；完整 traceback 留在 JSON。inspect 读取公共契约目录，避免 show 又回到旧 provider-only 结果。
- inject、clean、恢复、audit 的函数 AST 未变；handler、Consumption、Native、故障数学没有修改。

## 检查结果

[完整 CPU 回执](v3-source-review-20261209/a-cpu.json)：741 项中 **737 通过、4 跳过、0 失败、0 错误**，耗时约 16.1 秒。4 项依赖镜像服务端环境，待 B 批批准后与最终候选一起在两镜像补跑；不把旧 r3 的结果算成本次已跑。工具测试另 4/4 通过。

新测试包括 ContextRefused、ModuleNotFoundError、RuntimeError、OSError、TypeError；描述/环境读取异常；首次错误保留；完整 65 名目录；单 rank 失败时双 rank 在写入前拒绝；其他项继续正常循环；共享身份/audit 异常继续传播。CPU 模拟不代表 A2 实测。

开发过程中两次测试失败均保留原件和 SHA：一处旧测试假设拒绝条目也必有 cache_key；一处新增夹具本身没有独立可用项。调整测试为新的 unavailable 契约和同夹具基线对照，未放宽产品拒绝条件。见 [开发回执清单](v3-source-review-20261209/a-development-runs.json)。

## 源码契约审批

[五组审查与待批实施范围](v3-r1-source-contract-review-20261209.md)。需要一次批准五组契约及 GDN 的必要签名/证据身份接线；原语、数值、真实消费判据、恢复不改。批准后出合并候选、两镜像检查及 R1 离线目录，再开 V3。当前窗口关闭，可开启数 0/65；没有触碰 ATK、标签、LATEST 或 L3。
