# 通信代表项三循环开发验证

组合：A2、Qwen3.8 W8A8、0.26/CANN 9.1、TP2，卡 2/5。仅开发验证，最终身份统一回归仍待执行。

- 机制：external.row38_entry_int8。原始窗口 p1-1796187714857425158，作业耗时 1752.34 秒。
- 三循环 owner A/B/B，在同一 Worker 组上完成；第三循环复用同一客户端和 owner。独立严格审查 PASSED，issues=[]。
- 每循环 8 题 × 16 个位置；完整 hidden/logits 指纹、实际命中位置指纹在三循环一致。每循环 33024 个实际命中位置；真实消费者、repeat、OFF/health 精确恢复通过。
- 源码清单：2bee46ebf43c211e18b6aa7cf749a3c4728aca1cd1d195c1c737961878fcef97。与 CPU 483 项（481 通过、2 跳过）共有 667 文件逐字节一致。后续新工具不能追溯算入这次实测。
- 隔离时间：2026-12-02 13:01:55 至 13:31:19（北京时间）。仅停止独占卡 2/5 的四个外部实例，名称、镜像、时间及 ID 见 communication38-three-cycle-checkpoint.json；未改派发器配置，窗口结束停止监控，实例保留。
- 原件保留在 evidence/comm38（不提交大型原始文件），sources.json 逐件记录 SHA；Git 中保存 effect-comm38-strict-review.json 与检查点。缺 rank 负例仍需在最终身份范围单独复核，不能由三循环证据替代。

当前后续：已启动 p1-1796189645147731911，先跑 Native 41/26fia，再跑共享实际服务的 18/22/持久 21 三循环。其快照为 9f77d1b801da3eb0dd449d978bfd4537aa9262e8b1bdc5616ff46f84c501452f；结果未到，不登记通过。

新增的 LM-head、KV、Native 通信等 EFFECT-RAW 桥接仅属待实机验证工具。共享 profile 引导只初始化一次，拒绝带租约、binding、观察包装的切换，不替换运行中的 Runtime。尚未实现完整 49 项统一服务执行，未冻结、未交付 P5。第 3 行仍按原顺序留在冻结前最后一项机制变更；第 29 行仍在 P5 后。

28.query_partition 的显示名与现有 external 路由不一致，已提出仅增加显式映射的方案；未获答复前保持阻塞，不猜测放行。
