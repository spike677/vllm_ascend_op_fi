# Native 补项和共享 Worker 三循环

组合：A2 / Qwen3.8-27B W8A8 / vLLM 0.26 / CANN 9.1 / TP2 / 卡 2、5。仅为开发验证，最终身份回归仍待完成。

源码清单：9f77d1b801da3eb0dd449d978bfd4537aa9262e8b1bdc5616ff46f84c501452f。对应 CPU 499 项，497 通过、2 跳过；CPU 与 NPU 共用 673 个文件逐字节一致。当前开发线的新 k=3 和 query28 改动不算在这个旧快照的实测结果中。

- Native 41、26fia：同一 Worker 组，分别 owner A/B/B 三循环，合计 876.775 秒。41 每 rank 每循环 eligible/applied/consumed/restored=768、failed=0；26fia 为 1152、failed=0。未符合 41 decode 条件的观察调用没有伪装成命中。
- 共享服务 18.api_half、22.wrong_row、external.row21_param_perturb：只启动一次模型服务，三个机制之间真实 Worker 身份完全相同。每项三循环，合计 1202.503 秒；每项缺许可负例 exit 4，机制切换前后资源审计通过。持久区仍复用原 Runtime 和本轮获批的两行宿主修复。
- 五项原始回执全部下载后，独立 review_files 均为 PASSED，issues 为空。每项完整 hidden/logits、命中位置和三循环恢复经过复核，没有用运行时 PASSED 标签替代原件。

证据索引：experiments/q38_a2_full_20261201/native-shared-three-cycle-checkpoint.json；两份 strict-review.json 及 sources.json 中记录原件 SHA。原件保存在该目录的 ignored evidence/native4126 与 evidence/shared182221。

隔离：北京时间 2026-12-02 13:34:05 开始，14:08:57 结束。只停止实际映射卡 2 的三项重派实例（ptq op14-op6、multinomialtensor、ATK l1loss），完整名称、镜像、容器 ID 和 UTC 时间见检查点。未删除容器和数据；派发配置从未修改，结束后停止监控并确认 isolation_removed=true。

后续有界窗口已开启 B8 与固定 k=3 的顺序验证，不把本结果登记为最终资格。
