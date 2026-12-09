# V3 w01 首次失败与最小修复待批

北京时间 2026-12-09 18:41:21–18:46:11，耗时 290.163 秒。候选 b-cpu-r2-20261209 未修改。服务 health 返回 200；首次正式 list 返回 HTTP 500，双 rank 首因均为 LM_HEAD_SOURCE_CHANGED。尚未发出基线推理或 inject，R1 为 0/21；65 项差异表没有生成，不能据此声称 65 项全部不适用。

## 原因与证据

runtime.py 的逐配方目录构建在 vocabulary_zero（第 12 行）调用 lm_head_provider.audit_sources()。后者按旧环境固定校验 vocab_parallel_embedding、Ascend vocab_parallel_embedding、layers.utils 三份完整源码 SHA。它抛出的 ContextRefused 继承 RuntimeError，目录循环仅捕获 ValueError，因此异常逸出 Runtime 初始化，整个 list 失败。

这两处均是本候选未改动的历史代码，不是已证实的 V2 RunnerAdapter 功能失败。CPU 对照证明了 V1 搬迁等价及 V2 接口夹具，但没有覆盖真实 NPU Runtime 初始化中这一条仅非 CPU 才执行的源码检查；本次暴露了该覆盖缺口。

首错原件和 17 个文件的 SHA 均已核对。服务器归档：/home/dcat-q38-full-20261201/v3-20261209/w01-review-originals.zip。
归档 SHA256：ecacb2957128bd10df257d819624f9e37ef6a1b8f78d7a3c33192c6fc4393676。
完整 ATK inspect（含环境变量）仅保存在服务器私有文件中，未放入公开归档。窗口已停、隔离已撤销；两个开窗时 ATK 容器 ID 在恢复时已不存在，恢复失败照实记录，未重建，暂缓追查。

## 建议最小修复（尚未实施）

1. 仅修 runtime.py 的逐配方目录构建异常边界：将已知 ContextRefused 作为该配方的结构化拒绝，保留首个 reason；不要捕获任意 RuntimeError，不让意外程序错误变为正常目录结果。
2. 不修改 lm_head_provider.audit_sources 的 SHA 和校验，不跳过守卫。第 12 行在新镜像保持不可用并显示 LM_HEAD_SOURCE_CHANGED；只有另行完成其源码契约审查才能开放。
3. 不改原语、配方、handler、Consumption、Native、故障数学和恢复。没有开启资格迁移。
4. 补 CPU 负例：ContextRefused 只拒绝当前配方；其他 RuntimeError 仍失败；被拒配方不能 inject；其余目录和首因保留；旧环境原校验继续生效。检查其他仅在 NPU 触发的目录初始化守卫，先汇总，不顺手修改。
5. 获批后出新候选与逐文件字节差异、CPU 回执，从 V3 第 1 步新窗口重来，成功后继续原 R1 与第 3 步 61 项范围。旧候选和本次失败原件保留。

此修复超出原 runner 适配搬迁范围，遵守 V3 任务书的“新接口差异先报告”和共享路径失败不进入后续窗口要求。当前没有修改产品、没有启动下一窗。
