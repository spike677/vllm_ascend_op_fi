# v1 续跑命令索引

本页是 `v1-effective-task.md` 的操作索引，不修改规则或授予资格。所有命令从本工作树根目录执行；本地 Python 使用 `..\..\.codex-tmp\unified-env\Scripts\python.exe -X utf8`。先查实际状态，不仅看本页。

## 当前窗口

R1：`/home/dcat-q38-full-20261201/p1-1796218137484134859`。只读检查：

```powershell
& ..\..\.codex-tmp\unified-env\Scripts\python.exe -X utf8 experiments/q38_a2_full_20261201/inspect_run.py /home/dcat-q38-full-20261201/p1-1796218137484134859
```

同时检查本任务容器、控制器及 `isolation.jsonl`。没有 `summary.json`、job `exit.json` 和隔离 end 时，不启动另一个窗口。若异常退出，按任务说明保留原件、撤销本任务隔离并处理残留；不能因此重置已经独立收尾的项。

前十项原件文件名、字节数、SHA 和远端 evidence 目录见 `experiments/q38_a2_full_20261201/R1-ten-collection-index.json`；它只索引已收集原件，不代表 RF 或 P5。后续项以 p4 计划中的最新审查引用为准。不要覆盖历史原件；检查点改写了聚合回执时另建收集目录。

## 原窗口结束后的文本修复

先用 `capture_release_environment.py` 写入新的目录，核对卡2/5、驱动/固件、镜像、CANN、模型制品。将本窗口所有实际失败/未完成项合并为 `--run-only`，排除已收尾项。当前已知待修复是 row24；alias需按D044做一次不改机制的三循环确认；最终列表必须从收尾报告读取，不能固定为一项。

```powershell
& ..\..\.codex-tmp\unified-env\Scripts\python.exe -X utf8 experiments/q38_a2_full_20261201/start_p1.py --cases full_text --run-only external.row24_exponential_noise 15.alias_detach --forced-recovery-before both_persistent --implementation experiments/q38_a2_full_20261201/release-9aaca29d-provenance.json --native-directory experiments/q38_a2_full_20261201/evidence/native-freeze-1796197060600190400
```

R5 是当前已完成 CPU/安装/Native 检查的候选，尚非 RF。若运行前已出现更新候选，使用计划 `next_window_candidate`，不机械照抄本页。强制 row2 B、row14 A/B 与后继原计划三循环同 Worker，最后服务收尾之后再做 C；不能为此另起独立强制失败窗口，也不能用后来的另一个成功项替代紧接项。

## 后续与最终收尾

顺序为文本修复完成 → B8 → 8K → 视觉9 → tokens16两项，各 profile 后只补失败项。B8 包含独立缺许可、非串行金丝雀和 B1 不注入负例；服务收尾后做普通宿主 C 的真实 HTTP 隔离检查。所有强制失败结果均需实际审查，不能由 CPU 代替。

RF 候选形成后使用其 provenance；安装 wheel 的用户路径窗口额外指定 `--installed-candidate` 和 `--dcat-smoke`，只允许现有 text/B8 配置。安装检查必须确认宿主和逐 rank Worker 实际导入安装目录，不能用源码导入冒充 wheel 冒烟。

旧发布通过项用 RF 新进程逐项一循环，经 `final_release_bundle.py` 重新执行完整原件门禁；RF通过项的代表复用还需同故障类、同部署事实及精确部署 SHA。先试点持久项与18等临时站点项。最终由 `dcatpfi_tools.records.generate` 执行 L3 门禁并导出两份 cfe，未通过链的项不能写 FORMAL_PASS。49项最终状态、41行组合台账、实际目标 census、效果表、dcat原件、RF门禁和P5推送都完成后才结束。
