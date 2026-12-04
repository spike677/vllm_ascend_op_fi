# r2 合入与旧测试表的对应

截图在测试验收环境完成，现场保留自己的 dcat ELF。不要把 r1 的 `kit_extension.py`、`kit_service.py` 或旧 `start_service.sh` 当作 r2 的产品入口。r2 使用安装 wheel 内的固定 `DemonCATWorkerExtension`，完整 vLLM 命令和可信初始化见 `startup-and-operation.md`、`manual/`。本次交接不要求现场为截图重新开发工具。

从本版 `host_setup.sh` 重新开始，先校验发行索引、备份旧 CFE、处理已知的 r1 自有同名追加段，再执行检查与追加。旧文件中无关的重复 section/mechanism 只警告、不删除；新增同名冲突或目标歧义仍拒绝。模拟器的实测不能代替现场 ELF，合入重点核对 T1、T2。

| 原步骤 | r2 对应与边界 |
|---|---|
| T0 | 保留实际设备、镜像、软件、量化制品 SHA 原文；与测试环境不同不伪造相同身份。 |
| T1 | 服务已就绪后，不 source 逐行环境文件，直接按名 show，应返回 0；未知机制仍为 4，额外参数仍为 2。若根本没有可信服务索引，则明确 `SERVICE_INDEX_FILE_MISSING`、exit 5，不能沿用旧静态目录的成功返回作为已接入证明。 |
| T2 | 在旧 CFE 含重复项时，现场 ELF 的 list/按名 show 必须正常；当前 profile 可用性以实际 capabilities 为准。索引的 mechanism→socket 只负责寻址，不授予登记资格。 |
| T3/T4/T5 | 对应第 18、14、7 行；流程见逐行命令。效果原四题不变，报告增加七项终端摘要；现场数值不要求等于测试环境。 |
| T6 | 重复操作、未知机制、额外参数及不适用项按实际结构化拒绝记录；不因 CFE 重复警告放宽目标校验。 |
| T7 | 普通机制保留有界 query 和独立 clean；持久类 Worker→Host 快照增长边界没有在 r2 被改成分页或固定内存。 |
| T8 | 测量依旧与生命周期独立：baseline → inject → measure → clean → report。完整 Worker logits 中非有限值保留，API 不再请求无用的 logprobs，NLL/PPL 无法定义时显示 N/A 并保留 JSON null。 |
| T9 | 按五种 profile 分组；文本服务不能替代真实视觉、B8、8K 或通信实例。三项特殊 profile 无 NLL/PPL 测量。 |
| T10 | 本版不宣称 TP4 适用；原 TP2 门禁保持，B.2 未发布。只读探查按实际拒绝记录，不注入。 |

现场自行合入、测试和记录自己的部署结论；测试验收环境的 A2 原件不自动成为 A3 的登记证明。本版没有启动新的截图服务；最终冻结后由负责人确认启动时间。


负责人最新口径：截图只用 manual/ 中标准 JSON curl；不要调用仍使用 text/plain 的自动演练 demo.sh 作为截图流程。详见 r2-use-constraints.md、r2-report-boundaries.md。产品代码及已运行原件保持不变。
