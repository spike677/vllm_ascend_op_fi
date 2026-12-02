# R5 开发候选：普通宿主 C 隔离

源码 `9aaca29d183b7fdf52232d825e401dc9f126d67c`；实现清单 `2c4d0c83720e37a4cef7413f8558185289685c7eda871a12fe95edaa7ec36755`。

R4 到 R5 的680个产品文件中678个逐字节一致，只修改普通宿主 product_host.py 并新增 product_quarantine.py。机制、选点、数值参数、Worker和三份Native ELF不变。宿主新增失败状态字段、可信请求上下文和C拒绝；正常请求不新增Worker RPC，不替代自动请求发现。未绑定的控制面拒绝及enable失败回滚仍保留原契约。逐文件证明见 release-9aaca29d-byte-comparison.json。

完整固定镜像CPU655项（653通过、2个既有跳过），见 cpu-1796224927223488100.json；初次控制回滚回归失败记录保留，已修复后重测。三wheel无设备安装通过，见 install-9aaca29d-check.json，逐字节核对全部安装源码、14个持久provider独立导入。Native继续绑定A2/CANN9.1，不借其他环境资格。

制品：experiments/q38_a2_full_20261201/evidence/release-9aaca29d-r5/。本候选仍不是RF或P5；尚待文本修复窗口的持久强制A/B/C、后续B8收尾后的普通HTTP C兜底。R1运行快照不热改，已通过项不立即重跑；最终仍须RF精确等价及新进程证明。

部署必须把vLLM后端设为私有。普通请求先完成输入/范围校验，再在client.request()中提交并等待完成；readiness()映射到HTTP readiness，status与failure_audit报告失效。C之后需要重建服务，不通过反复disable或改标志重新开放。该兜底不声称未接线的18/Native20等模型hook能非致命返回；这些路径保留原异常，可能引擎退出。
