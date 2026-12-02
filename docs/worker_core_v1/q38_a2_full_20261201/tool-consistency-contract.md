> 2026-12-02 晚更新：跨进程为全部49项逐项1循环，不再采用类别代表项；发布 SHA 是追溯身份，后续等价复核按 v1-evening-task-20261202.md 执行。下文旧冻结/代表项规则被此更新替代。

# v1 工具一致性契约（开发中）

依据 consistency-contract-20261202.txt，原文 SHA256 为 4f717378ed5ce8e3ca3f6008dfa747814f839d7f754e75198a12979aa1e721e9。默认仅修改采集/审查工具、测试、元数据和文档；负责人随后明确批准一项例外：product_host.py 在完整恢复、解绑及 Worker 身份未变后重开同 owner。机制、Worker Runtime 和旧站点不改。第 29 行在当前部分闭环后另行实现。

## 验收要求

同一 Worker 组执行三个循环：owner A、owner B、owner B 关闭后重新开启。第三次复用同一客户端，不通过改写私有状态或更换 owner 隐藏重开失败。每次关闭分别证明区域恢复、资源归零、OFF/health 完整 hidden/logits 恢复。

每个循环在开启期间发送同一组 8 个固定问题，每个生成 4 token。完整 logits、每次前向完整 hidden 和实际站点的层/调用序号/请求位置/rank 分别计算指纹。不得由计数推断命中位置。缺 rank、缺位置或未证明的事件边界均不能通过。适配器尚未支持的站点会明确返回 SITE_EVENT_BOUNDARY_NOT_ADAPTED。

确定性路径和 B8 均要求逐位相同。按最新任务，B8 沿用已验证的 baseline/两次 repeat 逐位一致对照；不同指纹视为问题定位，不引入底噪豁免，也不再另测底噪。无效果请求必须附具体原因和证据 SHA。E0 仍不可 FORMAL_PASS。

跨进程复现按 p4-regression-plan.json 的 cross_process_representatives 执行：每个 class_id 一个代表，相同 profile 共用一个新服务依次验证；Worker 的 process_start_identity 必须与首轮不同（不能只比较容器内 PID），源码和部署身份必须相同。计划不是实测证据。

## 命令语义与触发条件

registry enable / dcat inject 重复开启同一机制或开启另一机制均应 exit 4，代码 PRODUCT_SESSION_ALREADY_ACTIVE，原会话不变。registry disable / dcat clean 重复关闭应 exit 4，代码 PRODUCT_SESSION_NOT_ACTIVE。宿主底层函数的其它返回方式不能代替这两个用户入口的结果。

show 的 trigger 字段逐机制记录触发条件，精确范围仍以当前 L3 为准。Batch 验收用 B8，并核对实际 decode 批次；单请求不注入。视觉须真实图片。第 6 行须已审查 8K 档且实际 position ≥4096（零基位置），第 28 行须 fresh prefill，第 24 行须实际非贪心采样。无合格调用不制造调用，也不标成通过。

EFFECT-RAW 的 request_timings 记录各阶段单请求 wall time（包含排队）；不设耗时门槛。API prompt_logprobs 是 prefill 的参考续写评分，Worker reference-forced decode 是另一执行路径，两者分栏，不能要求或宣称天然相等。

## 实现与证据状态

- CPU 首轮 447 项：445 通过、2 项既有跳过。后续增加逐 rank/位置完整性及两机制 CLI 互斥检查，相关 20 项 CPU 通过；最终全量待最后修改完成后重跑。
- 清单 437cd49e… 的 18/22 两 owner、完整恢复和真实 dcat 基础路径开发审查通过。它只有旧的两循环与 4 题，不能充当新契约证据。
- 同清单 B8 无注入 API 检查通过：8 请求，每 rank 32 位置，参考 token 身份一致；API prefill 与 decode 的最大 NLL 差为 0.13548307047560826，按独立路径记录。见 effect-b8-api-review.json。
- 清单 32fc48a05e2cb362ee6b06493d12841a45b77555f266a7fdb6dccc37cd8d2eec 因下述 fault prompt_logprobs 限制失败，不授予资格。
- 视觉、非有限、Native、持久区和通信等 harness 尚需逐一接入并核验，不能因为通用采集器已写就声称全覆盖。

当前不冻结、不生成 FORMAL_PASS，不发布 P5；跨进程复现和最终身份统一回归仍未完成。

## 本轮已核实的问题

1. 命中增量读取器在阶段切换时必须从当前事件列表末尾开始。不能把前一阶段的请求 ID 关联到下一阶段。已加 CPU 反例；关联失败记为观测证据失败，不能让只读采集错误击穿推理服务。
2. 当前 product_request.py（SHA 83b06c3809ac9312796c60aedbbe082c21b7de7e61758bb87eea82b58322b805）在 18 开启时不支持 prompt_logprobs 引发的第二次 compute_logits。A2 实测错误为 PRODUCT_NORM_FINAL_LOGITS_CONSUMER_PENDING；原件及源码身份见 norm-prompt-score-limitation-review.json。工具对该精确版本将 fault API 评分记为不可用，保留 baseline API 和真实 reference-forced decode 评分，不修改产品守卫。三个 norm 变体共享同一显式分支，其中 api_half 为实测证据，另两项是源码适用性判断，尚待各自实测。
3. 首轮窗口耗时 451.22 秒，2026-12-02 02:54:28 UTC 结束且解除隔离。第二个窗口在确认上项后主动取消，51.08 秒、exit 137；这是本任务执行 docker stop 的结果，不是外部抢占或 OOM。停止的外部容器和恢复时间见 consistency-cancelled-run-summary.json。
4. 快照 31cb8cdd567710f8c55e66a91e784e0a68112ff543193c8f1fd302dca1b35fcc 前两循环完整指纹一致，第三循环同 owner 重开在两 rank 均报 NEW_CLIENT_REQUIRED_AFTER_PREPARE_ATTEMPT。负责人批准最小宿主修复；依据、影响和回归见 owner-reopen-analysis.md。首轮已经通过的 11 条真实 CLI 命令单独保留，不将失败整轮标为通过。

授权宿主修复之前，457 个机制/Host/Worker 文件与 c6d7f450 逐字节一致，历史证明见 consistency-runtime-byte-comparison.json。修复后有且仅有 product_host.py 改变，其余 456 个文件逐字节一致，当前证明见 consistency-host-exception-byte-comparison.json。

最终工具快照完整 CPU：451 项、449 通过、2 项既有跳过，记录 cpu-1796180283137221700.json。之后仅更正元数据第6行 position 的零基边界说明（≥4096），没有修改可执行 Python。

## FORMAL_PASS 原件门禁

安装包内 dcatpfi_tools.consistency_gate 在生成正式 L3 时强制读取 consistency 引用（path/SHA）。其原件 schema 为 dcat.tool_consistency.bundle.v1，包含机制/class_id/实现/部署身份、cycles 三个 EFFECT-RAW 引用、product_effect_raw 原始三循环控制回执，以及 cross_process 两个代表项原件引用。第三循环 cycle_index 必须为 2，禁止拿第二循环文件充数。它重新计算完整指纹和命中关系，核对各循环的 rank/owner、覆盖与三项恢复。跨进程代表项必须同故障类、同冻结身份和部署。

进程身份使用 Worker 已有 process_start_identity（boot ID、PID、进程启动 ticks）及 worker_start_identity；容器复用 PID 不等于进程相同，单有不同 PID 也不足以替代启动身份。所有这些检查属于工具登记审查，不更改产品 Host/Worker。

如果某请求无效果，说明必须带 evidence_path/evidence_sha256，正式门禁验证原件。缺失三循环或跨进程原件时，旧的 PASSED 字样、两 owner 历史结果和手填计数都不能生成新的 FORMAL_PASS。当前没有生成任何正式登记。

登记门禁整合后的完整 CPU 为 454 项、452 通过、2 项既有跳过，记录 cpu-1796180778998560700.json。新增 gate 只作用于 L3 原件审查；正在运行的 31cb8cdd… 快照未包含该后续审查文件，其 NPU 结果仍按原快照登记，不合称最终冻结结果。
