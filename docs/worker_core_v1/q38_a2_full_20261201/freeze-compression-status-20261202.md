# 冻结前身份拆分与回归压缩

最新状态（2026-12-02）：49项真实入口普查全部通过，完整CPU548项（546通过、2既定跳过）、无设备安装、650/652不变及3个Native库不变的字节证明通过。已锁定新身份730b2e9b5c341c41f56f0873cc924a7d4ada94be4071c24bec6b3b58b0352c9d，记录为frozen-implementation-730b2e9b-20261202.json；仅获批的KV名单和LM-head审查守卫两文件变化。新的最终49项均待重跑，尚未授予最终资格。下列旧身份57943a09窗口结果保留为历史，不沿用到新身份。逐项入口表见all49-entry-census-20261202.md。

## B8 优先

窗口 `p1-1796192899363959813`，源码清单 `a7e25c82376bf5244c402b1fdfde1f8ae0e079df13add507f1717cc7d3ce3e57`：用时 940.523 秒，exit 2，隔离已撤销。原始回执和独立审查保留在 `experiments/q38_a2_full_20261201/evidence/batch-a7e2/`，摘要为 `batch-a7e2-strict-review.json`。

两 owner 的恢复路径用真实请求逐行检查：每 rank 8 请求、每请求 4 个位置，OFF/health 完整 hidden/logits 精确恢复。不能据此把整个 B8 判通过：EFFECT-RAW 的三循环仍有 baseline、hidden、logits 和命中位置指纹差异。whole-batch hidden 指纹受请求顺序/分组影响；第三循环 logits 也不同，原因仍待区分。

`batch_no_injection.py` 在从未配置或附着故障的服务中做对照。它保留实际 request ID、逻辑请求、位置、完整 hidden/logits 切片 SHA、实际批次划分，并用只读 decoder 层输入/输出 hooks 定位首个观测差异边界。没有出现不同批次划分时，不算完成对照。若无注入也不同，原样报负责人；不改容差或恢复门禁。若无注入一致，则继续定位原验收链。

## 两种身份

- `dcatpfi_tools/frozen_identity.py` 定义产品与窗口工具清单。产品包括 src、fault_injection、fault39、dcatpfi_tools、其他实际安装的包、打包元数据和三个 Native ELF 的实际字节。
- `frozen_snapshot.py` 只验证已冻结记录，不自动更新冻结身份。产品或二进制变更拒绝，要求全部 49 项重跑；工具变更单独产生 `tool_manifest_sha256`。
- 最终 `full_* / cross_*` 启动必须显式提供冻结记录和 Native 目录。最终通信窗口使用冻结二进制，不再临时重编译后借用旧身份。
- 跨进程代表分组按 `class_id + deployment_sha256`，核对 `implementation_sha256`。工具清单和总源码清单另留作窗口溯源。

## 采集压缩

服务基线以路径和 SHA 引用，区分请求原文、图像、采样和长度；不能把长 prompt、采样变体或其他 Worker 的基线借给普通文本项。公共审查器严格核对引用、重复基线、收尾基线和 CPU 缓存清零。

已接线的共享 text/vision/communication profile：服务开始采每种刺激集合的 baseline/repeat1（B8 需 repeat2），保留一次 CPU 参考；三循环只第一个循环做 fault_tf；跨进程只跑一个循环。循环结果在服务收尾之前标为 `PENDING_SERVICE_CLOSING`，不能登记。缓存只保留 CPU 数据，总量每 rank 不超过 128 MiB，结束显式清零。

B8 和 8K 独立 profile 的压缩接线已补入，并通过完整 CPU 门禁（538 项、536 通过、2 项既定跳过）。冻结身份和无设备安装核对已完成；尚未完成所有压缩新路径的真实 A2 验证、最终 49 项和跨进程回归。不得把开发窗口或本轮 CPU 门禁当成这些项通过。

无注入 B8 对照已结束，逐请求完整 hidden/logits 和观测层边界均精确一致，详见 b8-no-injection-result-20261202.md。a7e2 保持 NOT_PASSED，修正证据路径后的 481d 快照三循环已通过；k=3 开发三循环通过，详见 mantissa3-a2-result-20261202.md。

## 产品身份冻结

`frozen-implementation-20261202.json` 锁定 `57943a09c8773838b1e39b34f2e13cc32ece371229b3c6e03972d77d11ce43fd`。产品源码来自 423f4da9，冻结控制与工具提交为 636ee009；二者间没有产品文件变化。附完整 CPU、无设备安装、实际 Native ELF 和 450/457 相同字节证明，详见 freeze-impact-423f4da9.md。

首个冻结 profile 为 `full_batch`，窗口 `p1-1796197861474798971`，源码清单 `bf0c6d3ff8075d51cbfecba04c9d1b9c3469ff94fe01653a09aac8f3d77cc744`。原件三循环通过，但工具退出映射遗漏新状态而 exit 2；原件保持不变。该窗口墙钟 662.814 秒。此前用 B8 外推的 9.02 小时估算已撤回；按负责人决定，文本前 5 项完成后才按实际文本墙钟重新估算，其他 profile 分开记录。

修复后窗口 `p1-1796199031479807963` exit 0，墙钟 671.532 秒，最终原件与负例独立审查均通过，详见 frozen-batch-pass-20261202.md。当前完成 49 项中的 1 项本进程三循环，尚无 FORMAL_PASS。8K 首轮短请求负例误读顶层 OBSERVED 状态，已按真实站点证据修正采集器；窗口 `p1-1796199770823500353` 在 API prompt 评分时 OOM，16:28 停止并撤销隔离；后续文本没有启动。该失败已保留原件，不再标为运行中。36 项文本改为独立窗口 `p1-1796204868069529862`；8K 工具修正后排在文本之后单独启动。所有这些窗口的冻结产品身份相同，工具版本单独记录。

## 耗时统计已停止

`collection-cost-20261202.json` 原样保留，不再添加非请求阶段计时，不为测量开 NPU 窗口，不处理 control_sequence 重复。回报按最新指令改为文本前 5 项的实际墙钟和文本剩余估算；不再以 B8 外推全量。历史非请求阶段没有独立时钟，保持 null。

## 后续顺序

B8 无注入对照与 k=3 结论 → 完成压缩/身份接线及 CPU → 字节证明、安装检查、冻结 → 最终 49 项（未测桥接放各组首项）→ 按类别和实际部署分组的跨进程单循环 → L3/台账/dcat/P5 → 第 29 行。旧 `3.act_fn_output_fp16_round` 保留历史 E0。
