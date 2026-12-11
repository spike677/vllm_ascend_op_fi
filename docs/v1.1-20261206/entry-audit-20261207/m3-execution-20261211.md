# M3 执行记录

按 PLAN v1.3：M2 双镜像回归收尾后，用真实 Qwen4 模型依次验证共享 DQ、权重、激活/Norm、logits、QSA 主/indexer KV、GDN、router。`profile=qwen4` 历史参数仅表示镜像；本轮启动另加 `--model qwen4`，记录 config SHA 和只读制品身份。

## 共享 DQ 候选

产品提交 `63630858`，候选 `p3-core-m3-r2-20261211`，源码清单 `b1b6805fd114183d15fb0f20dbe6736f6961e65a1ef9c380872c7a4f4989dffc`。CPU 931 项、零失败、4 项留给服务环境；两镜像的安装检查均通过，细项见候选 identity JSON。r1 仅在 Windows 临时文件测试夹具上失败，没有生成可用包。

## w47 / w48：实际 Qwen4 共享 DQ

w47 使用 `--model qwen4`、只读 Qwen4 模型、`quant.saturation` 角色试验。注入前 warmup 返回 `B3_GENERATION_REJECTED: Client disconnected`；耗时约 135 秒，日志对应首次编译 LightningIndexer、首次选择 GBSA。无注入、双 rank 审计为零、窗口关闭且隔离撤销。此结果记为基线失败，不是 DQ 机制失败或通过。

w48 保持产品源码清单不变，工具只增加一次无注入首次编译预热（普通推理入口、600 秒上限，前后全 rank 审计）。预热不计入验证基线，之后仍走原有固定校准、注入、真实消费与恢复判据；没有放宽产品验证时限。预热失败则保留原件并停止该窗口，不自适应重试。

独立 DQ 审查额外核对：同 owner、代际、frame 的一次生产；主投影和 indexer 两个实际 QMM 分别消费一次；full/prefix 行范围；事件不截断、账本排空及原方法和状态恢复。仅角色 exit 0 不足以宣称共享 DQ 闭环。

新增共享 prepared-input 账本，使用原量化数学，只生成一次私有量化包；主投影消费完整包，indexer 消费同一存储的合法前缀。按 owner、代际、步骤、请求集合和消费者校验；要求完整消费者组，缺读者记失败。算子只执行一次，数值证明失败不会重放算子。源输入和共享原包不原地改写。账本预算为 64 MiB/64 条，不将临时算子内存计成固定预算。

源码绑定限定已核对的 QSA 类、两个 helper 的文件 SHA、实际 main/indexer 对象和 INT8 quant method；fused projection/MXFP8 保持需要独立表示适配。CPU 通过不等于 Qwen4 实机通过。

## w43 暴露的控制问题

r5 新镜像在权重 enable 时超过宿主 30 秒 RPC 等待；两个 rank 的后续原件显示权重已写、尚未消费，服务保持隔离。原始返回缺少 calibration，旧控制工具又读取 `reply['inject']` 导致 KeyError。w43 原件完整保留，不能记为恢复通过。

候选修正：整数效果统计不再在全量 INT8 张量上调用 NaN/Inf 检查；整数不存在这些值，统计语义不变。bootstrap/enable/clean/rollback 的 RPC 上限为 180 秒，其他仍为 30 秒；超时显式给出动作和期限，不自动重试，隔离规则不变。工具在缺 calibration 时保留首个失败并结束实例，不虚构恢复基线。

保护的 `reviewed_component_readers.py`、`runner_control.py`、`request_state_reset.py`、`daily_recovery.py` 与 r8f 逐字节一致，Native 不变。尚未登记资格、打标签或切换 LATEST。

## w48 结果与 QSA 原位重置修复

w48 每 rank 10 个 QSA 生产点、40 份共享包、80 次主/indexer 真实 QMM 消费，120 条事件完整；无截断和待消费。独立注入审查通过。关闭时原重置适配器不识别 CircularBufferSpec，两个 rank 拒绝；一次整实例重建后新请求恢复。结论分列：注入通过、原位重置失败、重建恢复通过，不授予该角色原位恢复资格。原件压缩 SHA `4a6b0144b2caf46ab4e6adeb7d5a462bd6470f1f5a93dfadf8e5e3a495d247ef`。

产品修复 `97115df1`：新增 QSA 重置适配和显式分派，扩展控制入口只改 import。原四个 r8f 文件逐字节不动，Native 不动。审查 QSA raw ring/压缩 indexer 的真实 owner 类、源码 SHA、CP1 和非 speculative 条件、dtype/形状/压缩比、可选 MRoPE int64 尾部；同一请求池全部视图覆盖、参数不别名、全部 rank prepare/token 身份不变之后才清零并校验。未知 owner/spec/布局继续拒绝；不写历史快照。

候选 `p3-core-qsa-reset-r1-20261211`，清单 `9a6c1890646e8126e67f85d470b9a571fe72a7b1463d5954a367a53cceb3a253`；948 项 CPU 零失败，4 项服务依赖交双镜像完成，两镜像安装检查通过。原位重置实机仍待结果。

w50/w51 均在模型加载前失败：服务器旧 a19 取证目录已不存在，无注入。执行器现封存 w48/w49 相同请求与完整 profile 模板，逐字节回放通过；产品和判据不变。w52 正在启动，继续共享 DQ + 原位重置。工具本地测试曾因旧模块导入和 Windows 换行失败，固定候选模块路径及 LF 后 3/3 通过；不沿用失败测试作为验证。

## w52：共享 DQ 与 QSA 原位重置通过

同一候选完成实机闭环并独立复核。两个 rank 各 10 个生产点、40 份共享量化包、80 次真实 QMM 消费，事件完整、待消费为零。关闭使用 STATE_RESET，两个 Worker 的 boot ID 保持不变；每 rank 101 个状态视图（逻辑字节 35,190,636,544，不等同于物理内存）全部清零校验，覆盖 10 组 raw/main/compressed QSA、30 层 GDN 与 PLE 状态，没有写回旧快照。关闭后健康检查通过，窗口 638.57 秒，隔离已撤销。

原件包 SHA `4d160881fb5ddf19549bb6de4b36baf91e36cbf898461e8a93e532c68e38dab9`。详见 `m3-w52-shared-review-20261211.json`、`m3-w52-state-reset-review-20261211.json`、`p3-w52-independent-review-20261211.json`。结论是该组件和角色的开发证据，不等于所有 65 项资格。
