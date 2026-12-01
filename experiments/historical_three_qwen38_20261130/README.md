## 2026-12-01：g 系列实测结论

本节取代下方历史运行中的待授权/未普查状态，原 a1–a3、c1、c2 原件不改。

- 第 0 步：g2 和 g3 的四轮普通 + 四轮 msprobe 对照均逐位一致；g5 无观察器四轮也一致。后续固定 InprocClient 入队、TP2 mp Worker、eager、prefix cache 关闭、异步调度关闭，每个进程仍独立过预热、重复与恢复门禁。详见 [恢复分析](recovery_determinism_20261201.md)。
- **alias 已完成 logits 降级采集：** g22 每 rank 512 次自然写入丢失，故障重复、消费者、完整输出恢复及观察器透明均通过。7 题截断，因此不声称最终回答异常验收通过；详见 [alias 结果](alias_result_20261201.md)。
- alias 普查：g5 找到 16 个 full-attention 层的自然 ND output-view→gate→o_proj 链；每层每 rank 每轮 8 次，两轮稳定、完整 hidden/logits 透明。选择 layer31。原始回执 SHA `bfc0a231865ac47600ef5d1c990a16dfe403325c72c4d4abfa5ac971d22be302`。仅此明确计算链用于资格判定，普通 view/slice 仅为存储关联，不冒充设备消费者。见 [普查记录](alias_census_qwen38_20261201.json)。
- **Batch 已完成：g20 / L3 / P1 出现真实回答错误并完成 msprobe。** 偶数计数题由基线两次 `4` 变为故障两次 `3`，OFF/health 恢复 `4`；统计采集三轮仍为 `4→3→4`。每 rank 2,736 次 Native 命中均有 QMM 消费证据，完整 observed hidden/logits 重复与恢复一致，观察器透明。已停止继续加量。原件 SHA `b22b5f6325938feeae3c4bf00a297c2cb731a9cd3d738c995268bac7c819243d`；统计包 SHA `d5485fdf7bee316df9ee54ff4ce61a01e939d4940c70720e314c708f9f72d5a1`。L1/L2、P2 和长生成的完整记录、统计窗口限制见 [Batch 结果](batch_continuous_result_20261201.md)。
- 33：公开后端只注册 kernel block size 128；缓存管理块变化不能改变真实 FIA 参数。目前没有第二个合法配置，不做假 A/B、不替换成 28。详见 [配置普查](fault33_blocksize_census_20261201.json)。
- 隔离已释放：北京时间 14:05:48 结束，确认本任务容器全部退出。[操作记录](evidence/isolation-summary-20261201.json)。本轮用户授权卡 2/5 独占；只停止设备集合完全位于 2/5 的外部容器，跨其他卡的容器保留。窗口有截止时间，结束解除监控；每次停止均记录时间、名称和镜像。不改 Docker 入口或宿主软件。

# 三条历史故障：Qwen3.8 最终回答验证

## 历史快照：g1 时的任务调整与阻塞（已由顶部进度取代）

先完成无注入确定性调查，再依次做Batch L1/L2/L3持续注入、alias自然写入链普查（合格后才允许ND语义注入）、33 blockSize配置级对比。此前a1–a3、c1、c2原件保持原样。新的Batch方案尚未执行，不能把历史单次命中视为持续注入通过。

第0步调查见 [recovery_determinism_20261201.md](recovery_determinism_20261201.md)。g1已尝试但在NPU初始化时失败，未运行推理；本任务容器已停止，外部卡2/5任务原样保留。后续等待设备可用，没有绕过“第0步未定性不得故障对比”的要求。已确定c2的选中调用存在请求token位置不一致；c1的部分统计比较涉及未初始化输出及不同物理缓存槽，不能直接认定为GDN非确定性。

33源码普查见 [fault33_blocksize_census_20261201.json](fault33_blocksize_census_20261201.json)：当前后端的kernel块尺寸固定为128，管理块128/256/512/1536/3072经原始选择函数都得到128，尚无两套真正改变FIA块大小的公开配置。底层FIA支持范围未完成验证。alias实机普查仍待第0步放行，不能写成“没有触发路径”。

新门禁CPU测试5项、原采集门禁15项通过。诊断运行入口：`python launch.py g2 long --diagnostic --capture`；必须先核对设备持有者，启动器不会停止外部容器。需要隔离调度变量时下一轮加`--inprocess`，不要复用已有运行编号。实际运行和源代码快照SHA分别保存，未把失败的g1冒充最终代码的成功实测。

## 历史采集阈值（2026-11-30补充）

用户明确允许：“如果一直采不到，退化阈值到logits变化”。因此采用两级判定，优先验证最终回答异常；经过有限、有记录的回答搜索仍未出现时，可显式开启 `--allow-logits-fallback`，结果登记为 `LOGITS_CHANGE_ONLY`。它不代表最终答案质量退化。

降级仍需两个rank真实Native命中、稳定且有限的基线、相同目标输入/请求上下文、可重复差异、精确恢复。当前fallback审查额外要求两侧生成token一致、logits步数一致及QMM输出变化，避免把不对齐的请求结果当成故障差异。基线自身NaN不放行。

Batch a2/a3两个B8语料共16个请求已经完成完整回答对照且无新增回答错误，满足使用fallback的条件。对原始回执重新审查，两rank均满足logits差异门槛；旧回执及其旧门槛结论原样保留，新结果另写fallback审查文件。CPU门禁15项通过。

msprobe采集使用新作业，先在该进程重新复核上述条件，保留正常/故障/恢复三份统计。另比较观察器开关前后的完整hidden/logits哈希，要求观察透明。只采统计，不采全部权重或完整tensor包。alias、33的原机制适配约束不因降低效果阈值而取消。

### 降级后的实测与采集

- **c1：LOGITS_CHANGE_ONLY，已采集。** A2、0.26、CANN9.1、Qwen3.8 W8A8、TP2。两rank Native各命中一次，8/8回答正确且文本不变；第一次受影响的logits中1,927,993 / 1,986,560个元素变化，最大绝对差1.53125，平均绝对差0.19444637。故障重复一致，完整hidden/logits恢复精确，观察器开启前后也精确一致。
- c1采集layer30–32，两个rank各有正常/故障/恢复176个节点。由construct记录定位到layer31 down_proj的`NPU.npu_dynamic_quant.151.forward`与`NPU.npu_quant_matmul.151.forward`：两rank目标输入统计相同，量化输出和真实QMM输出统计改变，恢复统计一致。故障scale各8行一致，rank0为0.0285433084，rank1为0.0264517721。
- **限制：c1不是干净的全窗口首差样本。** 每rank另有5个GDN/KV相关节点恢复统计不一致，因此`c1-msprobe.review.json`全窗口`passed=false`保留。不能把窗口首个causal_conv统计差异归因于Batch；统计相同也不等于张量逐元素相同。目标输入的完整哈希、Native命中与QMM消费者证据另见原始report。
- **c2：拒绝采集。** 观察范围收窄到layer31 MLP，但采集前的recovery与baseline完整hidden/logits不精确一致，返回`RECOVERY_NOT_EXACT`，没有生成msprobe数据。没有降低恢复门禁，也没有把本轮差异解释成注入效果；该不一致的原因尚未确定。
- c1原件：[msprobe ZIP](evidence/c1-msprobe.zip)，521,011字节，SHA256 `2713ed28cbb3a3f4719a137cb333668d76626505f6fd9fe8a8176b8deba114ec`；34个文件逐一校验。包内含实际运行源码、工具源码SHA清单、私有依赖身份、构建和回执。使用124既有msprobe（包含其既有兼容改动），不声称原封不动的上游版本。未修改宿主或基础镜像。
- c1实际probe SHA `4e4389b74c09f135564bf117c2b0322b0d810f74052a7db5918df4a01b56b7f3`；c2为`bbc06a064bc4083a8d97982b6b62b8fb7ec55f128744f7b66027f791e3a77cfe`。各自源码快照独立保存，不能互换验证结果。
- 2026-11-30 22:50（北京时间）c2退出；随后确认本任务容器已全部退出，卡2/5无计算进程。本轮没有停止外部容器，也没有留下隔离监控。CPU测试15/15通过（直接运行`test_review.py`，无需pytest）。

目前Batch取得可重复logits差异和带限制说明的msprobe统计原件；alias和33仍受下述原机制适用性条件限制，三项整体尚未闭环。

下文为降级决定之前的历史运行记录。

用户确认：只有最终回答出现可复现错误、遗漏、乱码或明显退化后，才启动 msprobe。token 或 logits 改变本身不构成通过。

这是独立研究入口，不修改产品准入和冻结发行物。基线、故障、恢复保存完整回答和 top-5 logprob；每个 rank 保存完整 hidden/logits 的哈希与有限性。参考答案在运行前固定。截断或格式差异不能单独判为故障导致的回答异常。

## 历史机制身份

| 用户指定历史条目 | 原机制及证据边界 | Qwen3.8 核对重点 |
| --- | --- | --- |
| batch_shared_scale_v2_bf_statistics_1028a | 私有 ACLNN DynamicQuantV2 后端把 `[T,H]` 描述为 `[1,T*H]`，Native 量化一次后广播 scale，原 QMM 消费；历史仅一次选中 decode 调用 | 保留 Native 源码和 backend_control.py 原字节；重建本地实验库，按 0.26 runner 源码重新审核请求映射，不能改用 torch 共享 scale 冒充 |
| alias_detach_allhit_statistics_bf_1028b | 人工注册的 NZ29 BF16 `[16,16]` base，经 as_strided 的视图写入被改向 ND 副本；原 base 更新丢失 | 必须找到真实自然调用链；现代 `15.alias_detach` 的 ND Attention 输出变体不等于原 NZ 触发条件 |
| fault33-statistics-data-20261110 | 固定 FP16、B8、Q16/KV8、D128、长16384、页128的原生 IFA host tiling 改写；8个请求logits变，top1均未变 | Qwen3.8 BF16、全局Q24/KV4、D256，TP2本地Q12/KV2；原固定守卫明确不匹配。须核对实际API，不能强行套旧tiling或换成28分母重放 |

历史源位于 `codex/batch-outlier-msprobe-20261027` 的 `experiments/batch_scale_v2_20261027`、`experiments/fault15_alias_detach_allhit_20261028`，以及 `origin/codex/fault33-paged-attention-20261105` 的 `experiments/fault33_paged_tiling_20261105`。运行前 manifest 固定实际复制字节。

## 历史实验（单次触发阶段）

`probe.py` 在 A2、0.26、CANN9.1、Qwen3.8 W8A8、TP2 上运行。Batch 保留单个 layer31 down_proj 的首个 B8 decode 调用；两个 rank 各自按本地 batch 归约，不跨 rank 求最大值。先最多六轮不注入预热，要求连续两轮 hidden/logits 全有限、逐字节一致；再 baseline / baseline_repeat / fault / fault_repeat / recovery。未满足基线时停止，不把环境错误归因于故障。

只读普查记录 Python `torch.as_strided` 和三个 Attention API 的实际调用；未看到 Python 调用不代表底层 aten 中不存在视图。不能据此扩大“模型完全没有视图”的结论。

`review.py` 是独立闭锁审查，不启动采集。只有两个 rank 的 Native 命中、重复性、恢复、真实最终错误均满足后才允许下一阶段。最终候选仍需语义复核，避免把格式差异当成错误。

所有日志和源码快照写入124的 `/home/dcat-historical-three-20261130/<attempt>/`。a1 是控制器模板的语法错误，未运行NPU；不能当作模型测试结果。每个容器最长25分钟，只清理本任务容器，不停其他团队容器。当前没有启用隔离监控。

## 2026-11-30 实测结果

两个完整作业均退出0，见 [机器汇总](result-summary.json)。推理计时含预热共255.80秒，不含模型加载；TP2两张卡同时运行，不能把它称为全部占卡时长。

| 作业 | 回答检查 | 故障效果 | 重复与恢复 | msprobe |
| --- | --- | --- | --- | --- |
| a2：8个短答案 | 基线7/8正确，故障7/8正确；8/8最终文本相同。median题基线已经答错，不计入故障异常 | 每rank一次prepare/execute/V2 fault，错误0；QMM输出改变，4个logits步骤改变 | 基线重复、故障重复、恢复hidden/logits精确一致 | 未启动 |
| a3：8个长答案 | 基线和故障均8/8正确；8/8最终文本相同 | 每rank一次prepare/execute/V2 fault，错误0；QMM输出改变，78个logits步骤改变 | 基线重复、故障重复、恢复hidden/logits精确一致 | 未启动 |

a3 首轮不注入冷启动预热中，request0 输出 `!!!!!!!!`，两个rank各8个logits步骤含非有限值。后续连续两轮预热全有限且精确一致，正式基线全对。它属于未注入基线异常，不能算作Batch效果；本轮不追查第三方kernel根因。

两份完整原件的SHA256：

- a2：`00170030cf584bf9cca53f261696472deee2c103bdb5b63c42c620802ac9fbfd`
- a3：`32ea4ed9c3befbfdae6f51a074365f368f0fe036070e3efe49250d60769ced2c`

每轮运行源码单独存于 `evidence/<attempt>/source/`，已与该轮source-manifest逐文件校验。不能把a3源码冒充a2实际运行源码。Native源码和控制器始终保持历史字节；新库SHA为 `d6f5c7c6421cff811fd335e5fafdcfb5564613a5f34dc51a649ef7699a7687fc`（a2；每轮build.json单独记录）。独立采集门禁CPU测试11/11通过。

### alias与33：真实调用适用性

a3 每rank实际观察到32次prefill和1248次decode `npu_fused_infer_attention_score`，未观察到直接Python IFA API或 `torch.as_strided` 调用。当前所观测调用是BF16、ND、TND、sparse_mode=3；decode Q为 `[8,12,256]`，KV为 `[2292,128,512]`，存在非零storage offset，真实block_table为 `[8,12]`。算子实际`block_size=128`；启动日志的统一缓存块1536是另一个层次，不能直接当作该算子参数。

- 历史alias的Python入口未命中；本轮没有人为创建NZ张量或补copy_链。仓库既有同组合证据 `docs/worker_core_v1/alias15_census_20261123/output_boundary_a2.json` 表明自然Attention写入链是ND。ND语义变体尚未在本轮做最终回答实验；已向用户明确询问是否另测，不能把它标成历史NZ原样复现。
- 历史33的FP16/BNSD/Q16/KV8/D128固定守卫与实际调用不符。本轮未强行加载该旧策略，更没有使用28分母重放替代33。若继续迁移，需要审核当前BF16/TND/FIA所选host与kernel路径，建立stock/private-OFF等价、合法分区变化、真实消费者和恢复证据，之后才进入完整回答对照。
- Batch结论仅为**在这16个请求、layer31 down_proj首个B8 decode单次注入范围内，未产生新的最终回答异常**，不证明所有prompt或其他触发覆盖下都不会出现异常。没有擅自扩大为所有层持续注入。

三项均未达到“最终回答异常后采集”的完整闭环；本轮没有生成任何msprobe故障采集包。
