# 三条历史故障：Qwen3.8 最终回答验证

用户确认：只有最终回答出现可复现错误、遗漏、乱码或明显退化后，才启动 msprobe。token 或 logits 改变本身不构成通过。

这是独立研究入口，不修改产品准入和冻结发行物。基线、故障、恢复保存完整回答和 top-5 logprob；每个 rank 保存完整 hidden/logits 的哈希与有限性。参考答案在运行前固定。截断或格式差异不能单独判为故障导致的回答异常。

## 历史机制身份

| 用户指定历史条目 | 原机制及证据边界 | Qwen3.8 核对重点 |
| --- | --- | --- |
| batch_shared_scale_v2_bf_statistics_1028a | 私有 ACLNN DynamicQuantV2 后端把 `[T,H]` 描述为 `[1,T*H]`，Native 量化一次后广播 scale，原 QMM 消费；历史仅一次选中 decode 调用 | 保留 Native 源码和 backend_control.py 原字节；重建本地实验库，按 0.26 runner 源码重新审核请求映射，不能改用 torch 共享 scale 冒充 |
| alias_detach_allhit_statistics_bf_1028b | 人工注册的 NZ29 BF16 `[16,16]` base，经 as_strided 的视图写入被改向 ND 副本；原 base 更新丢失 | 必须找到真实自然调用链；现代 `15.alias_detach` 的 ND Attention 输出变体不等于原 NZ 触发条件 |
| fault33-statistics-data-20261110 | 固定 FP16、B8、Q16/KV8、D128、长16384、页128的原生 IFA host tiling 改写；8个请求logits变，top1均未变 | Qwen3.8 BF16、全局Q24/KV4、D256，TP2本地Q12/KV2；原固定守卫明确不匹配。须核对实际API，不能强行套旧tiling或换成28分母重放 |

历史源位于 `codex/batch-outlier-msprobe-20261027` 的 `experiments/batch_scale_v2_20261027`、`experiments/fault15_alias_detach_allhit_20261028`，以及 `origin/codex/fault33-paged-attention-20261105` 的 `experiments/fault33_paged_tiling_20261105`。运行前 manifest 固定实际复制字节。

## 当前实验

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
