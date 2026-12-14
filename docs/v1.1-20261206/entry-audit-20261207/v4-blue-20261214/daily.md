# 12 月 14 日开发进展

| 蓝区小样已通过 | 只能在黄区确认 | 尚未实现或待测 |
|---|---|---|
| 官方 0.30 A2、V1、TP2，第 18 行每 rank 448 次写入及读取，W8A8 代表项每 rank 4 次真实 QMM 消费，恢复结果均与基线一致 | 这两次是蓝区 0.30 对照，不增加黄区任务 | W8A8 使用开发探针，不作产品登记 |
| V4.1 四层裸服务，64 和 1184 输入各生成 4 个 token | A3 差异路径、8 个 Worker 实机控制、真实权重加载与效果 | V4 小样和 V4.1 故障实测。四层裸服务未启用 Engram |

## 仅有的三类现场确认

1. A3 差异路径。V4 的通信入口 b3.row38.communication_quant.entry 需要确认目标 TP all_reduce 仍可见，EP8 的路由、共享专家及融合可能绕开该入口。generic.logits.random 的观测边界为汇聚后的 logits 到贪心选择，不经过这些分支。V4.1 首版预测无预计开启项，新增试验另列，不能据此声称通过。
2. 八进程实机控制。CPU 不能代替实际调度器排空、跨进程 RPC 与 HCCL。现场只对照各 rank 的词表、KV、专家及组成员数字并核对生命周期。
3. 真实权重加载及效果。dummy 不覆盖真实权重布局、路由分布及回答质量。

## A3 源码核对

逐文件 SHA、行号及策略见 v4-hardware.json、v41-hardware.json。两份官方源码均未声明 CANN_MEGAMOE_SHARED_EXPERT_FUSION 和 MM_REDUCE_SCATTER_BF16。共享专家还受 mix_placement 影响。A3 有 CANN_MEGAMOE、MOE_DISPATCH_EXTRA_ARGS、MC2_FULLMESH_V2_COMM，A2 没有。ascend_forward_context.py 在 0.30 第 297–334 行及 0.32rc1 第 312–349 行选择通信方式。A2 的 EP8 小于 MC2 所需的 16。A3 的 FUSED_OR_CAPACITY 仍取决于 enable_fused_mc2、规模、MegaMoE 和 token 容量，可能走 FUSED_MC2、MC2 或 ALLTOALL。不能从镜像名推断命中。RMS_NORM_CAST 在 0.30 仅 A3 具备，在 0.32rc1 两者均具备，还要看 custom op 开关。matmul+RS 要核对 TP≤8 以及图融合配置，eager 不能证明图融合。

V4 的 0731 [公开元数据](https://modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-0731-w8a8/files) 只取 config 和量化描述，哈希锁在 micro_1214.py。四层取 0–3，保留 3 层哈希路由及首层非哈希，压缩比 0、0、4、128。未加载真实权重。黄区不再使用周末 ZIP。

量化窗口记录中 quant-r1 被审批拦截，isolated-r1 卡位预检退出，isolated-r2 启动器 PID 检查未过，仅 isolated-r3 有推理结论。启动前检查 NPU 进程、设备句柄、Docker 所属和磁盘，禁用抢占。
## 09:56 更新

| 蓝区小样已通过 | 只能在黄区确认 | 尚未实现或待测 |
|---|---|---|
| V4 四层裸服务两种长度通过。两个开发项均恢复，TP2/EP2 实测两 rank 的几何与预测逐字段一致 | 通信入口是否在 A3 融合后可见，八卡控制与真实权重效果 | V4.1 实测中 |
| 实际控制脚本启动 8 个 CPU 子进程，两个模型各 TP8、TP8+EP8 共 24 个正负例通过 | 真实 RPC 排空及全组身份需要现场进程 | CPU 仅模拟传输、调度和模型 |

V4 基线为 14316、93、14316、93。logits 替换后四个位置均为 15700，每 rank 写入和读取各 4 次。通信入口每 rank 32 次，改变 3947291 字节，输出 token 不变。两项均恢复为基线。首轮第 38 行失败因另有 4 次独立调用，复测栈均指向 vocab_parallel_embedding.py 的 _forward_standard，直接调用分布式算子，未经过本次注入点。旁路不计命中。明细在 试验范围清单 v4-trial-scope-r2.json（手工范围，不参与一致率统计）。V4.1 probe-r1 只做本地预检，probe-r2 因端口占用未进入模型测试。

## 历史单位置试验（成本分类撤回）

冻结提交 `361f5475f856f74be0ae05a9cd17deba314aab4e`。冻结后逐一核对清单、实际发现、适配器字节、PID、TP2/EP2 几何、恢复和原件清单。两个模型的小样均在 A2 双卡运行，4 层 dummy，生成 4 token。记录按部署身份独立统计。首次 21 项是冻结前试验，保留 16 项通过、5 项证据不足的历史。

| 模型 | 预测满足 / 未知 / 关闭 | 成本 直接复用 / 只改映射 / 需新增 / 不适用 | 实测通过 / 待确认 | 入口 开发 / 正式 |
|---|---|---|---|---|
| [V4](v4-positions.md) | 15 / 12 / 40 | 15 / 12 / 待重分 / 待重核 | 27 / 40 | 67 / 0 |
| [V4.1](v41-positions.md) | 15 / 12 / 40 | 15 / 12 / 待重分 / 待重核 | 27 / 40 | 67 / 0 |

每个模型静态满足的 15 项和未知的 12 项均完成写入、数值读取与恢复。没有仅静态满足、已在 A3 实测或正式登记的项。token 变化只留作旁证。详见 [三维台账](capability-records.json)，按 slots 关联当前身份，排除 stale 和历史 paired 槽位。

- V4 预测 SHA256 `f61e45460745cf3eabb37e56e704f89ac55b975ef645ae96dbeeab7e6298281f`，实测 trialset-r5 清单 `07077877101d1ef6e14fdcc503af69f069c59274f628df11bc7fbfc1d4f4686f`。
- V4.1 预测 SHA256 `985659cf979a9c68990052742aa5099481231e76effc082a6364540c705a1507`，实测 trialset-r5 清单 `720f0769207bc5f4c337d6cede9cbb636baf95909ba5d6ef1296f016927f08b2`。
- 读取按实际地址区间交叠判定。第 7 行命中 npu_hc_post，第 12 行词表子区间由整矩阵 linear 读取，第 18、30 行命中两版 DSA，第 19 行跟踪头部计算后续消费。V4 trialset-r4 仅 24 项通过，三个 logits 项经 BF16 转 FP32 后地址改变。r5 追踪完整拷贝，直到 argmax 数值读取才计消费。六个通用 KV 只验证单请求 SWA 页的 64 个有效 token，未覆盖压缩 KV。
- 每个模型的 40 个关闭项全部尝试，覆盖 12 个角色。按两个 rank 的实际 Runtime.enable 核对。27 项缺少当前镜像的组件规则，11 项缺 KV 页屏障，1 项需要多序列，1 项缺预载 HCCL 身份。未发现能完整写入、读取并恢复的关闭项。全部停在前置检查，无法据此计算真实误拒率。优先补压缩 KV、量化投影和稀疏注意力的适配。保留原冻结预测。
- 第 20、26、41 行的 Native 区间由 postwrite 负责，第 38 行 Native 路径依赖 HCCL 拦截。两者都不能用 dispatcher 旁证替代。[0.30 A3](abi-v4.json) 对原库和重编库做了无设备检查。[0.32rc1 A3](abi-v41.json) 复核了同镜像既有编译、dlopen、nm 和 torch_npu 导入回执。后者镜像已清理，HcclAllReduce 只核到导出表，未复跑。原生库可加载不授予真实调用资格。
- 黄区只确认 A3 路径差异（内核和 EP8 通信）、八 Worker 真机控制（排空与异常一致性）、真实权重加载和效果（含量化及 Engram）。[管理员取件说明](admin-rc1.md) 给出 GitHub 取件和文字回传方式。旧标签不变。


## 空闲三态与量化回归

首次三态未达标。裸服务为 941.90 / 1733.14 ms，空闲 971.24 / 1741.70 ms，开启 4273.19 / 8180.62 ms，清理后 955.06 / 1708.67 ms。两 rank 各消费 14336 次，清理后调用挂钩及租约归零，4/8 token 的 choices SHA 与裸服务相同。每卡 25585 → 25587 → 25597 → 26579 MiB。清理后多占 994 MiB 的原因需要区分分配器缓存和真实占用。尚未放行正式入口。

V4.1 trialset-r2 初始化 113 秒退出，异常为 std::logic_error，basic_string::_S_construct null not valid。根因未定位。同期有 ATK 重派，缺乏因果证据。日志 SHA256 为 4a474a0676f1d8c5bbe4c53add651868e4d7f7030f788e3f8706942d9c413724。后续窗口保存环境变量白名单、实际镜像、卡位、设备节点与启动脚本摘要。

0.30 V2-Lite W8A8 的 quant-isolated-r4 回归通过。两个 rank 各四次调用，量化值和逐 token 尺度都命中 npu::npu_quant_matmul 实参，恢复结果与基线相同。原件清单 SHA256 为 5b22bfb0ba4f5e41d9608fd6740890a757eb17c54de9aced76cf549ae24efffd。

关闭项原试验只说明开发入口写入前拒绝。r5 未把镜像 ID 传到组件注册表，不能据此认定模型不具备能力。成本结论以五状态复核为准，历史冻结原件保留。

## 五状态冻结（识别结果，未授予资格）

| 双卡小样 | 版本 | MATCHED | UNKNOWN | INCOMPATIBLE | NO_MATCHER | NOT_APPLICABLE |
|---|---|---:|---:|---:|---:|---:|
| V4 / V4.1 各自 | 5-0 | 14 | 13 | 0 | 33 | 7 |
| V4 / V4.1 各自 | 5-1 | 14 | 20 | 1 | 25 | 7 |

[首版按角色离线检查](prediction-v5-0/v4.md) 已把缺匹配器与模型不兼容分开。第二版 [V4](prediction-v5-1/v4.md) 与 [V4.1](prediction-v5-1/v41.md) 加入量化投影。仅批内共享因 max_num_seqs=1 明确不满足。无视觉模块并且 V4 为纯文本配置、V4.1 显式禁用了视觉。NO_MATCHER 的候选线索只进开发队列。静态恢复设计不计实测，未知仅供管理员试验。每个变体保留全部位置，优先按不同层和类型选至多三个位置。

## 12 月 14 日 14:33 · 三态复测

裸服务与扩展均使用同镜像、同请求和同一份 latency.py。每项两轮预热、七次计时取中位数，审核了全部请求、choices SHA 和两 rank 清理审计。[r3](idle-extended-r3.json) 在 Runtime.clean 释放空闲分配块后，清理结束每卡仍高 994 MiB。检查到后面的 request_state_reset.commit 还会申请临时空间。[r4](idle-extended-r4.json) 只在该步骤确认成功后再次释放空闲分配块。

| 状态 | 4 token 毫秒 | 8 token 毫秒 | 每卡 MiB |
|---|---:|---:|---:|
| 裸服务 | 941.90 | 1733.14 | 25585 |
| 未开启 | 942.29 | 1743.70 | 25587 |
| row18 开启 | 4298.16 | 8199.65 | 25597 |
| 已清理 | 936.96 | 1730.55 | 25599 |

双 rank 各 14336 次消费。未开启与清理后耗时均满足 1% 目标，输出与裸服务逐位一致。审计资源已归零。按 rank0 的分配器记录，重置后缓存释放将保留量从 24159191040 降至 23068672000 字节，活动量保持 23035926528 字节。每卡清理后仍高 14 MiB，显存门禁未过，正式 dcat 验证待办。r4 输入及原件清单 SHA 在报告中；候选 10 已通过完整 CPU 门禁（1196，跳过 4）和两镜像无设备安装。[可复现补丁](idle-r4.patch) 针对 9b4701ebc56e655ed687b3a1ea9d69b648484c79，已执行 git apply --check。

## 14:42 · 两模型首轮多位置实测

负责人已明确空闲时延达标，14 MiB 差额留档，不再阻塞正式入口。V4.1 初始化异常原因未定位。

| 模型 | 实测位置通过 | 变体通过 | 直接复用 / 只改映射 / 待核 / 不适用 | 验证层级与入口 |
|---|---:|---:|---|---|
| [V4](prediction-v5-1/v4-multisite-r1.md) | 90 / 90 | 34 / 34 | 15 / 19 / 26 / 7 | 34 小样，33 未确认，开发扩展 |
| [V4.1](prediction-v5-1/v41-multisite-r1.md) | 67 / 77 | 33 / 34 | 15 / 19 / 26 / 7 | 33 小样，34 未确认，开发扩展 |

[台账](prediction-v5-1/capability-records.json) 保留逐位置及逐 rank 证据。V4.1 的第 31 行两个 wq_b 投影都写入 4 次、消费记录 0 次。另有 4 个通用权重变体各两个位置的内部消费未观察到，均保留首败。v0.32.0rc1 的 dsa_v41.py 调用 project_query → apply_query_rope → quantize_query，位于外层观测不可见的算子内部。已发起局部观测复测。

## 14:54 · 消费复测、拒绝证据回填与交付边界

空闲开销已结项。按负责人决定不追 14 MiB 差额。V4.1 初始化的 std::logic_error 未定位。

[V4.1 全部 77 个位置复测](prediction-v5-1/v41-multisite-r2.md) 通过。第 31 行在 DSA 内部跟踪索引器的投影输出及别名，实际消费者是 _C_ascend::inplace_partial_rotary_mul，unsqueeze 不计。其余 8 个位置在压缩器和索引器的内层投影补到 aten::linear 或 vllm::unquantized_gemm。V4 90/90，V4.1 77/77。各模型五状态仍为 14、20、1、25、7，各有 34 项小样实测，33 项未确认。该轮均为开发扩展。两轮中的失败、位置及逐 rank 复测结果保留在[台账](capability-records.json)。

两模型均按第 4.1 版预测原有的 40 个关闭项复跑，逐 rank 核对镜像 ID 和清理审计。[原始拒绝原因分布](registry-review.json) 完全相同。27 项 M2_SOFTWARE_STACK_ADAPTER_REQUIRED 转为 M2_COMPONENT_ROLE_ADAPTER_REQUIRED（动态量化 7、视觉 7、注意力后端 3、输出投影 3、RoPE 2、其他 5）。另有页屏障 11、单序列 1、HCCL 库 SHA 1。注册表拒绝不能抵消试验扩展的正例，也不能代替该入口的准入证明。

回填 20 个窗口的 1212 条按 rank 记录。没有到达变体的初始化异常独立记录。首败、原文、文件 SHA、复测次数及组件注册表拒绝均可查。历史尝试标记 audit_only，不改变当前资格。

接续顺序为正式命令入口回归、通用发现及并行组、Qwen4 真实权重及 Qwen3.8 rc1 对照、工具 r1。真实模型尚未按新流程验收，暂不发布标签。小样缺口以诊断为止，A3、八卡、真实 DeepSeek 与闭源确认留给黄区。

## 15:04 · dcat 命令链复测

蓝区模拟 dcat 前端 → 实际 CFE → b3_registry → b3_cli → 本机专用 PositionControl → Worker 集合 RPC。每个位置独立执行 inject、4 token 推理、query、clean 和恢复推理。逐项核对进程退出码、命令回执、rank/PID、位置、实际消费者、清理证明和恢复 token 序列。每轮只允许该实例与冻结预测对齐后选择已通过的位置。这里的“正式 dcat 入口”指命令链，底层使用专用试验提供方，不代表现网常规 Runtime 已支持这些位置。没有执行黄区 ELF 或签发正式资格。

| 小样 | 位置通过 | 变体通过 | 命令回执 | 原件清单 SHA256 |
|---|---:|---:|---:|---|
| [V4](entry-regression/v4-entry-r2.md) | 90/90 | 34 | 270 | 0c2b98c03f5eb3589e6167543fdb3f45ef3626b2af1a8787307eb4c9e0913c09 |
| [V4.1](entry-regression/v41-entry-r2.md) | 77/77 | 34 | 231 | f2a388274c686d8e2d62101c00510e6e7426493e9c239f2099728ed189dea281 |

[按位置登记的命令原件摘要](entry-regression/capability-records.json)。小样输出变化只作旁证。Qwen4 与 Qwen3.8 的新版通用流程尚待验证，未打黄区开发工具标签。
