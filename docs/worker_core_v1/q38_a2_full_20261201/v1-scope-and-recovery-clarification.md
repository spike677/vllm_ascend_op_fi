# v1 范围及失败恢复说明（D103，仅补文档）

本说明不改变当前49项、RF身份、NPU队列和P5顺序，不启动33/34开发。库行号、公共故障编号和具体机制名不是同一套分类。历史通过保留原资格边界，不能按同名机制移植资格。

## 33：有历史A2能力，当前暂缓不等于本组合不支持

必须纠正旧范围表的简写：`spec-matrix.json`、D032台账把“A3实际launch/三形状未闭合”作为33的范围说明，那是黄区历史状态，**不是A2 + 0.26暂缓的技术依据**。

- Source105确有真实Worker单点验证：Qwen3-0.6B、TP1、FP16、CANN8.5.1/A2；Q=1、KV=1025、D=128、page16，S2从512改256，blockDim16改20；435份正常payload桥接精确，72个FIA输出元素和135007个logits元素变化。只注入第一层首decode，另外27个匹配点未授资格；2个输出token，health只核对token/text。这不能直接替代当前Qwen3.8 W8A8、TP2、BF16/D256、CANN9.1的持续调用、三循环、完整health和RF证明。
- 更接近本组合的现成证据也存在：`product_r6_20261123/review_33.json`及README明确记录A2/0.26/Qwen3.8社区W8A8/TP2的方向A公共HTTP产品验证。4096/4096/1部署，2304-token prompt，实际decode2305–2307、生成4token，同Worker两owner；每有效请求每rank48次eligible/applied/changed/consumed/restored、failed0，消费者AscendRowParallelLinear.forward，恢复精确。控制重算按每次调用≥99%，并非所有调用100%。这比Source105更适合作为恢复本组合工作的起点。
- 当前未列入49项的直接原因是12-01范围决定“33、34暂缓”，之后有效任务固定49项；当前49项没有33的长prompt profile、登记条目和本轮三循环/RF链。不能据此写“从未实现”“A2不适用”或“必须等A3才可做”。历史社区制品和当前config/软件/权重SHA仍须重新逐项核对。

若后续扩入同一v1系列：优先复用方向A，先核对当前实际decode算子、合法key集合和既定控制门槛；将2304/2305–2307的限定范围明确为命名变体，补当前profile/capabilities/dcat/准入负例、三循环A/B/B、各rank消费者和恢复、完整指纹、跨进程与L3。当前8K rope profile不能借给33，1024文本profile也装不下2304 prompt。形成新的候选身份，按影响范围验收，不改已冻结原件或把控制≥99%代替OFF/health的逐位一致。

工作量估计（工程估计，不是已测时限）：复用方向A且当前布局/原件可用，约**6–12小时**，其中预留**1–2小时独占A2窗口**，包含接线/工具/CPU/两次进程及收尾审查；若布局/控制不匹配需重新排期。若要求移植Source105原生host/S2修改而不是方向A，属于另一条Native/ABI工作，估计**2–5个工作日以上**且不保证能放行。当前不切换路线、不扩充P5范围。

## 34：命名机理代理已有开发，不因eager而否定代理

已有`34.shape_splitk_cast`和`fault_injection/engines/splitk_cast.py`：完整K分块、有限精度partial及指定累加顺序、转回真实输出dtype。它是“分块/转换精度差”的命名机理代理，不复现MatmulAtomicAddUbFusion编译开关或310P硬件本身；eager缺少原图融合不是拒绝该代理的理由。

Qwen3.8 TP2历史e1/e4已证明真实写入、npu_swiglu消费者、两owner及恢复，旧`relative_max_error<1e-3`门限未过；e2另有传播证据不足。负责人后来批准按实际BF16/FP16输出ULP评价，现存`row34_gate_decision_20261130.md`仅完成决定/样本重分析，明确full_reanalysis_complete=false、e5/f5未运行。旧样本不足以证明全区域每个变化元素≤1 ULP。12-01第31行交付说明随后明确暂停34，当前49项没有34。这是“范围暂停＋新口径完整资格未闭合”，不是机制不可实现，也不能拿39mr通过自动登记34。

若后续纳入：保留固定命名配置和原算术，补全输出ULP统计与参考/零/次正规/幂次边界CPU测试；按已批准ULP门槛审每rank每次真实调用，不补默认、不挑元素；再补产品自动入口、M不匹配等负例、三循环和RF/跨进程/L3。若现配置仍超过1 ULP或没有传播，保留失败；不能为通过而调强度或混回原值。估计**6–12小时**（含约**1–2小时A2窗口**）；若算术本身不满足固定契约，另行报告，不承诺该估计内必过。当前不启动这些工作。

## 8和13：转V4的依据与限制

- **库行8不是公共MoE故障8。** 此行原文要求CP启用后allgather→restore_idx消费，将有效位置指到本布局已初始化padding行，保持索引合法、collective尺寸不变。12-01`row8-cp-review.json`按实际0.26源码守卫和模型维度验证：旧runner PCP>1拒绝；MRV2 PCP限MLA；非MLA DCP要求TP>KV heads，而TP2/KV heads4不满足。它是源码/真实配置验证，不是一次NPU注入。该历史config SHA为71025a0b…，不能冒称本轮config。此次只读核对当前config SHA `191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab`：Qwen3_5ForConditionalGeneration/qwen3_5_text，24 attention heads、4 KV heads、64层、full/linear attention；上述TP2<4条件仍成立，当前部署也没有CP restore/padding调用链。因此原机理在当前组合没有合格入口。转V4是负责人选择的后续普查方向，**不代表V4已启用CP、已有padding或已支持该机理**；仍须实测CP组、有效/padding边界、索引与消费者。不能以MoE combine错位或输出置零冒充CP原机理。
- **库行13是MoE router量化噪声导致专家选择改变。** 当前现役架构是dense Qwen3_5（full/linear attention及dense MLP），不是MoE；实际config中num_experts/num_experts_per_tok/n_routed_experts/moe_intermediate_size均不存在。当前没有需要的专家router→top-k→dispatch链。V4的MoE/TP+EP提供候选链，所以负责人把13放D包；仍需router浮点分数、选择器、dispatch路由整数及同层同步关联，证明真实专家发生变化。仅“加噪成功”或普通MLP输出变化不够；V4不是唯一理论上可支持的MoE模型，是当前选定的交付路线。

## 失败恢复：逐机制承诺，而非所有异常都软恢复

以下只讨论模型步骤异常。控制面/初始化的参数、缺许可、未知profile等仍按现有结构化拒绝处理，不归为模型A/B。A/B都必须保持合法真实返回、无算子重放、全rank结论一致；已写入时必须排空、字节恢复并校验、资源清零、新请求金丝雀全部成功才能B。失败项仍为FAILED。任一步未知/失败升C。

**实际A2强制失败证明只有两种明确机制/位置：**

| 机制及失败位置 | 本版已实测承诺 | 其他位置 |
|---|---|---|
| external.row2_faulty_requant，真实QMM已返回后的消费者证明块 | B；仅rank1故障，全组恢复，无挂死，之后同Worker row24三个循环通过 | 权重在enable已写，不能宣称模型A；真QMM失败、写入未完成或恢复不全则C |
| external.row14_int8_token_post，producer已返回/尚未故障写入 | A；账本证明全rank零写入，正常清理 | producer自身失败或不能保留合法返回则C |
| 同上，真实消费者已返回后的证明不足 | B；仅rank1故障，全组标准恢复，后继row24三个循环通过 | 恢复不全或请求/页面所有权不明则C |

row2_param、row21、LM-head、其他7个row14变体及row40虽可能复用部分持久框架，但**没有逐项A/B强制失败实测**，不能由上述两项推成全部权重/KV可续跑；本版对未证明位置按C兜底。18三变体、Native20/26fia/41、采样、通信、其他临时站点同理。通信不能证明全组顺序时不得软返回或重放collective。正常注入三循环通过与错误情况下可续跑是两个维度。

C通过可信入口隔离服务：readiness=503、普通新请求拒绝、新enable拒绝、status/failure_audit保留首次失败及recovery_required；读取不到资源就报告未知。保留原异常的边界可能导致引擎退出，不能承诺继续前向。私有vLLM后端必须不可被绕过；C只能重建服务并复核健康，不能轮询/反复disable/强写旧快照解封。持久C和普通ProductClient C均有A2真实HTTP拒绝证明，不能将宿主隔离测试冒充每个机制的模型A/B证明。

### 当前49项逐项口径

| 机制 | 模型异常的本版证明/承诺 |
|---|---|
| `external.row2_faulty_requant` | 上述真实QMM后置证明位置B已实测；其余按C |
| `external.row2_param_perturb` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `3.act_fn_output_mantissa3_round` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row6_rope_clip4096` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.module_input_gain` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.mlp_output_rows` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.quant_result_saturation` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `quant.batch_shared_scale` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `10.qmm_pertoken_scale_gain` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `11.faulty_requant_half` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row12_lm_head_weight` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row14_int8_token_post` | 上述producer后写前A、真实consumer后B已实测；其余按C |
| `external.row14_int8_head_post` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row14_fp8_token_post` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row14_fp8_head_post` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row14_int8_token_pre_saturating` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row14_int8_head_pre_saturating` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row14_fp8_token_pre_saturating` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row14_fp8_head_pre_saturating` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `15.alias_detach` | D113/P5-A.1已按非确定性fault口径恢复；R7单循环按当前进度。无本机制模型步骤A/B实机证明，异常按C；不因正常注入通过授予A/B资格 |
| `external.conv3d_compute_downcast` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `17.spatial_padding` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.conv3d_output_gain` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `18.api_half` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row19_bf16_reverse_splitk` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `20.buffer_substitute` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `20.operator_input_precision_transform` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row21_param_perturb` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `22.wrong_row` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `39.output_proxy` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row24_exponential_noise` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `26.fia_destination` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `28.fia.query_partition_proxy` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `18.variance_over4` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `18.variance_under4` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `31.scale_transfer_break` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `31.dequant_requant_path` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `32.conv3d_input_e4m3range_fakequant` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.conv3d_internal_recompute` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row37_rounding_trunc` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row38_entry_int8` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row38_hccl_int8` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `39.matmul_range` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row40_in_block` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `external.row40_cross_block` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `41.tail_column` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `20.operator_input_precision_transform.bits4` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `20.operator_input_precision_transform.bits2` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |
| `20.operator_input_precision_transform.to_fp16` | 无本机制模型步骤A/B实机证明；无法证明安全续跑时按C隔离 |

## 证据索引（本次核对的文件SHA）

- `experiments/worker_core_v11_20261118/ATTENTION33_SOURCE105_SINGLE_ACCEPTANCE.md`：`a1386bd71da175d781f68c42eb6a7a86fb18e75470a15c6c1246ac7e2242cba5`
- `docs/worker_core_v1/product_r6_20261123/README.md`：`d645a3e4329c1464cbc2792b7acd2c16e2fe3d5ed8fc03021ddf6f24f535bdc2`
- `docs/worker_core_v1/product_r6_20261123/review_33.json`：`de54f0daa0c8e429ea9d6a7a4ab0fbd9838267cc84d959d0c5b3de4ce820edf8`
- `docs/worker_core_v1/rows31_34_qwen38_20261130.md`：`3472295501ac813b9ee8c73028a83ffb116c24e0028bb5751de6892f7098adb7`
- `docs/worker_core_v1/row34_gate_decision_20261130.md`：`7c8910035041ffcfb3fc3dc87b32cbf05def44a44f7242e3941b1a3c1c03c523`
- `docs/worker_core_v1/row31_20261201_handoff.md`：`bb7a97722bd418f81c6f8f4c44f6251a2b269bd302aca3566e7106a4d71d06d6`
- `docs/worker_core_v1/rows28_6_8_20261201.md`：`961a47544e747b3bdad3df77a7fca05e3432a18f6bd2d911cd1d6989b4cb2b5f`
- `experiments/blue_rows28_6_8_20261201/row8-cp-review.json`：`d7af19664073567d5bd7fe42538ba66f78316e6fc271d02f7de054e71ce65af7`
- `docs/worker_core_v1/q38_a2_full_20261201/spec-matrix.json`：`bebae15b0102d1198440abddf69a21bc95910beec91692d3c112e44509efb18a`
- `experiments/q38_a2_full_20261201/R6-forced-recovery-review.json`：`61504eb9745fc58a1852857bb2685b3d9e8e9f36123dbb3703ce0d4989bfeec2`
- `experiments/q38_a2_full_20261201/R6-window-quarantine-review.json`：`9ba0a0d71d4c8cc2ddc58c90ae90c9f98a113969e5be218dc02b17ecd9eb63c3`
- `experiments/q38_a2_full_20261201/R6-batch-controls-review.json`：`3e76c253f100217559fd23bd0d64b5c8132a1ebd6d74b1f611fbb02e0125d071`
