# 转黄区：下一 V4 窗口精确观测单

2026-12-06。沿用现场现有启动配置，不切换 fused/MC2/ALLTOALL，不注入、不装许可。目的：查明真实通信分支，区分模块边界与 prepare 内部 padding。先核对实例/软件/模型身份，再采 7 token 和 8 token 单请求各一条，串行，max_tokens=1、temperature=0、seed=42；使用实际 tokenizer 生成并记录精确输入 IDs（不要只按文字估算长度）。保留全部执行步骤，不假设只有一次前向。

## 0. 安装前与收尾

记录容器镜像 digest、实际启动命令和 `--additional-config` 原文、MoE 环境变量、TP/EP/DP 成员、num_hash_layers、层 0/3 的实际 named_modules 路径及完整类名。只列本任务相关配置，排除凭据。记录 enable_fused_mc2、enable_prefill_mc2、mega_moe_max_tokens、use_cann_megamoe 结果、LoRA 与 SP 状态。

观测只记录元数据及少量整数/布尔行映射，不复制大 hidden/浮点张量、不改变 dtype/设备/参数/返回值/业务 RNG，不发额外 collective，不重放函数。用同一步同一层的 ID 关联；通信对象可能跨层复用，不能把对象 ID 当层名。安装前后核对方法 __self__/__func__、源码文件 SHA，观测结束恢复原绑定、hook/包装计数归零。记录实际被调用的函数；未调用写 NOT_OBSERVED，不能用源码候选名填成已观测。

## 1. 必采点（全部 rank，层 0 与层 3）

|类名.方法名 / 函数|进入和返回时的字段|
|---|---|
|`ascend_forward_context.select_moe_comm_method`；在 `AscendRoutedExperts.forward_impl` 中核对当前 context|选择函数输入 num_tokens、get_mc2_tokens_capacity()、hardware moe_comm_policy、返回 enum；context moe_comm_type、padded_num_tokens、num_actual_tokens（有则记录）、use_mega_moe、in_profile_run；实际 comm/prepare/dispatcher 类名。选择器若只在启动调用，也要记录本次 forward 的实际 enum。|
|`MoECommMethod.prepare` 及实际 `PrepareAndFinalizeWithMC2.prepare` / `PrepareAndFinalizeWithAll2All.prepare`|输入 hidden_states/router_logits 的 shape、dtype、对象/存储标识；replace_allreduce、tp_size/rank、self.num_tokens；返回 hidden/router shape、padded_hidden_states_shape、pertoken_scale 是否存在；MC2 mask 的 dtype/长度/True 数及完整小布尔列表，All2All 明确 None。记录返回行对应输入的局部/全局索引与 request/token 归属，padding 为 null。|
|`AscendRoutedExperts._select_experts`|prepare 后的 hidden/router 行数和 dtype、实际 router 类/选路方法、input_ids、层是否 hash；输出 topk_ids 的 dtype/shape/小整数列表、topk_weights 的 dtype/shape；与 prepare 输出对象/行身份关联。仅凭名为 router_logits 不判断其为分数。|
|`AscendMoERunner._compute_router_logits` / `_apply_router_linear` 或实际模型 `DeepseekV4MoE.forward` 中 F.linear 分支|只记录哪条真实分数生产分支执行、输入输出 dtype/shape/对象及层步关联；接到 prepare 后 _select_experts 的数据链。未执行不替代。第 13 行以后只选择非 hash 且确有分数消费的层。|
|`MoECommMethod.finalize` 及实际 `PrepareAndFinalizeWithMC2.finalize` / `PrepareAndFinalizeWithAll2All.finalize`|输入输出 shape、self.num_tokens、replace_allreduce、reduce_results、padded_hidden_states_shape；记录 gather 是否发生以及裁掉的索引区间，关联 routed_out 与模块最终输出/后续真实消费者。|

## 2. 仅记录实际走到的一条通信路径

**MC2：** `TokenDispatcherWithMC2.get_dispatch_mc2_kwargs` / `.token_dispatch`，以及 `.get_combine_mc_kwargs` / `.token_combine`。记录底层实际 `torch_npu.npu_moe_distribute_dispatch_v2`、`combine_v2` 调用名；输入/输出 shape、topk_ids 整数、group_ep/group_tp 与实际成员、ep/tp world_size/rank、global_bs、expert_shard_type、x_active_mask、expert_tokens_nums_type。dispatch 返回的 expand_x、dynamic_scale、assist_info_for_combine、expert_token_nums、ep_recv_counts、tp_recv_counts、expand_scales 分别记 dtype/shape/对象关联；小整数元数据记录原值，超预算只记录摘要并标该 join 未证明。combine 记录这些元数据是否原样传入、输出行数及到 finalize 的关联。

**FUSED_MC2：** `FusedMC2CommImpl.fused_experts`；其实际分支 `_apply_cann_mega_moe`（并记录 `self.mega_moe` 的 module/qualname/schema）或 `torch.ops._C_ascend.dispatch_ffn_combine`。记录 x/expert_idx/probs 或 topk_ids/topk_weights 的 dtype/shape/对象关联，x_active_mask 的小列表及长度/True 数、group/world_size、输出 shape、expert_tokens shape。记录融合路径实际执行；不要把未调用的 TokenDispatcherWithMC2 方法写成 dispatch/combine 已取证。本窗口不拆融合算子、不试图注入其内部。

**ALLTOALL：** `TokenDispatcherWithAll2AllV.token_dispatch` / `.token_combine`，必要时只读观察 `_dispatch_preprocess`、`_dispatch_postprocess`、`_combine_preprocess`、`_combine_postprocess`。记录实际 `moe_utils.async_all_to_all`、置换/反置换算子名及顺序，input_splits/output_splits、reversed_local_input_permutation_mapping、reversed_global_input_permutation_mapping、hidden_shape/hidden_shape_before_permute、topk_ids/topk_weights dtype/shape。为每个本地 prepare 后行建立有效行标志；本路径没有 mc2_mask，禁止伪造。记录 restore/gather/unpad 后的行归属。

每事件预算：小整数/布尔数组至多 4096 元素，超过仅输出 shape/hash/截断标志；禁止把截断结果当作完整 join。所有大浮点张量只记元数据。若 API getter 不存在，标 MISSING 并记实际版本，不在 hook 中猜字段或改变返回值。

## 3. 两条请求与回传

先 7 token 单请求，再 8 token 单请求；每条保留 request JSON/实际输入 IDs/生成 IDs/finish_reason，按 boot_id → request_id → step_id → layer → rank 串联。预期仅作对照：非 SP、DP1、TP8 且 padded=8 时，7-token prepare 内有 1 个 padding，8-token 无；SP/其他实际值按记录判断，不改配置追求这个结果。

回传：启动差异（应为只加观测）、函数绑定与源码 SHA、逐 rank JSONL、两请求原件、路径/行映射汇总、移除回执及所有文件 SHA256。汇总分别列模块输入/输出、prepare 前后、局部有效行/padding、通信输入输出、finalize 裁剪；未知项明确 NOT_OBSERVED。

健康检查保存 HTTP 状态码、响应头、原始 body 和连接错误；空 body 不解析为 JSON。200 空 body 不算失败；非 200/连接失败单列并按时间与停机记录核对。实际路径若超出三条契约，停止相应取证并回传，不现场改配置强行换路。负责人转交本单；蓝区不直接向黄区发送消息。
