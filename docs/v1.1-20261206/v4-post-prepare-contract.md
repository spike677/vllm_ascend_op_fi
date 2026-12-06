# V4 prepare 后行契约与 7-token 原文审查

更新：2026-12-06。只读契约与源码审查，不开放 V4 注入。c22/c23 的产品及队列不因此改变。

## 原文身份与结论

负责人档案：`D:/CodexArchives/20261206/黄区87_V4_7token单请求_MoE行数与padding_原文及B3调整.md`，实际 SHA256 `cbea08f16c4b18e9594ba1814c5e8d2393225cf360a735da4b1050f46023d890`，校验一致。档案列出的五份原件 SHA 已收录；本地收到的是文字，尚未逐份重算黄区五个文件。

7 个 prompt token、生成 1 个 token `[868]`，8 rank 各完成 2 个步骤；层 0、3 的模块边界均记录 scheduler=7、MoE=7、padding=0；dispatch/combine 为 NOT_OBSERVED。它证明模块边界的行数，不证明模块内部 prepare 没有补齐，也不证明实际走 MC2。旧 `[1,4096]→[48,4096]` 仍不可引用为本轮事实。两个步骤分别属于 prefill、decode、MTP 或其他阶段，须用 step/token IDs 证明，不根据生成长度倒推。

原文最后的 `/health` 空响应仅能说明脚本不应无条件解析 JSON。HTTP 200 + 空 body 可以是正常健康响应；没有 HTTP 状态码/连接错误/时间顺序，不能断言由服务停止引起。容器 stop=0、已释放卡位照原文记录。

## 源码核对与必要修正

公开参照提交 `c09d3e20b9c45c80b34ae3781440d90904a44023`，v0.30.0 公共 Python 全树 3193 个文件已按黄区摘要核对一致；额外生成 TBE 身份仍单列，不包含在该结论中。

|定位（相对 vllm_ascend）|核对结果|
|---|---|
|device/hardware_profile.py:301|A3 使用 FUSED_OR_CAPACITY，判断正确。|
|ascend_forward_context.py:318、388|策略分支为 mega MoE / fused flag+EP≤32 → FUSED_MC2；容量内 → MC2；超容量 → ALLTOALL。但总入口先处理 EP 未启用/EP=1 → ALLGATHER，以及 LoRA+EP → ALLTOALL。不能只看硬件名决定实际路径。|
|ascend_forward_context.py:226|MC2 的 padded_num_tokens 为 ceil(max_tokens_across_dp/TP)*TP；mask 前 num_actual_tokens 为 True，其余为 False。必须记录当前步实际值。|
|ops/fused_moe/prepare_finalize.py:252|MC2：replace_allreduce=False 时补全局目标再按 TP 切分；True 时输入已分片，先取本 rank 的 mask，只补本地到 padded_num_tokens/TP，不再切一次。档案把两个分支合成一句，需要修正。|
|同文件:129|All2All：False 时仅在 n<TP 时补到 TP，再 tensor_split；不是对任意 n 补到 TP 倍数。True 跳过补齐和切分。返回 mc2_mask=None，不能强制要求 MC2 mask。|
|ops/fused_moe/routed_experts.py:692、717、732、778|真实顺序为 prepare → 取输出 hidden/router/mask → _select_experts → quant_method.apply → finalize。第 13 行的候选是 prepare 后、选择前的真实浮点分数。|
|ops/fused_moe/moe_comm_method.py:289、562|FUSED_MC2 用相同 MC2 prepare，但执行融合 mega_moe 或 _C_ascend.dispatch_ffn_combine；不能假定 TokenDispatcherWithMC2 的两个 Python 方法执行过。|

在 DP1、TP8、非 SP 分支、实际 padded_num_tokens=8 的条件下，7 行会补 1 行，各 TP rank 1 行、rank7 为无效行。这是条件推导，现场目前未证实。SP 分支可能在更早处已补齐，必须记录上游行 join。

## 三条路径分别约束

共同键：实例 boot_id、执行 step_id、request/token 行 join、层名、rank、实际 TP/EP 成员、通信类型及对象/函数身份。所有输入必须属于同一步同一层；padding 的判定来自 mask/行映射，不能根据张量内容为 0 判定。

|实际路径|prepare 后有效行|第 13 行 router 量化噪声|公共 8 combine 输出行|
|---|---|---|---|
|MC2|读取返回的本地 mc2_mask，长度须等于本地 hidden/router 行数，False 行排除；验证真实 dispatch/combine 消费的 mask，global_bs 等分支另记。|只在已证明是真实浮点分数且被 _select_experts 消费的点改写；hash 层或 hidden 冒充 router_logits 不适用。|独立 dispatch_v2/combine_v2 候选；必须把整数 topk_ids、assist_info、收发计数与本地输入行连到 combine 输出，再证明 finalize/后续消费者。只有输入映射不通过。|
|FUSED_MC2|同 MC2；再记录融合算子实际 x_active_mask（含 bool→int8 转换）与本地 mask 的一致性。|选择仍在融合专家算子之前；具备真实分数/选择消费证据后可单独适配。融合本身不自动阻止第 13 行。|当前没有独立 dispatch→combine 中间挂钩契约。融合输出可观测，但不得冒充内部 combine 事件；缺内部语义/可观测点时公共 8 不适用，保持 COMBINE_OUTPUT_ROW_JOIN_UNPROVEN。|
|ALLTOALL|mc2_mask=None；从原始 n、实际 tensor_split 分区和 TP rank 导出行有效性并和 request/token join 交叉核对；SP 分支须接上游真实行 join。|同样在 prepare 后真实浮点分数/选择前，依据本路径有效行集合排除 padding。|TokenDispatcherWithAll2AllV 的两级 permutation、input/output splits、逆映射、topk_weights 和恢复 shape 是必要链；不能套用 MC2 assist_info 契约。|

实现草案：`fault_injection/b3/v4_moe_contract.py`，纯 CPU 元数据校验；`model_plugins.py` 改为 post-prepare 候选并要求实际通信路径证据。三路径都不授予资格、不安装 hook。未知路径（包括 ALLGATHER）直接待单独契约，不能归入上面任一条。

下一窗口执行单见 [v4-next-window-observation.md](v4-next-window-observation.md)。7/8 token 观测只决定路径和 padding 语义，不补替公共 8 的真实 combine 输出关联或第 13 行完整效果/恢复证据。
