# M2 执行记录

基线产品 `22b61f47`，本轮产品提交 `7eff24a3a0e5e72b0debeef775f895190fef37c9`，分支 `codex/blue-v11-p3-20261210`。这是开发候选，尚未完成 M2，不打标签、不切换 LATEST、不登记 L3。

## M2-A：规则与绑定

新增的组件注册表由 M1 输入及其 SHA 编译，包含两个镜像的 17 个角色、共 27 份组件协议。已有 RoleBinder 负责选点和去重；注册表核对实际模型类、组件类、选中的 callable、quant_method 和源码。原有 provider 继续检查动态形状、分支、消费者和恢复。未知实现拒绝该项。

按负责人确认，以当前候选的实际观测依赖分类，不凑历史 85 个文件：23 个入口及其静态依赖、直接测试共 189 个文件（r4 新增一个槽位访问依赖）。分类为框架事实 22、执行证明 36、诊断或共享辅助 102、开发测试 29。详见 `m2-observer-classification-20261211.json`。静态 import 可达不等于 hook 正在运行，没有删除这些文件；日常绑定不再以量化轨迹或结构相似性替代已审定角色。

`reviewed_component_readers.py`、`runner_control.py`、`request_state_reset.py`、`daily_recovery.py` 与 r8f 基线逐字节一致。逐文件证明及候选清单见 `p3-core-m2b-r1-20261211-identity.json`。

## 已完成验证

|候选/窗口|结果|范围|
|---|---|---|
|M2-A r1 / w34|Norm、矩阵累加通过；LM-head 拒绝|继承的 vocab 源码未列入规则，已在新候选补齐；原件保留|
|M2-A r2 CPU|902 项，零失败，4 项留给镜像依赖环境|源码清单 `67abadeb…`|
|M2-A r2 / w35|6 个角色全部通过并独立复审|新镜像 + Qwen3.8：量化、LM-head、Norm、矩阵累加、激活精度、logits；窗口关闭、隔离撤销|
|M2-B r1 CPU|908 项，零失败，4 项留给镜像依赖环境|源码清单 `4b3aeaff…`|
|M2-B r1 双镜像无设备安装|每镜像基础 17 项 + P3 89 项，零失败、零跳过|只从安装目录导入|
|w36 / w37|启动前工具拒绝，未加载模型|分别为历史清单元数据字段不齐、误用了产品不接受的 profile 名；已修工具，未放宽产品门禁|

w35 与早期静态目标参考的六个 rank 行差异逐项保留：V2 采样拒绝、通信入口新增 `@tp`，以及矩阵累加目标不含视觉塔。矩阵累加的每 rank 176 个目标与 r8f 的 w33 完全相同，不能把早期参考的 231 个目标当成本轮减少了覆盖。

## M2-B：定向验证

新 KV 适配仅增加软件栈源码选择和缓存组结构读取，继续使用已有请求代际、独占块、全部 rank 确认与 before-free 字节恢复屏障。实际分配块大小来自 FullAttentionSpec，不使用算子块大小代替。契约采集模式仍沿用原有准入；本次验证日常 P3 路径。

RoPE 更正见 `m2-rope-correction-20261211.md`。复测使用已有封存 8K token 请求（原 tokenize 回执 SHA `0f94b041fd3cc4240568c9891e626c8bdec62963a160beb68782817ff999c551`），启动后再核对实际 tokenizer、4096 阈值和上下文范围，使用既有 `8k` profile。

V2 categorical 的 uniform 噪声在 Triton 内部产生，当前 Python 层没有可替换噪声操作数。产品明确返回 `B3_V2_SAMPLER_NO_PYTHON_NOISE_OPERAND`，不以 logits 或 seed 修改代替。仍需本轮实际 Worker 拒绝及清理回执，不能记为已实现噪声注入。

w38 已独立复审：8K RoPE、TP 通信通过；KV 在改写前被 `B3_KV_PAGE_BARRIER_REQUIRED` 拒绝，两 rank 无状态改动、审计归零。启动漏掉了同步调度选项，新镜像默认的异步 step 绕过本轮同步屏障。已在工具中将 KV 窗口的 `DCAT_B3_KV_ENGINE=1` 和 `--no-async-scheduling` 配对，未放宽产品门禁。

V2 sampler 还暴露出注册表只寻找 `forward` 的诊断缺口。产品提交 `89efed777a1e53b973523cab36c71fc4c04942e3` 增加其实际 `__call__/sample` 的静态声明，仍拒绝无 Python 噪声操作数。候选 M2-B r2：909 项 CPU，零失败、4 项镜像依赖跳过；双镜像各基础 17 项 + P3 90 项全部通过。源码清单 `f910372f…`，完整身份见 `p3-core-m2b-r2-20261211-identity.json`。

w39 已关闭并完成独立复审：九个代表入口中七项通过，KV 与 V2 采样明确拒绝。KV 在两个 rank 上均为改写前的 `B3_KV_WARMUP_CONTIGUOUS_BFLOAT16_REQUIRED`，审计归零；采样明确为 `B3_V2_SAMPLER_NO_PYTHON_NOISE_OPERAND`，没有替换为 logits 或 seed 故障。原件与逐项结论见 `p3-w39-independent-review-20261211.json`。

其中矩阵累加的 GDN `linear_attn.in_proj_qkvz/in_proj_ba` 位置有逐站点应用与实际消费记录，每站点 4 次、失败 0；不能把“矩阵累加”概括成只验证了普通 MLP。

新 Runner 的 `attn_utils._reshape_combined_attention_kv_cache` 在同一物理页放置 K/V 并保留 padding，K 的块间 stride 不连续。新增 `kv_slot_access` 按块号和块内 token 读写，限定到审定的新 Runner 源码及 `b3.row14.key_integer_quant.token_post`，不放宽 Native、misdirect 或其他 KV 路线。恢复仍校验请求代际、页归属、真实消费与逐位字节；不覆盖 V/padding。旧连续缓存保留原有 view/index_copy 路径。

M2-B r3 的 CPU 门禁主动拦下七项源码身份检查：ledger 文件变化后，C21 的依赖清单仍固定旧 SHA。已审查并更新 ledger 及新增 slot-access 函数的精确依赖身份，没有跳过源码校验。r3 未打包、未上机。r4 完整 CPU 914 项，零失败，4 项镜像依赖检查留给无设备环境；源码清单 `86fa500e21d78974a1b9350012c7a9e7d069fb86b776d640906d6d74ca0a7cbb`。新增 CPU 用例覆盖跨 kernel-block 的恢复、V/padding 的后续合法写入保留、映射/归属/代际/消费者错误拒绝和真实缓存绑定校验。

w40 已关闭：r2 的 0.26 九项中七项通过，激活类名和继承 sampler 源码漏项已由 r5 修复。w41 使用 r4 验证新 KV 与 logits，两项通过且独立复审完成。r5 CPU 915 项、两个镜像各基础 17 + P3 96 项通过；当前 w42 用 r5 开始旧镜像角色回归，随后同候选新镜像。M3/M4 尚未进入本轮实机。

执行顺序以 PLAN v1.3 为准：M2-G 与 CPU 三模型对照并行，M2-G 收尾后 M3。V2 categorical 第24行明确记为未实现、需要设备侧入口。

## M2-G 最终同候选回归

候选 `p3-core-m3-r2-20261211`，源码提交 `63630858`，源码清单 `b1b6805fd114183d15fb0f20dbe6736f6961e65a1ef9c380872c7a4f4989dffc`。

|窗口|镜像与模型|结果|原件包 SHA256|
|---|---|---|---|
|w45|新镜像 + Qwen3.8|16 角色通过；V2 categorical 噪声明确拒绝|cec8ddc33733de56cfe4515d0e158a2c4a83e83083fe5f725ad402039e1c0f81|
|w46|0.26 + Qwen3.8|17/17 角色通过|55ab57b81aeb4e53cfb44fca0dda829f30ce51fe4bfb9f90bc387f72d3001f5c|

两窗均已关闭、撤销隔离、审计归零，逐项独立复核见 `p3-w45-independent-review-20261211.json`、`p3-w46-independent-review-20261211.json`。早期权重 RPC 超时及修复前失败原件保留，不以补测覆盖。结论限定角色代表和此候选，不能据此登记全部 65 个公开名。

M3 已从 w47 开始执行实际 Qwen4 模型，优先共享 DQ。限制范围审计的新代码不在上述候选中，另做候选及验证。
