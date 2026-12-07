# M4：0.30 分支契约与接线进度

本页保留初始设计记录；后续运行时接线和验证状态以 `m4-runtime-review-20261207.md` 为准。

M04 的 M1–M3 A2 代表项已完成 8 正例＋1 负例。当前安装候选不变。以下工作在开发树中，尚未进入候选，也没有把 0.30 标为可用或 validated。公开原文的逐文件 SHA 先与已固定下载清单核对，再执行选中的原函数体；CPU 以调用记录器替代 NPU 算子、通信和模型模块，不导入 vLLM。结果见 `m4-source-fixtures-r2.json`：8 项通过。

|路径|已证实的源码行为|接线要求及当前边界|
|---|---|---|
|AscendRMSNorm.forward_oot|无 residual 时调用 npu_rms_norm，并按 bias_loaded 加 bias；有 residual 时调用 npu_add_rms_norm_bias，返回结果与新 residual。|现有 row26 已识别两个 norm 算子名字，不能把此项记成新增支持。仍需核对实际 schema 的别名/写入标记及返回 storage；未知原地写入不能强写旧快照。|
|AscendW8A8DynamicLinearMethod.apply|Tensor 在 apply 内动态量化；PreparedLinearInput 直接取 quantized/scale/output_dtype。scale 为二维时对 q 与 scale squeeze(1)，输出再 unsqueeze(1)。|新增 prepared_linear.py 提供生产到消费的一次性账本：owner、代际、frame、请求、site、对象与存储身份必须相同；不是从整数张量反推原浮点值。尚未接入 prepare/apply 分发。|
|prepare_input_for_overlap|只接受二维输入，真实 npu_dynamic_quant 返回 q/scale，再构造 PreparedLinearInput。|在真实 prepare 返回时登记，apply 时消费；同一对象第二次消费、跨请求/层/代际、数据被覆盖、无生产记录、超预算均拒绝。浮点源和 q/scale 保存字节快照，以兼容没有版本计数器的 inference tensor；上限 256 项、64 MiB，不能静默淘汰。|
|AscendAttentionBackendImpl._reshape_and_cache_pcp|先按 rank-local padded 行数截取，再 gather；进入 canonical reshape_and_cache 时临时设置 gathered slot_mapping 和 num_actual_tokens，finally 恢复原元数据。|不能用外层 local 行号当作写入行号。现有 Engine notice 尚不能证明跨 PCP rank 的全部请求归属；此分支保持 unknown，等待接入真实 gather 顺序、-1 padding 排除及页归属。|
|AscendQwen3_5DecoderLayer.forward|实际 Ascend 补丁可替换上游 decoder；SP 开启时 attention 前 gather、后 reduce-scatter，dense MLP 还有独立 gather/scatter。|不能只审查上游 qwen3_next.py。非 SP 和 SP 分开记录绑定及 tensor 行布局；row26 不允许以 full-attention 输出行直接覆盖不匹配的本地 residual。|
|AscendQwen3NextAttention.forward|multimodal 分支将一维 positions 扩成 3×T，按实际 cache 查表并转成 qkv 的 device/dtype，再送 fused mRoPE；其他模型走另一条 RoPE 路径。|RopeMode 需要与真实分支一致的位置规范化及调用关联。非 multimodal 分支不能因为存在 rotary_emb 就套用 fused mRoPE 契约。|

prepared_linear 的 6 项 CPU 用例覆盖：一次消费、跨 owner/代际/frame/site/请求拒绝、生产后修改拒绝、squeeze 视图、容量/字节上限、inference-mode 张量。该文件目前没有运行时导入者，因此不把这些单测写成产品适配已完成。

下一步依赖：M1–M3 的 M04 A2 代表项已完成；接着把上述入口适配接到独立后续候选。未覆盖分支保留 unknown，增加新契约不修改 rc1。第39行仍不修。
