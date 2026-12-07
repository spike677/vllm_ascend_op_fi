# 黄区 .87：M4 下一窗口观测单（草稿，等待适配候选）

目前只准备现场观测字段，不要求立即重启或安装。公开 3193 个 Python 文件的一致性证明复用；不要求再传整套源码。这里没有改变 rc1 的 wheel、Native 或 registry。

1. 记录实际镜像 digest、软件/插件版本、模型制品 SHA、TP/EP/PCP/DCP 数量与各组实际成员。固定请求原文、token ID、生成参数与 SHA。记录 Worker PID、rank、启动时刻，避免混用不同实例证据。
2. 模型加载后记录真实 runner、model、attention backend、decoder、norm、量化 scheme 的完整类名/MRO。检查被调方法的 `__self__`、`__func__`、源码路径和 SHA；CustomOp 同时记录实际 `_forward_method`。类名相同不能代替函数身份核对。
3. 不改调度配置，各发一条短文本、带图请求；已配置 PCP/SP 时保留其实际值。用同一 request_id、执行 sequence、层名关联下表。只观察现有调用，不额外调用 collective、不重放算子，不进行故障写入。

|入口|至少记录的字段|判断与下一步|
|---|---|---|
|AscendW8A8DynamicLinearMethod.prepare_input_for_overlap / apply|prepare 是否实际调用；原输入、q、scale 的 shape/dtype/stride/storage 标识；Prepared 对象标识、output_dtype；apply 中 squeeze 前后；实际 QMM 参数映射。|证明同一步、同一 site、同一请求的真实生产与消费。没有 prepare 记录时，不为需要原浮点源的量化故障建立关联。|
|AscendAttentionBackendImpl._reshape_and_cache_pcp 与 reshape_and_cache|外层 local 行数、pcp_local_num_input_tokens、num_decode_tokens、decode-sharded 开关；gather 前后 shape；进入 canonical writer 时的 num_actual_tokens 和完整有界 slot_mapping；-1 padding；PCP 成员与行来源。|模块边界行数不足以证明写入归属。必须把有效 gathered 行映射到请求、逻辑 token、分配页和物理槽；缺项保持 unknown。|
|AscendQwen3_5DecoderLayer.forward|实际类和补丁函数；use_attn_reduce_scatter_for_moe、layer_scale；attention 前后及 post_attention_layernorm 前 residual 的 shape/stride；SP gather/scatter 前后行数。|确认 FIA 与 residual 的有效行是否一致；不匹配时写入前拒绝，不截断或补齐。|
|AscendRMSNorm.forward_oot 的真实算子|实际 npu_rms_norm / npu_add_rms_norm_bias；完整 schema、输入/输出别名、bias_loaded、bias shape；residual 返回 storage 与输入是否相同。|未知合法原地写入禁止旧字节恢复。CPU 替身的非别名结果不代表现场算子。|
|AscendQwen3NextAttention.forward / fused mRoPE|_uses_multimodal_rope 结果；原 positions 的 ndim/shape；实际三平面位置；cos_sin cache 的 shape/dtype及 lookup 摘要；fused 调用参数；输出 key 到 writer 的关联。|分别覆盖一维文本位置与三平面视觉位置；若走普通 RoPE，记录分支，不套用 fused 契约。|

原件应有逐 rank JSON、Worker stderr/traceback（如有）、原始日志和 SHA 清单。超过观测预算时整项标“证据不完整”，不能截断后判通过。安装新观测扩展才需要在计划窗口重启；已经有这些观测接口时可同进程读取。正式注入要等适配候选及对应无设备预检，不直接在冻结 rc1 上补代码。
