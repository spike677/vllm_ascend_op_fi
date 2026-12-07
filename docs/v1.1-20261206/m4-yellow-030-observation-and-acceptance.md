# M4/M5：黄区 .87 的 0.30 观测与验收单

用于独立 M 开发实例。rc1 冻结产品、截图服务和原件不改；本单不要求在蓝区 A2 上启动 0.30。M05 为开发候选，源码清单 `a3366580f2b16f3d782bb36b609c920126369b8765139439e75778becede3b15`，wheel SHA `5d142786a8854e8469d424e4b53e9ab103c36f4193f36471f08b0bdb668e91a1`。包与安装回执必须一起校验。没有本环境实测前，状态仍是 available_unvalidated 或 unknown。

## 1. 一次准备齐

复用已有 3193 个 Python 文件比对原件，不重采相同源码。补现场镜像 digest/config ID、驱动/固件/CANN、torch/torch_npu/vLLM/vllm-ascend/插件版本；模型 config、量化制品清单及 SHA；TP/EP/PCP/DCP 配置和实际组成员；实际 Worker 扩展组合、runner/model 类型及包装来源。所有 rank 分别记录，模型目录只读。

用本环境安装目录生成 installed-identity.json；原有软件包与候选 wheel 分别记录身份。清除源码 PYTHONPATH，按 m-environment-usage-20261207.md 执行 m_preflight.py。验证请求清单固定 seed 42、temperature 0、4 个生成 token，每阶段上限 120 秒，文本/B8/视觉/8K/通信各配实际输入；8K 必须是已分词的 4097–8184 个 token，视觉带真实图像，B8 八条请求一次提交。原文和 SHA 随回传保留。

## 2. 精确观测点

不得仅凭类名或函数文件相同认定实际执行。下表的运行时事实需在 Worker 当前实例上取得；字段缺失则记 NOT_OBSERVED，不补猜测值。观察只保存形状/标量/哈希及绑定信息，避免复制模型权重。

|路径与入口|每个 rank 记录|通过或停止条件|
|---|---|---|
|vllm_ascend.ops.layernorm.AscendRMSNorm.forward_oot|真实绑定函数、源码 SHA、bias_loaded、是否带 residual；实际 _C_ascend::npu_add_rms_norm_bias schema；输入/输出 shape、dtype、storage 指针和 alias 关系|实际 schema 不写输入、输出不别名旧 residual，真实 consumer 已读后才恢复。否则该项停止，不强写快照。|
|vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.AscendW8A8DynamicLinearMethod.prepare_input_for_overlap → apply|同一层/对象、owner、generation、scheduler frame/request IDs；producer 输入 shape/dtype、PreparedLinearInput 完整类名、q/scale shape/dtype/storage；实际 QMM 的 x1/pertoken_scale 对应关系；生产与消费 stream ID、调用顺序|返回对象必须由本次真实 producer 生成，当前 QMM 只消费一次；不能从 q 反推浮点源。未观察到 producer 或走直接 fused 算子，不能报本分支通过。|
|shared_experts.py：prepare_for_router_overlap、enqueue_gate_up_after_router、_prepare_linear_input_for_overlap|选中的 MLP path、multistream_overlap、实际调用的 scheme、两个阶段 stream ID 与 event wait 顺序|本候选支持 registered linear 的 scheme-owned Prepared 路径；A8_INT_FUSED/A8_MXFP_FUSED 另记未覆盖。|
|AscendAttentionBackendImpl._reshape_and_cache_pcp → reshape_and_cache|pcp_enabled、PCP 组成员、pcp_local_num_input_tokens、local/gather 后 K/V 行数、实际 slot_mapping、num_actual_tokens、请求/页归属和 padding 排除依据|PCP 非 1 的完整行归属尚未接线，本候选对应项保持 unknown，不开启；只读观测可回传供后续适配。|
|patch_qwen3_5.AscendQwen3_5DecoderLayer.forward|真实 patch 绑定；layer_type、use_attn_reduce_scatter_for_moe；attention 前后以及 residual 行数、gather/scatter 组及顺序|非 SP 才适用当前 Native 行映射；SP 行归属缺证保持 unknown。|
|patch_qwen3_5.AscendQwen3NextAttention.forward|config.model_type、mrope_section、positions 的原始/规范化 shape；cache 与 cos_sin 的 dtype/device/shape；实际 fused mRoPE consumer|qwen3_5 multimodal 分支的一维 positions 按原实现展开 3×T。非 multimodal 分支不得套用该契约。|

M05 的 list/show 能导出目录、目标和源码/绑定审查结果；其控制回执未单独保存上述全部逐调用原件。不要把控制回执摘要当成 stream、PCP 页映射或 fused 分支的完整观测。缺字段时先补只读观测，未覆盖分支不做注入试验。

## 3. 按公开名执行

用实际服务对应的 DCAT_B3_PORT 和证据目录。正式 ELF 的 Y1 规则未到，本次从已验证的 registry 入口执行，不改 CFE 规则。下面动作按序逐项做，前一步失败就进入第 4 节，不连续强行执行：

```sh
dcatpfi-b3-registry list
dcatpfi-b3-registry show quant.saturation
dcatpfi-b3-registry enable quant.saturation
# exit 0 后，用同一实例发送已固定的业务请求，保存完整请求/响应和请求 ID。
dcatpfi-b3-registry status quant.saturation
dcatpfi-b3-registry disable quant.saturation
# 再发送相同业务请求，比较完整 logits/回答，保存全 rank audit 与 readiness。
```

先做 norm.output_gain、quant.saturation 和 kv.key_quant.int4.token_post，再做其余六个量化 handler：quant.activation_requant、quant.rounding_bias、quant.scale_overestimate、quant.scale_transfer_corruption、quant.requant_path、quant.batch_scale_crowding；随后 rope.position_row_swap 和当前实例确实支持的 pre-RoPE/长输入项。先看各项实际状态，unknown/unavailable 只记录原因。第 39 行不修、不豁免。

Native 四项为 projection.input_buffer_swap、attention.destination_misdirect、kv.tail_corruption、comm.allreduce_quant.native。先独立解包 M5 环境组合包，逐个核对库 SHA、实际动态依赖、dlopen/dlsym，再按各自 schema/布局和消费契约执行；不把公开 A3 镜像的无设备结果替代 .87 实测。Prepared input 或 SP 下未适配的 Native 分支仍停止。

每项正例：本次 owner/代际/请求/帧一致；所有实际目标 applied=consumed、failed=0；效果如实记录（回答或完整 logits 的变化，不能以效果代替消费）；标准 clean 后相同请求的完整 logits 和回答逐位恢复；全 rank audit 归零、readiness 可用。每种实际分支分别列结果，不将某一分支成功推及其他分支。

## 4. 负例与失败处理

至少一项“目标存在但本请求不经过”的零命中负例：例如视觉能力使用无图请求。应自动 clean；恢复证明和全 rank 审计齐全才可 exit 4，随后普通请求正常完成。另核对单 rank 拒绝、启动清单缺件/错 SHA、未知源码契约；原有 CPU 证据不能冒充现场实测。

exit 4 且未改动或已证明恢复：记录首个原因，可继续独立项。exit 5、recovery_required、audit 未归零、readiness 不可用：停止该专用实例的新请求，保留原件并按现有标准清理；不能证明恢复则重启该实例。涉及共享恢复或通信问题时不继续其他项，不主动处理其他服务。

## 5. 一次回传

交回安装/源码/模型/Native/请求清单 SHA、每个 rank 身份和目录 JSON、上表逐分支观测、每项 enable/status/disable 的原始 JSON_FILE、请求及完整 logits 哈希、帧与消费原件、全 rank audit、readiness、Worker stderr（从 bootstrap 到最后 clean）、首个 traceback。附逐项结论和原件总 SHA 清单。未取到的字段明确列缺件；回传后才能审定本环境的 validated 状态，不自动授予 L3。
