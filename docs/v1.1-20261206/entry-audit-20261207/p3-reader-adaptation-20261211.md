# M1：新镜像读取边界补充

本表来自 w29 的实际调用和对应安装源码；修复候选为 r8e，源码提交 `cda83771`。源码清单、CPU、双镜像安装检查及逐文件对比见 `p3-r8e-candidate-20261211.json`。故障数学、目标清单、状态恢复算法没有变化。

| 边界 | 实际读取 | 不计为读取 | 修复与验证 |
|---|---|---|---|
| `vllm::qwen_gdn_packed_attention_core_norm_with_output` | `mixed_qkvz`、`mixed_ba` 经 `fused_gdn_prepare` 拆分后进入 `_forward_core` | `core_attn_out` 是写入目的地；`layer_name`、`is_prefill` 是控制信息 | 严格核对完整参数集合、安装源码 SHA 和 bool 类型；算子成功返回后才消费 pending 记录 |
| `vllm::unquantized_gemm` | `F.linear(x, weight, bias)` 的真实 weight 参数 | 输入 x、bias、输出 shape 均不能代替权重读取 | 仅把实际 weight 的 storage 与已修改权重集合求交；失败不增加计数；非目标词表 Worker 仍需证明实际读取及未写入 |
| `npu::npu_top_k_top_p` | 实际 logits、k、p；至少有一种筛选参数 | empty_like、copy、record_stream 仍不能证明数值消费 | 核对 V2 调用模块源码和完整 schema 参数；不把该规则当成 V2 噪声注入适配器 |

源码与原件 SHA 在 `p3-w29-discrepancy-review-20261211.json`。新规则只认可对应输入，不按算子名称前缀放行。CPU 覆盖源码不匹配、参数扩展、输出缓冲区排除、无操作筛选、算子失败和权重参数精确匹配。

## r8e 实测与 r8f 的阶段修复

w32 中 GDN packed 输入和 logits top-k/top-p 两项已经通过；LM-head 仍被拒绝，恢复通过。原因不是 GEMM 参数识别，而是观测作用域：新 `model_runner.py` 在 `sample_tokens` 内把 `model.compute_logits` 交给 sampler，旧 daily 包装在该阶段只为 logits 故障开启 `Consumption`。权重投影因此发生在观测范围外。原件及源码位置见 `p3-w32-discrepancy-review-20261211.json`。

r8f（源码提交 `22b61f47`）仅改 daily 控制边界，使采样阶段也观测真实权重算子；有独立 sample 边界时将计数并入同一帧，没有 sample 边界时仍在 execute 结束该帧。CPU 检查新版投影、非词表 owner、旧版不重复计数和无 sample 的 runner。故障数学、严格控制路径及恢复算法不改。实机结果以 w33 的独立审查为准。

## 尚需版本接入的三个入口

- **KV**：r8d 的全实例缓存重置已经在 w26 验证，但新 runner 的实际 `before_free` 屏障尚未接入。本次 row14 在两个 Worker 的 arm 前被 `B3_KV_PAGE_BARRIER_REQUIRED` 拒绝。重置能力不能代替注入时的页生命周期证明。
- **RoPE**：新镜像有效补丁直接读取 cos/sin cache，再调用融合 QKV/mRoPE；旧 `rotary_emb.forward` 入口没有被执行。应在实际 position 使用边界适配，不能把零命中改成成功，也不能将 RoPE 对象记为不存在。
- **采样噪声**：旧 V1 `vllm_ascend.sample` 路径不存在，实际为 V2 categorical 实现。读 logits 的修复不等于噪声原语已适配。需要按既定后续版本接入阶段处理具体 callable、随机数和请求行映射。

以上都保留为当前部署的适配缺口；不整行宣称“不适用”。M0 逐项表保留失败，M1 回溯必须把这些差异列出。后续入口适配通过后另建候选和回执。
