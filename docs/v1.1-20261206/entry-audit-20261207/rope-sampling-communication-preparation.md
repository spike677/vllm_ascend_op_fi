# B批后续入口准备（未绑定、未实测）

顺序仍为C10 → C13–C15 → C22 → C24。当前ca23修复后的logits组尚在运行，不能提前计入通过。

C13：ca21 parameter-baseline原件观察到完整schema：

```
vllm::triton_split_qkv_rmsnorm_mrope(Tensor qkv, Tensor q_weight, Tensor k_weight, Tensor cos_sin, SymInt num_q_heads, SymInt num_kv_heads, SymInt head_size, float eps, SymInt[] mrope_section, bool is_interleaved, SymInt? rope_dim=None, Tensor? q_bias=None, Tensor? k_bias=None, bool has_gate=False) -> (Tensor, Tensor, Tensor, Tensor)
```

该样本qkv=[23,7168]、cos_sin=[3,23,64]，输出Q/G=[23,3072]、K/V=[23,512]。当前原件的scalar参数只保留schema，不能用schema默认值替代本次实际值。下一观测器须记录所有实际options、父模块positions/cos_sin_cache到真实cos_sin输入的关联、当前request/frame和实际全注意力层；故障数学与参数不改。position_clip须真实超过4096的请求，短请求零命中不能通过。

C14：mla_preprocess_prefill/decode的真实Q和KV rotary消费者，Qwen当前不走MLA，不能把C13算成C14。缺该分支现场原件保持unknown。不能以备选算子名推断已适配。

C15：现有pre-RoPE参考路径在RopeMode.pre中，用identity cos/sin重算原算子输出；这是已存在的配方行为，本批不改数学。当前只读capture不能凭C13输入就宣称参考重算和KV写入成立；需专门观测参考生产、同层/同行K写入和恢复。只读重算不得改调用方tensor或增加其他算子重放。

C22：实际随机采样的probs.div_(q)消费；记录真实q及私有替代、业务RNG状态不变、原q不变、全rank请求关联。注意该路径也发生在sample_tokens：ca23当前帧证据修复仅覆盖logits，sampling尚未接入；上卡前必须补该类别的真实CPU采样计数与帧关联测试，不放宽M2_COUNT_FRAME_JOIN_UNPROVEN。

C24：ca21原件观察到vllm::all_reduce(Tensor tensor, str group_name) -> Tensor，输入和输出[23,5120] BF16。下一组必须读取实际TP组成员、local rank、group_name和真实发送边界；TP4/8仅CPU。不能据schema名称将其他group或HCCL Native变体计入通过，Native20/26/41和已冻结实现仍不改。

补充：已在已存档的实际0.26 patch/worker/patch_qwen3_5.py 核对 AscendQwen3NextAttention.forward：从实际positions索引cos_sin_cache，按qkv的device/dtype转换，显式传num_q_heads、num_kv_heads、head_size、eps、mrope_section、is_interleaved、rope_dim、has_gate到原fused算子，然后Q/K/V交真实attention。新增独立rope_contract_observer只读取这次实际options，委托原算子一次；2项CPU检查通过（输入不变、不重放、错误参数拒绝、显式值与默认来源分开）。尚未接Runtime、未绑定C13，不计入A2证据；ca24包不含此准备文件。
