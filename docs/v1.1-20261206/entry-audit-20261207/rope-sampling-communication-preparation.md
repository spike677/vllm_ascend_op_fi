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

## C13 候选 ca26

源清单904ad931bdb5fd90a1cde9f714db9450fbce60f30986978547378014bf86739e。CPU 474项（471通过、3转镜像），镜像无设备474/474通过；视觉ca25通过和独立复核完成后才上卡。新增逻辑在rope_contract_*，runtime只增加观测作用域和对象，入口增加只读start/stop/page及同进程bind。原rope.py、mla_rope.py、primitives.py、Native、配方、名称、参数和帧证据逐字节不变。

实际父模块positions/cache、完整fused schema、全部实参、Q/K/gate几何、同rank同frame请求行、读取的cache值及版本分别核对。只做cache索引对照，不重新运行fused rotary。绑定保留活函数/对象引用和参数几何；修改cache对象或head参数、缺rank、跨rank观察不一致均拒绝或撤销C13。只选择C13分支，不登记C14；C15仍须结合后续真实KV writer/reader/恢复证据，不能以本组替代。

两项各16请求：rope.position_row_swap沿用短请求；rope.position_clip沿用a19封存的4659-token原请求。token序列由同镜像同模型的/tokenize只读接口取得，原响应SHA为0f94b041fd3cc4240568c9891e626c8bdec62963a160beb68782817ff999c551。首条M2的baseline也与c22原件比对，之后故障、恢复完整logits逐位一致、实际消费和双rank审计归零才通过。下一窗口预计最多17/38、40/65，但当前不计入通过或允许数。

控制器空跑也已通过：禁止Popen，未启动服务；原件路径、16条请求、4659 token、text/8k两个验证配置均校验通过。空跑不计为卡位检查或实机通过。

C22源码核对补充：实际0.26 vllm_ascend/sample/sampler.py 的 random_sample 在 global_stream 中建立 q 并按请求generator执行 exponential_，随后 current_stream.wait_stream(global_stream)、q.record_stream(current_stream)，最后 probs.div_(q).argmax(-1)。后续记录须把q生产、流依赖、同次原地division三者联结；不能仅以argmax或采样次数代替division消费。scope在sample_tokens内，控制记录的末尾要覆盖该阶段；ca26尚未修改这一类别的帧闭合行为。

下一上卡候选调整为ca27：产品wheel成员与ca26逐字节相同，只在RoPE两项完成后附加一条a19封存的temperature=1、seed42、4-token只读采样，输出必须等于c22原基线，停止观测并审计归零。其观测结果可为UNKNOWN，不据此绑定C22；取证失败记录，观测器拆除或审计失败则停止窗口。CPU475项（472通过、3转镜像），镜像475/475；控制器禁Popen空跑通过。源清单86e23cd43e1b356e5323c1bcca93eb5a77649d648f3f5eb56034453c41301105。
