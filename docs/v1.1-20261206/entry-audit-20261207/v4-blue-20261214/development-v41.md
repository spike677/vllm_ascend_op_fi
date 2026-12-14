# v41 源码与适配任务

完整配置 {'num_hidden_layers': 40, 'hidden_size': 5120, 'num_hash_layers': None, 'n_routed_experts': 384, 'sliding_window': 128}。量化描述共 187079 项。wo_b 权重 {'FLOAT': 43}。四层小样仅提供候选，调用次数不能证明目标张量被读。

分批次顺序见表。仅 A3 专属路径、TP8 实机、真实权重与闭源差异留现场。V4.1 的哈希层数从运行时解析，缺值不得默认 0。视觉分支以实际算子判断。

|行|拟破坏关系 / 候选 → 消费者|蓝区源码位置|复用及开发|触发|当前状态|现场边界|
|---:|---|---|---|---|---|---|
|23|矩阵乘内部溢出导致非有限输出 · 末层真实 down projection 最后有效行 → 下游 MoE 合并或残差|models/deepseek_v41/model.py:147 DeepseekV41MLP.forward → ops/fused_moe/moe_comm_method.py:196 MoECommMethod._apply_mlp|nonfinite_row · 只改投影输出最后有效行，禁止直接改整个 MoE 返回|单序列无 padding，预先记录末层|源码定位，待验证目标边界|完整末层与 A3 融合边界|
|22|位置编码读取错误行 · 位置索引与 cos/sin → 局部旋转算子|attention/dsa_v41.py:342 _apply_rotary|wrong_row · 读写只限当前行和有效位置，保留 inverse 区分|prefill 与 decode|源码定位，待验证目标边界|真实长序列|
|6|cos/sin 读取错误行 · KV 旋转前 cos/sin 行 → 局部旋转算子|attention/dsa_v41.py:342 _apply_rotary|错行索引 · 对齐位置和有效 token，核对读入行|错行用两种位置，截断另用 8192 上限并覆盖 4095/4096/4097|源码定位，待验证目标边界|真实长请求|
|24|采样指数噪声偏差 · 指数噪声 q → probs.div_(q).argmax|sample/sampler.py:18 random_sample|采样扰动 · 在采样父函数内跟踪 exponential_，核验 RNG 和流同步|temperature=1，固定 seed，禁止 greedy|测试请求未触发随机采样|A3 采样特化|
|13|router 量化噪声改变路由 · 非哈希层 gate.weight 与 router_logits → 专家选择及 token_dispatch|models/deepseek_v41/model.py:265 DeepseekV41MoE.forward → ops/fused_moe/moe_comm_method.py:136 MoECommMethod.fused_experts|量化噪声 · MoE 父模块直接观察 F.linear，排除内部路由和哈希层，核对 top-k 到 dispatch|以实际 config.num_hash_layers 和父模块 hash 双重核验|源码定位，待验证目标边界|A3 选择与 EP8 分发|
|2|持久权重重量化或参数扰动 · wo_b.weight → 输出投影 GEMM|attention/dsa_v41.py:483 _project_output → attention/dsa_v1.py:2501 _forward_o_proj|权重快照 · 核验真实格式及预打包副本，跟踪权重读取并恢复|单序列 prefill|源码定位，待验证目标边界|真实权重布局|
|21|权重 scale 持久损坏 · layers.2.attn.indexer.wq_b.weight_scale，排除 FLOAT wo_b → npu_quant_matmul|quantization/methods/w8a8/w8a8_dynamic.py:104 AscendW8A8DynamicLinearMethod.apply|scale 快照 · 核对运行时 scale 地址与 QMM 第三实参，同步检查 FP32 副本是否被用到|预热后 prefill|源码定位，待验证目标边界|真实参数制品|
|3|SwiGLU/gate 数值精度分歧 · gate_up 分离后的激活 → down_proj 或融合第二次 GEMM|models/deepseek_v41/model.py:147 DeepseekV41MLP.forward → ops/fused_moe/moe_comm_method.py:196 MoECommMethod._apply_mlp|尾数截断 · 先识别共享专家与路由专家，融合边界不能按独立模块授予|共享专家和路由专家各一请求|源码定位，待验证目标边界|A3 融合专家路径|
|10|批共享 scale 导致分辨率拥挤 · 逐请求 scale → 真实量化 GEMM|attention/dsa_v1.py:2501 _forward_o_proj → attention/dsa_v1.py:2679 _mla_prolog_single_stream|批共享尺度 · 同一步至少两个不同请求，逐行对齐历史尺度|max_num_seqs≥2，异幅批请求|部署配置未启用多序列|真实输入分布|
|38|TP 通信量化误差 · HCCL 实参和通信组 → Native 集合通信读取|distributed/device_communicators/pyhccl.py:140 PyHcclCommunicator.all_reduce → distributed/device_communicators/pyhccl_wrapper.py:230 HCCLLibrary.hcclAllReduce|通信入口对照 · 候选分支，核实实际 backend。hccl_quant.cpp:76，核对 send/recv、count、dtype、op、comm、stream、组和预加载 SHA|TP2 all-reduce|源码定位，待验证目标边界|A3 TP8/EP8|
|14|旋转后 K cache 精度损失 · 旋转后 KV 的有效 K 段 → 真实稀疏 Attention|attention/dsa_v41.py:378 _project_kv → attention/dsa_v41.py:348 _write_swa_cache → attention/dsa_v41.py:664 _forward_attention|WindowKV 页租约 · SWA 先核对 K/V 是否共享，禁止把联合向量当独立 K，后验压缩缓存|跨块 prefill 加 decode，禁前缀复用|源码定位，待验证目标边界|真实共享布局|
|40|KV 更新写入错误槽位 · slot_mapping、页号与源槽旧字节 → 稀疏 Attention 读取|attention/dsa_v41.py:378 _project_kv → attention/dsa_v41.py:348 _write_swa_cache → attention/dsa_v41.py:664 _forward_attention|WindowKV · 先做块内错槽，再验跨块，只写请求独占页，校验两槽字节|跨块请求，禁前缀复用|测试请求未触发跨块写入|蓝区继续核对|
|41|KV 缓存尾列扰动（D032） · 41.tail_column 的 KV 尾列 → 稀疏读取|attention/dsa_v41.py:378 _project_kv → attention/dsa_v41.py:348 _write_swa_cache → attention/dsa_v41.py:664 _forward_attention|尾列扰动 · D032，定位真实 K 布局末列及独占 slot，读完恢复，旧映射作废|单请求 prefill 后 decode|D032 已指定尾列，待实测|A3 布局核对|
|15|ND 别名写入丢失 · 写回前后的 ND view 与 base → 同存储后续读取|attention/dsa_v41.py:483 _project_output → attention/dsa_v1.py:2501 _forward_o_proj|alias_detach · 先证明自然别名，不制造虚假消费者|含非连续 view 的真实调用|源码定位，待验证目标边界|蓝区继续核对|
|27|与第15行相同的 ND alias 问题 · 复用 15 的 ND 别名 → base 真实读取|attention/dsa_v41.py:483 _project_output → attention/dsa_v1.py:2501 _forward_o_proj|alias_detach · 单独核对别名条件，不能重复计数|同 15|源码定位，待验证目标边界|蓝区继续核对|
|26|attention 输出写到错误目的区 · attention 输出与目标 residual → 下一层残差读取|attention/dsa_v41.py:483 _project_output → attention/dsa_v1.py:2501 _forward_o_proj|目的区替换 · 核对输出和 residual 地址，不等同于原始 FIA 指针错误|独占单序列|源码定位，待验证目标边界|A3 写回路径|
|20|输入缓冲区错用；历史也列视觉操作数精度变体 · wo_b 真实激活输入 → 量化或浮点投影|attention/dsa_v41.py:483 _project_output → attention/dsa_v1.py:2501 _forward_o_proj|buffer_substitute · 只换输入，明确指针、有效行和生命周期|两段激活，禁止跨请求|源码定位，待验证目标边界|真实激活布局|
|8|有效激活行被 padding/零行替换 · CP gather 后有效激活行 → 逆排列后的下游投影|attention/context_parallel/dsa_v41_cp.py:335 _gather_and_restore_hidden_states|行替换 · 按 CP 组、请求与有效行逆映射排除 padding，EP combine 单列|PCP>1，异长请求，取 restore 索引|部署配置未启用 CP|TP8 切分核对|
|28|attention softmax 分母重放错误 · softmax 分母贡献 → 稀疏 Attention 归一化|attention/dsa_v41.py:664 _forward_attention|分母重放参考 · 确认 TND 真实归一化点，输出缩放仅代理|跨块、非均匀 attention|源码定位，待验证目标边界|A3 内核归一化|
|33|paged decode 累加故障 · 首 decode 分区及 S2 → 分区输出合并|attention/dsa_v41.py:664 _forward_attention|Source105 参考 · 重新证实当前内核、ABI、形状与分区，禁止搬用老 tiling|首 decode 与多块 KV|源码定位，待验证目标边界|实际 A3 内核|
|34|图融合相关错误的有限精度代理 · 特定形状矩阵乘与加法 → 后续投影|attention/dsa_v41.py:483 _project_output → attention/dsa_v1.py:2501 _forward_o_proj|split-K 仅作代理 · 同形状开关融合做对照并记录真实执行路径|命中原始 shape|部署配置未启用图模式|真实融合实现|
|35|分母重放相关的错误输出 · 复用 28 的分母贡献 → 稀疏 Attention 输出|attention/dsa_v41.py:664 _forward_attention|分母重放 · 先核对与 28 对应关系|同 28|源码定位，待验证目标边界|蓝区继续核对|
|39|矩阵乘累加范围异常 · 矩阵乘内部累加值 → 下游真实数值算子|attention/dsa_v1.py:2501 _forward_o_proj → attention/dsa_v1.py:2679 _mla_prolog_single_stream|有限范围替换 · 验证乘加内部范围，对照输入和输出，保留溢出边界|高幅值输入，保持正常基线|源码定位，待验证目标边界|A3 融合 GEMM|
|16|卷积计算精度降低 · 588 维 patch 的 Linear 计算 → ViT 首个 block|../vllm/models/deepseek_v41/common/mm_preprocess.py:121 load_image → models/deepseek_v41/vl_model.py:117 AscendDeepseekV41ForCausalLM._encode_image → models/deepseek_v41/vision.py:102 DeepseekV41ViT.forward → models/deepseek_v41/vision.py:36 DeepseekV41PatchEmbed.forward|低精度原语 · 卷积计算需另建投影精度代理|图像限额 1，保留视觉塔，非整倍边长 RGB 图片|部署配置未启用，未验证|蓝区继续核对|
|17|卷积空间 padding 错误 · ImageOps.pad 边缘 → 归一化与切块|../vllm/models/deepseek_v41/common/mm_preprocess.py:121 load_image → models/deepseek_v41/vl_model.py:117 AscendDeepseekV41ForCausalLM._encode_image → models/deepseek_v41/vision.py:102 DeepseekV41ViT.forward → models/deepseek_v41/vision.py:36 DeepseekV41PatchEmbed.forward|边缘映射 · 卷积 padding 机理不适用，图像补边另列代理|图像限额 1，保留视觉塔，非整倍边长 RGB 图片|部署配置未启用，未验证|蓝区继续核对|
|32|卷积输入/计算精度错误 · flatten 前 BF16 patches → patch_embed.proj|../vllm/models/deepseek_v41/common/mm_preprocess.py:121 load_image → models/deepseek_v41/vl_model.py:117 AscendDeepseekV41ForCausalLM._encode_image → models/deepseek_v41/vision.py:102 DeepseekV41ViT.forward → models/deepseek_v41/vision.py:36 DeepseekV41PatchEmbed.forward|输入量化原语 · 输入量化可复用，卷积计算只能另列代理|图像限额 1，保留视觉塔，非整倍边长 RGB 图片|部署配置未启用，未验证|蓝区继续核对|
