# DemonCAT 推理精度与现象故障注入：双线架构、Tensor 数据流与 41 条机理逐条说明

**产品版本**：`0.5.0.dev2026123104`（v6.0 正式收官版）　|　**交付形态**：单一纯 Python wheel + 5 份正式模型清单 + 54 个宿主 `pfi_*` 故障段（162 条控制动作）

本文面向推理引擎研发、算子精度定位与测试验收团队，系统阐述 DemonCATPFI 在 `vLLM` 与 `vllm_ascend` 原生服务栈上的**双线架构边界、核心子系统 Tensor 数据流、精确注入点与首读者消费链路、停注还原判据，以及 1–41 条标准故障机理的逐条数学变换与工程实现**。阅读本文不需要预先熟悉 DemonCAT 内部模块名：第 1 章从一次标准大模型推理请求的 Tensor 流动出发建立全局坐标；第 2～3 章交代软件栈介入边界、三层解耦契约与 18 个语义角色（`Role`）；第 4～5 章深入拆解动态量化、跨步状态池、Attention Tiling、MoE 跨卡通信、多模态视觉补丁、持久权重零快照流式恢复及五份正式模型清单；第 6 章与附录 A/B 给出全部 1–41 条标准机理与 54 个宿主 `pfi_*` 故障段的逐项手算公式、张量形状、首读者与还原证明。

> **核心规模与设计基线速览**
> - **双线正交架构**：**通用现象线（Effects，8 项 `effect.*`）**固定在采样边界（`Sampler` 前）改写每步私有 `logits [S, V]` 副本，与层内算子解耦，兼容 `ACLGraph` 与 `MTP / DFlash / DSpark` 线性投机解码；**精准机理线（Precision，35 条在线主行 / 45 个规范操作 / 46 个宿主精准段）**深入模型层内 18 个语义角色（`Role`）改写特定算子的真实输入、持久参数、缓存页槽或归约部分和，并核验下游首读者真实消费。
> - **41 条标准故障全集定界**：**35 条进程内推理算子机理 100% 在线化**（其中 **8 条原机理一致**、**25 条算子边界等价近似**、**2 条输出效果代理** `#26, #28`），其余 **6 条（`#1, #4, #5, #25, #29, #36`）**明确划归离线配置校准、异构芯片格式或跨机集合通信独立验证范畴，绝不以输出扰动冒充底层机理。
> - **原生多前端与零残留恢复**：完整支持原生 `--api-server-count 1..N` 单/多 API 前端并发接入与全体 `DP EngineCore` 步边界排空；临时算子与跨步缓存严格按**本秩写前底本 `0 ULP` 逐字节还原**并清理前缀/视觉编码缓存；持久权重项（`#2, #12, #21`）采用**零内存快照（`snapshot_bytes=0`）`64 KiB` 流式原址写入**，停注优先调用框架原生 `reload_weights()` 在线恢复，不支持在线重载的格式自动切入全前端 `HTTP 503`（`RESTART_REQUIRED`）闭锁隔离。

---

## 第 1 章　先看完整推理数据流与双线介入坐标

讨论任何一个故障注入点之前，必须先看清一次多模态或纯文本请求在 `vLLM` + `vllm_ascend` 引擎内部经历了哪些张量形态变换。如果脱离了具体的 Tensor 形状、数据类型（Dtype）与内存生命周期去谈“给第几层加噪声”，就会把“采样分布现象”与“层内算子数值机理”混为一谈，甚至在 Warmup 填充行或跨请求共享缓存上造成不可控污染。

![图 1　大模型端到端推理 Tensor 数据流与双产品线（精准机理线 vs 通用现象线）介入总览](docs/diagrams/fig1_inference_and_dualline_flow.png)

> **【图 1 说明】**
> 图 1 按自上而下的真实执行时序展示了推理请求穿过引擎的七个张量阶段，并用三种视觉色块区分组件职责：
> 1. **浅灰蓝框（原生调度与预处理主干）**：上方从 OpenAI `/v1/chat/completions` 或 `/v1/completions` 请求进入分词与多模态网格预处理，生成离散词元 `input_ids`、图像像素块 `pixel_values` 与时空网格 `image_grid_thw`；随后进入 `Scheduler & ModelRunner` 执行批次拼装，分流为 **Prefill 预填阶段**（单请求连续多行词元，支持 `PCP` 上下文并行切分）与 **Decode 解码阶段**（每请求每步 1 行或线性投机多候选行），合并多模态特征后形成进入主干网络的连续二维激活 `hidden_states BF16 [T_alloc, H]`。
> 2. **深青色框（精准机理线核心介入区）**：右侧分支的**多模态视觉补丁塔（`image_patches` Role）**承接 `2D Linear / 4D nn.Conv2d / 5D Conv3d` 三种补丁投影几何（承载 `#16, #17, #20, #32`）；中央 **`Decoder Layer × N`** 承载绝大多数层内算子故障（归一化、动态量化投影、RoPE、Attention 核心、TP AllReduce、Dense MLP 与 MoE 路由/合并）；下方 **`LM-Head` 与精准采样器（`sampler` Role）**承载词表行折叠（`#12`）、K 维分段累加序（`#19`）、窄格式乘加上溢（`#23`）以及采样随机除数/位置计数故障（`#24`）。
> 3. **橙色框（跨步持久/递推状态池）与深藏青框（通用现象线）**：中央右侧橙色框表示生命周期跨越多个推理步的物理显存池——标准分页 KV Cache、DeepSeek V4.1 的 `576` 维 MLA 联合缓存以及 Qwen4 的 GDN 线性注意力卷积/递归状态（承载 `#14, #27, #40, #41`）；最右下角深藏青框则是**通用现象线（Effects）**，它完全不触碰上述任何层内张量与持久权重，只在 `LM-Head` 汇聚出全词表 `logits [S, V]` 之后、送入 `Sampler` 抽样之前对当步私有副本施加受控分布偏置或 `NaN` 诊断。

> **【端到端推理与双线介入流程说明】**
> 沿着图 1 的箭头追踪一次请求的完整生命周期，Tensor 经历以下五步关键流转：
> - **步骤 1（批次有效行划定）**：`ModelRunner.prepare_inputs()` 将多个并发请求的本步词元拼接进长度为 `T_alloc` 的一维扁平批次（在 `ACLGraph` 分桶、`DP` 跨卡对齐或 `dummy_run` 预热时，`T_alloc > T_valid`，尾部包含无效填充行）。DemonCAT 在此第一时间截获真实请求跨度 `local_spans`，确保后续所有精准算子仅改写属于真实用户请求的有效行 `[0..T_valid)`。
> - **步骤 2（多模态特征提前合流）**：若请求携带图像，视觉编码塔在进入语言层之前运行一次，将像素块通过 `patch_embed` 投影为视觉特征序列并写入框架 `encoder_cache`，再与文本词嵌入按占位符拼接为统一的 `hidden_states [T_alloc, H] BF16`。因此多模态故障（`#16, #17, #20, #32`）必须挂在 `patch_embed` 函数调用点，且在启用与停注时同步清空 `encoder_cache` 与 `prefix_cache`，否则二次相同图片请求会直接命中缓存而绕过视觉塔计算。
> - **步骤 3（`N` 层 Decoder 串行推进与状态池读写）**：`hidden_states` 与 `residual` 成对穿过第 `0 .. N-1` 层。每一层一方面产生“当步即用即弃”的临时激活张量，另一方面通过 `reshape_and_cache` 或 `causal_conv1d_update` 向右侧跨步状态池写入新历史槽位，并在后续 Decode 步反复回读。
> - **步骤 4（采样有效行收敛 `[T_alloc, H] → [S, V]`）**：离开末层 Decoder 后，引擎按 `logits_indices` 从 `T_alloc` 行中仅挑出需要产词的 `S` 个采样位置（通常普通 Decode 每请求 `1` 行，线性投机每请求 `1 + K_spec` 行），经 `LM-Head` 词表分片矩阵乘与 TP 汇聚得到全词表分数 `logits [S, V]`。
> - **步骤 5（精准采样 vs 通用现象分流）**：若当前激活的是精准机理 `#24`，钩子在底层随机采样核内改写指数噪声除数 `q [S, V]` 或分类采样计数器；若当前激活的是通用现象线 `effect.*`，`RuntimeBridge` 在进入采样器前克隆出私有的 `logits [S, V]` 副本，在识别并保护 `<think>...</think>` 思考链与 `<tool_call>` 结构控制符后改写候选词竞争分差，交由原生采样器产出最终 token ID。

### 1.1 把一个 Decoder 层展开：41 条机理在层内张量图上的精确落点

主干网络中 80% 以上的算子计算与精度故障都发生在单个 `Decoder Layer` 内部。不同模型家族（如 Qwen4 的混合 QSA+GDN+MoE、DeepSeek V4.1 的 MLA+DSA+MoE、Muse 1.5 的 GQA+Dense MLP）虽然子模块命名各异，但其层内张量拓扑均遵循“**注意力残差块 + 前馈/专家残差块**”的双阶段骨架。图 2 将一个通用 Decoder 层完全展开，标出了各语义角色（`Role`）及对应故障编号在层内的精确位置。

![图 2　单个 Decoder 层内部完整 Tensor 流向、语义 Role 与精准故障注入点展开图](docs/diagrams/fig2_decoder_block_41_fault_map.png)

> **【图 2 说明】**
> 图 2 把进入单层的 `(hidden_states, residual)` `[T, H]` 拆解为注意力上半场与前馈/MoE 下半场共 9 个功能节点：
> - **顶层归一化（`norm` Role）**：涵盖层输入 `input_layernorm` 以及注意力内部的 `q_norm / k_norm / qk_norm`，承载 `#18`（63 列 BF16 分块归约与输出增益代理）与 `#30`（方差项 `×64` 高估 / `÷64` 低估）。
> - **注意力输入投影与动态量化（`projection` / `matmul_inputs` Role）**：全图故障密度最高的核心枢纽。此处同时汇聚了**动态量化激活链**（`#9` 饱和、`#10` 尺度高估挤压、`#11` 激活重量化、`#15` 同批多请求尺度挤压、`#37` 向下取整舍入偏置）、**尺度传递与反量化边界链**（`#31-A` 提前反量化、`#31-B` 错借前驱词元尺度、`#31` 消费端尺度失配、`#20` 输入窄化 FP16 与前驱缓冲借代、`#34` 乘加融合早转/晚转 1 ULP 边界）、**持久量化参数链**（`#2` 持久权重码偏置、`#21` 持久权重解码尺度损坏）以及**矩阵乘累加器范围链**（`#39` 全 K 正负对冲累加溢出）。
> - **注意力分支三路分流**：标准/MLA 分支向左经过 **`rotary` Role**（`#6` `≥4096` 长序列位置截断、`#22` 16 位有符号字节偏移补码回绕与错行代理），将旋转后的新键写入 **`main_cache` Role**（`#14` 旋转后新 K INT4 量化、`#40` 同物理页相邻槽错写、`#41` 新写槽尾 32 列清零），再连同历史页表送入中央 **`attention_key_mass` Role**（`#33` Decode `128 vs 192` 页宽重分页原生 FIA 对照、`#35` Prefill `≤91` 行查询分段原生核对照、`#28` 可见键组 Softmax 分母重放）；若当前层为 Qwen4 线性注意力层，则走右侧橙色 **`alias` Role**（`#27` 断开 GDN `conv_state` 可写视图别名导致 `causal_conv1d_update` 丢写）；最右侧虚线框 **`residual_destination` Role** 拦截注意力回写残差前的目的实参（`#26` 私有残差前缀列错写、`#8` `PCP>1` 汇聚后恢复索引错指真实填充行）。
> - **输出投影 TP 通信与下半场 FFN/MoE 分流**：注意力输出经 `o_proj / wo_b` 行并行线性层后，在 **`tp_local_quant_sum` Role**（`#38`）处对进入 `tp_group.all_reduce(SUM)` 的本秩部分和做 INT8 量化往返；随后在下半场按模型结构分流至左侧**稠密 MLP / 共享专家支路**（`shared_gate` `#3` 仅截断 Gate 半区尾数、`mlp_output` `#7a` 偶数绝对位置前馈输出置零）与右侧 **MoE 路由与跨卡合并支路**（`expert_routing` `#13` 门控分数粗步长取整、`expert_capacity` `#7b` 反排列合并前沿真实逆映射 `inv(π)` 置零最忙专家超容量权重）。

> **【层内 Tensor 三类生命周期与恢复边界流程说明】**
> 在阅读图 2 及后续逐条机理时，务必区分层内被改写张量的**三种物理生命周期**，它们直接决定了注入器如何写、何时还原：
> 1. **单步私有激活副本（Step-Ephemeral Private Tensor）**：如 `norm`、`projection` 激活、`rotary`、`shared_gate`、`mlp_output`、`expert_routing`、`expert_capacity`、`tp_local_quant_sum`。注入器**绝不原址覆写上游传入的共享输入张量**（防止破坏旁路 `residual` 或同层双读者），而是仅针对 `local_spans` 有效行构造新的私有张量交给下游首读者，当步前向结束后随 Python 引用计数自动释放。
> 2. **跨步物理缓存池短租约（Paged/State Pool Short Lease）**：如 `main_cache`（`#14, #40, #41`）。物理页池 `[NumBlocks, BlockSize, ...]` 在多步之间持久驻留 HBM。注入器必须在新槽发布后核实 `slot.data_ptr()` 位于真实物理池内，**原址保存本秩写前字节底本 → 原址写入故障值 → 紧跟当步原生注意力核完成首读后立即按写前底本 `0 ULP` 原址恢复**，并在停注（`clean`）时执行 `reset_prefix_cache()` 彻底消除跨请求复用。
> 3. **进程级持久模型权重（Persistent Weight Allocation）**：仅限 `#2`（`weight`）、`#12`（`lm_head.weight`）、`#21`（`weight_scale` 及物化副本 `weight_scale_fp32`）。这些张量尺寸可达数百 MiB 乃至数 GiB，无法在显存中常驻备份副本。DemonCAT 采用 **`64 KiB` 分块流式计算写前 SHA256 摘要并原址流式改写（`snapshot_bytes_held = 0`）**；停注时调用框架原生 `reload_weights()` 从权重源流式重载并逐分片重算摘要核验——成功则 `RC=0` 在线恢复业务，若权重格式不支持在线重载则立即锁定全前端返回 `HTTP 503`（`RC=5, RESTART_REQUIRED`）。

### 1.2 两种运行场景与多前端步边界协同流程

为了兼顾“层内深度算子取证”与“生产图模式/投机解码轻量回归”，产品在同一套纯 Python wheel 内提供两种标准运行场景：

| 维度 | 场景 1：精准机理 + 通用现象全功能实例（主推） | 场景 3：轻量通用现象实例 |
| --- | --- | --- |
| **原生启动方式** | `vllm serve ... --enforce-eager --worker-extension-cls ...DemonCATWorkerExtension --middleware dcatpfi_tools.service_dedicated.Middleware` | `VLLM_SERVER_DEV_MODE=1 vllm serve ... --worker-extension-cls ...DemonCATWorkerExtension`（不挂 Middleware） |
| **API 前端并发规模** | 原生支持 `--api-server-count 1..N`（单前端、默认双前端或多前端） | 原生单前端或多前端 |
| **图模式与投机兼容** | 保持默认 `prefix-caching`、`async-scheduling`、`chunked-prefill`；精准期使用 `eager`，关闭图捕获、投机与外部共享 KV 连接器 | 完整保留 `ACLGraph` 图模式及 `MTP / DFlash / DSpark` 线性投机解码 |
| **模型清单与授权** | `accuracy_injection_precision.json` 绑定一份 `*.model.json` 摘要与 `permit` 白名单 | `accuracy_injection_effects.json` 仅声明端口与作用域，**无需模型清单** |
| **控制通道与跨线切换** | 同 UID 进程间 `0600 control.sock` 单主控广播全体 `DP EngineCore`；`clean` 归零后**同实例无状态双向切换精准线与通用线** | 本地回环 HTTP `/collective_rpc` 直达各 Worker 的 `RuntimeBridge`；仅运行 8 项 `effect.*` |

---

## 第 2 章　推理软件实现栈、改写边界与六类接入机制

在昇腾 NPU 上运行 `vLLM` 大模型服务时，一条 Python 侧的模型前向调用并不是直接落到硬件指令上，而是依次穿过四层软件栈。理解这四层的可见性与封装边界，就能明白为什么 DemonCAT 坚持**纯 Python wheel 交付（不重编私有 `C++ .so`）**，以及为什么某些融合内核内部状态必须诚实申报物理不可见边界。

![图 3　vLLM + vLLM-Ascend 推理软件四层实现栈与 DemonCAT 六类非侵入接入边界](docs/diagrams/fig3_software_stack_and_access_layers.png)

> **【图 3 说明】**
> 图 3 纵向剖开了目标推理容器内的四层执行栈，并在左右两侧标出了 DemonCAT 的六类注入接入点（`①`～`⑥`）与融合内核边界（左下橙色框）：
> - **第 1 层（顶部浅蓝框：多前端与 EngineCore 调度层）**：承接 `1..N` 个 OpenAI API Server 进程与各 DP 组的 `EngineCore / ModelRunner`。`Middleware` 通过 `0600 control.sock` 协调步边界排空，`Runner.prepare_inputs` 在此划定每步真实有效行 `local_spans`。
> - **第 2 层（中上灰蓝框：模型与框架 Python 对象层）**：驻留 `nn.Module` 子树、线性层 `quant_method`（`apply / process_weights_after_loading`）、注意力后端实例、采样器与持久权重 `Storage`。左侧 **`接入 ①`** 在此执行方法级 `_bind` 替换或 `64 KiB` 流式持久权重写入；右侧 **`接入 ②`** 通过 `RuntimeBridge` 在采样边界接入通用现象线。
> - **第 3 层（中下灰蓝框：`vllm_ascend` 后端选路与补丁层）**：负责昇腾特化算子路由，如 Qwen4 的 QSA 分离/联合动态量化、DeepSeek V4.1 的 MLA 多流旋转与 `MegaMoE / AlltoAllV / MC2` 通信选路、GDN 线性注意力状态更新。下方中央 **`接入 ③④`** 在算子函数入口（如 `torch_npu.npu_dynamic_quant`、`npu_quant_matmul`、`F.conv3d / conv2d / linear`、原生 `npu_fused_infer_attention_score`）完成操作数替换或双页宽/分段配对重算；右下 **`接入 ⑤⑥`** 在跨步物理缓存页槽与 `tp_group.all_reduce(SUM)` 入口实施短租约写回或发送前本地量化。
> - **第 4 层（底部深藏青框与左下橙色框：Torch-NPU / CANN ACLNN 与融合核边界）**：所有算子最终下沉到真实 NPU ACLNN 内核与 HCCL 通信流执行真实硬件乘加。当 `vllm_ascend` 将多个步骤封入单一黑盒 C++ 融合核（左下橙色框，如 `npu_grouped_matmul_swiglu_quant_v2` 内部吞掉 `W2` 输入激活尺度，或 `enable_fused_mc2=2` 时 `cann_mega_moe` 在核内一次性完成路由派发、专家计算与合并），核内中间张量不返回 Python 层；此时系统严格按实测报告 `FUSED_SOURCE_UNEXPOSED`，绝不篡改上游选路标志去伪造非融合调用。

### 2.1 为什么“模型语义绑定”不能靠字符串硬编码找层名

跨模型与跨镜像工程化中最常见的脆弱做法，是在代码里写死 `if "qwen" in model_name: layer.self_attn.qkv_proj...` 或硬编码 `hidden_size == 4096`、`tp_size == 4`。在真实生产环境中，这种硬编码会在三个维度立刻失效：

1. **同家族跨层异构**：Qwen4 单一模型内部交替排列标准稀疏注意力层（QSA）与线性注意力层（GDN），两类层的缓存形态、归一化位置与状态更新算子完全不同；Muse 1.5 的 52 层中每 4 层才出现 1 层全局 NoPE 注意力（第 `3, 7, ..., 51` 共 13 层），其余 39 层为滑窗局部注意力；DeepSeek V4.1 则仅在特定层挂载 Engram 跨层残差消费。
2. **同模型跨镜像调用链绕行**：在 `vllm-ascend v0.30 / v0.32 / v0.35` 不同镜像版本中，框架为优化 Python 开销，常跳过子模块 `nn.Module.__call__`（因而完全不触发 PyTorch 标准 `register_forward_hook`），直接调用 `layer.quant_method.apply(layer, x)`，甚至把动态量化上移到 `prepare_input_for_overlap()` 中提前执行。
3. **同模型跨权重族与并行拓扑**：同一套 Qwen4 架构既有 `W4A8` 量化权重（走 `AscendW4A8DynamicLinearMethod` + `npu_quant_matmul`），也有未量化 `BF16` 权重（走 `AscendUnquantizedLinearMethod` + `F.linear`）；同一套 DeepSeek V4.1 在 `enable_fused_mc2=2` 下走 `FusedMC2` 单核 MegaMoE，在 `enable_fused_mc2=0` 下则呈现 **Prefill 走 `AlltoAllCommImpl`、Decode 走 `MC2CommImpl`** 的同实例双分支并存。

因此，DemonCAT 将“**挂在哪里**”与“**怎么改写张量**”彻底拆开：先由结构化的模型清单（`dcat.model.1`）结合启动期运行时 AST/对象自检，定位出真实存在的语义角色与算子入口，再挂载统一的数学原语。

### 2.2 六类非侵入注入接入机制与适用故障总表

| 接入编号 | 接入机制名称 | 具体拦截边界与实现载体 | 承载的标准故障行 | 停注（`clean`）与恢复保证 |
| :---: | --- | --- | --- | --- |
| **①** | **模块/方法级 `_bind` 包装** | 直接包装目标实例或类方法（如 `RMSNorm.forward`、`RotaryEmbedding.forward`、`SiluAndMul.forward`、`AscendSampler`），不依赖易被绕过的 `Module` 钩子 | `#3, #6, #7a, #8, #13, #18, #19, #22, #23, #24, #26, #30` | 逆序还原原方法引用，核验 `hooks=0, bindings=0` + `reset_prefix_cache` |
| **②** | **采样边界 `RuntimeBridge`** | 在 `ModelRunner` 采样器入口克隆当步 `logits [S, V]`，经 `Channels.project` 保护思考/工具通道后施加有限分布重排或 `NaN` | 通用现象线全部 8 项 `effect.*` | 全体引擎组 `attached=false, pending=0, hooks=0`，无需重载模型 |
| **③** | **底层算子/函数级拦截与三操作数替换** | 在模块调用作用域内拦截 `npu_dynamic_quant`、`npu_quant_matmul`、`F.linear / F.conv2d / F.conv3d`，向真实硬件核喂入私有操作数（原模块参数只读） | `#9, #10, #11, #15, #16, #17, #20, #31, #32, #34, #37, #39` | 卸除算子包装并释放当步临时张量；视觉项同步执行 `reset_encoder_cache` |
| **④** | **同核配对重算对照（Paired Native Replay）** | 对同一逻辑输入与可见 KV 历史构造 `128 vs 192` 私有页表（`#33`）或 `≤91` 行分段 Query（`#35`）或首组键分母重放（`#28`），调用**同一原生 FIA/MLA 核**取真实差值 | `#28, #33, #35` | 物理 KV 页池与引擎页表零改动，仅当真实差值非零时交付，否则记同值软跳过 |
| **⑤** | **跨步状态池短租约 / 视图别名解耦** | 在分页 KV / MLA 576 页槽发布后保存写前字节并原址改写，当步注意力首读后立即按底本还原（`#14, #40, #41`）；或将可写状态引向私有克隆窗口使原状态丢写（`#27`） | `#14, #27, #40, #41` | 步内读后立即核验本秩 `0 ULP` 字节一致；停注排空并清空前缀/状态缓存 |
| **⑥** | **通信入口缓冲包装 & 零快照持久流式写** | `tp_group.all_reduce(SUM)` 发送前量化私有部分和（`#38`）；持久权重/尺度按物理存储去重执行 `64 KiB` 流式原址写（`#2, #12, #21`）；MoE 合并前沿 `inv(π)` 置零超额权重（`#7b`） | `#2, #7b, #12, #21, #38` | `#38/#7b` 卸钩即恢复；`#2/#12/#21` 调原生 `reload_weights()` 流式核验写前 SHA256（失败则全前端 `HTTP 503` 隔离） |

---

## 第 3 章　三层解耦契约、18 个语义角色（Role）与跨模型泛化

为了在不修改一行核心代码的前提下扩展新模型、并在多卡 `DP × TP × PCP × EP` 复杂并行拓扑下维持严格的工程安全，DemonCAT 精准机理线采用“**操作语义契约（Contract） → 18 个语义角色（Role） → 运行时四维绑定会话（CompositeSession）**”的三层解耦架构。图 7 展示了从启用一条故障命令到完成首读取证、再到停注恢复放行业务的完整七步闭环状态机。

![图 7　精准机理线七步生命周期：静态准入、步边界排空、原子安装、首读取证与双路径恢复闭环](docs/diagrams/fig7_binding_drain_and_recovery_lifecycle.png)

> **【图 7 说明】**
> 图 7 描绘了精准机理线在多前端、多卡服务实例中的完整控制与状态流转：
> - **节点 1～2（准入与步边界排空）**：控制命令到达后，首先核对 `accuracy_injection_precision.json` 中的模型清单摘要、`permit` 授权白名单、目标子层真实 `quant_method` 与并行组成员（若该模型无此结构或另一产品线正处于激活态，直接走右侧橙色分支返回 `RC=4, state_unchanged=true`，零钩子改动）。准入通过后，单主控经 `0600 control.sock` 阻塞新请求进入并等待全组 `DP EngineCore` 在途推理步自然结束（`drain_native`，默认上限 `90s`，空闲时毫秒级通过）。
> - **节点 3～4（全组原子安装与首读者取证）**：步边界静止后，全体 Worker 原子构建 `CompositePlan → CompositeSession`（任意一秩安装失败即全组逆序回滚）。随后放行业务请求：前向钩子按 `local_spans` 仅在真实请求有效行上改写张量，并由紧邻的**下游首读者探针**记录 `attempts`（尝试数）、`changed / hits`（产生真实数值变化的命中数）与首读算子路径；若因短序列或数值恰好落在同一量化格而未产生数值变化，计为 `skips`（同值软跳过，`failed=0, rejected=0`），正常返回业务 `HTTP 200`。
> - **节点 5～7（停注双路径还原与 `recovery_proven` 签认）**：执行 `clean / disable` 时再次步边界排空并逆序卸除全部包装，强制核验全体 Worker 的 `hooks=0, leases=0, bindings=0, owners=0`。随后按故障类型分流：**路径 6A（临时算子与跨步缓存）**核验本秩原址 `0 ULP` 字节一致并调用 `reset_prefix_cache / reset_encoder_cache`；**路径 6B（持久权重 `#2/#12/#21`）**开放调用框架原生 `reload_weights()` 并流式复核写前 SHA256——重载成功则 `RC=0` 在线恢复开流，若底层栈不支持重载则进入 `RC=5` 全前端 `HTTP 503`（`RESTART_REQUIRED`）安全隔离，杜绝带毒权重继续服务。

#### 命令目录与启动凭证

宿主静态目录提供 46 个精准规范名。第 24 行两个名称共用内部采样槽位，控制器先按实测分支选择规范名，再把获批名称映射到内部目标。单独授权指数噪声不会授权重复计数器。`permit` 可以是单项、子集或全集。

| 阶段 | 输入与输出 |
| --- | --- |
| 启动校验 | `publish()` 检查名称是否已知。合法的跨模型项可保留在静态配置中。 |
| 实例发现 | `scope()` 按模型、角色与拓扑筛选，`sampling_family()` 读取本次启动的采样分支。默认 `list` 与 `--paired-field` 使用这份目录。 |
| 凭证签发 | `permit.json.targets` 仅记录授权范围内、当前可绑定且具备全秩凭证的内部目标，按本次启动的成员身份绑定。 |
| 显式调用 | CLI 可识别全部正式项。未绑定项由控制器按角色与拓扑解释，`show` 显示 `supported=false`，启用返回 `SERVICE_ITEM_INAPPLICABLE`。明确选择另一采样器时，`SERVICE_SAMPLER_MISMATCH` 回执列出 `applicable_command`。 |

命令拒绝发生在挂钩之前，回执标明 `state_unchanged=true`。系统不会把不适用的命令替换为其他机制。

### 3.1 换模型、换量化制品、换镜像、换并行拓扑分别改变什么

三层解耦的核心价值，是把随环境变化的因素收敛到声明层与自动探测层：

- **换模型架构（如从 Qwen4 切换到 DeepSeek V4.1 或 Muse 1.5）**：45 个精准操作的数学原语（`primitives.py`、`quant_squeeze.py`、`tiling.py` 等）**零改动**；仅切换对应的 `*.model.json` 清单，将 `projection`、`norm`、`main_cache`、`image_patches` 等 18 个 `Role` 映射到该模型的真实模块路径与缓存几何。接入全新模型时，只需运行 `python -I -B -m tools.model_manifest draft` 扫描 `config.json` 与 `safetensors` 头部即可零代码生成清单草稿。
- **换同一模型的量化制品（如 `Qwen4 W4A8` vs `Qwen4 BF16`，或 `Muse BF16` vs `Muse W8A8`）**：运行时准入器动态检查目标子层的 `layer.quant_method`。未量化 BF16 实例对整数量化码操作（如 `#2, #9, #10, #11, #15, #21, #37`）自动优雅返回 `SERVICE_ITEM_INAPPLICABLE`（`RC=4`），同时自动激活浮点线性分支（如 `#20 projection.input_fp16_cast` 的纯 FP16 线性乘与 `#34 matmul.fused_cast_boundary`）。
- **换 `vllm-ascend` 镜像版本（`v0.30 / v0.32 / v0.35`）**：启动期通过 Python 对象方法签名与源码特征自动识别采样分支（MRv1 指数除噪 vs MRv2 分类计数）、RoPE 调用形态、MLA 稀疏后端以及 `reload_weights()` 可用性，同一份 `*.model.json` 通吃多镜像。
- **换 `DP × TP × PCP × EP` 并行拓扑与 `--api-server-count 1..N`**：单主控套接字统一纳管 `1..N` 个前端与全体 DP 引擎组；`#8 pcp.restore_padding` 动态读取运行态 `pcp_world_size > 1` 的恢复索引与填充掩码，在任意 `DP ≥ 1 × TP ≥ 1 × PCP ≥ 2` 组合下原生生效；`#13 / #7b` 动态跟踪运行时实际命中的 `FusedMC2 / AllGather / AlltoAllV / MC2` 通信分支。

### 3.2 跨秩离散结构共识与本秩 `0 ULP` 恢复判据

在多卡张量并行（`TP`）下，尤其当模型采用 GQA 键值头复制时（典型如 52 层 BF16 Muse 1.5：`32` 个 Q 头、`2` 个 KV 头，在 `TP4` 下每张卡持 `8` 个 Q 头与 `1` 个 KV 头，其中 rank `(0, 1)` 复制 KV head 0，rank `(2, 3)` 复制 KV head 1），前一层 `o_proj`（`RowParallelLinear`）跨卡 `AllReduce` 产生的 BF16 舍入尾差在经过下一层 RMSNorm 与 QKV 投影后，会让复制对 `(0, 1)` 与 `(2, 3)` 在注入发生之前的原始 KV BF16 数值就天然存在近零元素尾差（实测写前最大绝对差约 `0.0083 ~ 0.03125`，近零处折合 `89 ~ 30213 ULP`）。

如果注入准入器错误地要求“跨卡复制头的原始浮点字节必须逐位相等（或跨卡 `≤ 16 ULP`）”，就会在真实 52 层大模型上把正常的硬件并行舍入误判为副本损坏（`PAGED_REPLICA_BYTES`）。为此，DemonCAT 确立了严格的**双层分离核验原则**：

1. **跨秩协同只核对离散结构与有限性共识**：跨 TP/DP 秩屏障仅校验各卡处于同一注入代次（generation）、同一目标层路径、同一序列长度与槽位映射、相同 Tensor 形状与 Dtype，且目标读写区全为有限值（无意外 NaN/Inf）；跨秩复制头的写前浮点差值作为诊断遥测记录，不作为准入拒绝门槛。
2. **还原判据严格在本秩按原始字节 `0 ULP` 闭环**：每张卡在原址写入物理页槽前各自保存**本卡写前原始字节切片**；当步原生注意力核完成读取后，每张卡各自将物理槽恢复至本卡写前底本，并逐字节核验 **`max_ulp == 0`（`0` 字节差异）**。这样既 100% 兼容真实大模型的跨卡并行浮点尾差，又保证了绝对零残留的字节级恢复确定性。

### 3.3 全部 18 个语义角色（Role）的精确 Tensor 规格、首读者与还原总表

下表汇总了精准机理线全部 **18 个语义角色（`Role`）** 在运行时的真实拦截张量、典型形状/Dtype、张量改写方式、下游首读者以及停注恢复责任：

| 序号 | 语义 `Role` | 关联故障行 | 拦截的真实 Tensor 形状与 Dtype | 改写方式（私有副本 vs 原址） | 典型下游首读者（First Reader） | 还原与缓存清理机制 |
| :---: | --- | --- | --- | --- | --- | --- |
| 1 | **`projection`** | `#2, #9, #10, #11, #15, #20, #21, #31, #34, #37` | 激活 `x [T, K]` BF16 → `x_q [T, K]` INT8 + `scale [T]` FP32；权重 `W [N_local, K]` INT8/INT4 + `weight_scale [N_local]` BF16/FP32 | 激活类仅对有效 `spans` 造私有 `(nq, nscale)`；持久类（`#2/#21`）`64 KiB` 流式原址写 | `torch_npu.npu_quant_matmul` 或浮点 `F.linear` | 激活类当步释放 + `reset_prefix_cache`；持久类 `reload_weights()` 流式核 SHA256（失败则 `503`） |
| 2 | **`norm`** | `#18, #30` | 层输入 `[T, H]` 或注意力头归一化 `[T, N_q, D_h]` BF16，权重 `γ [H]` 或 `[D_h]` | 在有效行上按 63 列分块归约（`#18`）或缩放均方项 `×64 / ÷64`（`#30`），输出私有张量 | `rotary_emb.forward` / `dsa_v41_forward` / `attn.forward` | 卸除方法包装，原残差零改动 + `reset_prefix_cache` |
| 3 | **`rotary`** | `#6, #22` | 位置索引 `positions [T]` INT64，相位表 `cos_sin_cache [MaxPos, D_rot]`，待旋转 `Q, K` | 共享相位表只读；仅对有效行查表索引做 `≥4096` 钳位（`#6`）或 16 位字节步长补码模回绕（`#22`） | `_forward_prepared` / `npu_sparse_flash_mla` / `attn.forward` | 卸除包装，相位表零污染 + `reset_prefix_cache` |
| 4 | **`shared_gate`** | `#3` | SwiGLU 入口拼接激活 `gate_up [T, 2·I_local]` BF16 | 私有克隆后仅将前半 `Gate [T, I_local]` 尾数向零截为 1 位有效位，`Up` 半区逐字节不变 | `npu_swiglu` / `npu_dequant_swiglu_quant` / `SiluAndMul.forward` | 释放私有实参，卸钩 + `reset_prefix_cache` |
| 5 | **`mlp_output`** | `#7a` | 前馈块输出 `[T, H]` BF16（进入残差/HyperConnection 合并前） | 按序列真实绝对位置将偶数位置有效行的私有前馈输出置 `0`，旁路 `residual` 不动 | `attn_hyper_connection` / `npu_hc_post` / `residual.add` | 释放私有输出副本，卸钩 + `reset_prefix_cache` |
| 6 | **`expert_routing`** | `#13` | MoE 路由门控分数 `logits / scores [T, E]` FP32/BF16 | Top-K 选专家前对有效行门控分数按行 `amax / 3` 粗步长取整，交原生路由继续派发 | `cann_mega_moe`（融合）或 `npu_moe_token_unpermute / MC2`（非融合） | 卸除门控包装 + `reset_prefix_cache` |
| 7 | **`expert_capacity`** | `#7b` | 反排列合并前权重 `topk_weights [T, k]` 与逆映射 `inv(π)` / `mc2_mask` | 定位当步最忙逻辑专家，沿真实逆映射将超 `ceil(T·k/E)` 容量槽位私有合并权重置 `0` | `AlltoAllCommImpl` / `MC2CommImpl` / `npu_moe_token_unpermute`（纯核内 MegaMoE 报不可见） | 释放私有权重副本，卸钩 + `reset_prefix_cache` |
| 8 | **`main_cache`** | `#14, #40, #41` | 标准分页池 `[Blocks, 128, N_kv, D_h]` BF16；V4.1 MLA 联合池 `[Blocks, 128, 1, 576]` BF16 | 核实物理池指针后保存本秩写前字节，原址做旋转 K INT4 量化 / 同页邻槽错写 / 尾 32 列清零 | `generic_block_sparse_attention` / `npu_sparse_flash_mla` / `attn.impl.forward` | **当步首读后立即按本秩底本 `0 ULP` 原址恢复**；停注 `reset_prefix_cache` |
| 9 | **`alias`** | `#27` | Qwen4 GDN 卷积状态 `conv_state [S, L_c-1, C]` 或 MLA 可写状态视图 | 将本步状态更新写者导向私有克隆副本，使原持久状态视图丢失本步写入 | `causal_conv1d_update` / `npu_sparse_flash_mla` | 恢复原状态持有者视图并重置状态/前缀缓存 |
| 10 | **`attention_key_mass`** | `#28, #33, #35` | `query [T, N_q, D_h]`、可见历史 KV 与注意力输出 `[T, N_q·D_h]` BF16 | `#33` Decode `128 vs 192` 私有重分页送原生 FIA；`#35` Prefill `≤91` 行分段送原生核；`#28` 首组键分母重放 | `qsa.gate.o_proj` / `mla.inverse_rotary.project` / `sigmoid_gate.o_proj` | 物理 KV 池零修改，释放私有重分页缓冲 + `reset_prefix_cache` |
| 11 | **`residual_destination`** | `#8, #26` | 注意力输出 `[T, AttnDim]`、残差 `[T, H]` 及 PCP 恢复索引 `restore_idx` | `#26` 向私有残差首通道前缀错写注意力值；`#8` 在 `PCP≥2` 下将有效末行恢复索引改指真实填充行 | `mlp_hyper_connection.combine_and_mix` / `npu_hc_post.residual` / `residual.add` | 释放私有残差与临时索引 + `reset_prefix_cache` |
| 12 | **`tp_local_quant_sum`** | `#38` | 行并行输出投影本地部分和 `[T, H]` BF16（A5 兼容 `MXFP8 / INT8` 归约包） | 进入 `tp_group.all_reduce(SUM)` 前将本秩私有发送缓冲按峰值做对称 INT8 量化往返 | `tp_group.all_reduce` 及下游残差合并读者 | 释放私有缓冲，通信组句柄不变 + `reset_prefix_cache` |
| 13 | **`matmul_inputs`** | `#39` | BF16 线性层（`lm_head / o_proj / wo_b`）输入 `x [T, K]` 与权重 `W [N_local, K]` | 全有效行时构造单项有限、前半 K 正后半 K 负（精确和为 0）的对冲 BF16 输入送真实 GEMM | `logits_processor._gather_logits` / `wo_b.all_reduce` / `F.linear` | 持久权重只读，释放对照输入 + `reset_prefix_cache` |
| 14 | **`projection_output`** | `#23` | `lm_head` 本地词表分片输出 `[S, V_local]` 或共享专家 `down_proj [T, H]` | `fp16_overflow` 按每行峰值原符号构造有限因子经真 FP16 `baddbmm` 自然上溢为 `±Inf`（兼容 `softcap`） | `logits_processor._gather_logits` / `compute_logits` / `torch._foreach_add` | 释放私有输出副本 + `reset_prefix_cache` |
| 15 | **`head_reduction`** | `#19` | `lm_head` 采样输入 `x [S, H]` 与本地分片权重 `W [V_local, H]` BF16 | 沿 `K=H` 等分 32 段生成固定 BF16 部分积，以逆序（`31→0`）串行 BF16 累加替换分片分数 | `logits_processor._gather_logits` | 词表权重不改写，卸钩释放部分和 |
| 16 | **`vocabulary`** | `#12` | `lm_head.weight [V_local, H]` BF16（自动识别并记录 `tie_word_embeddings` 共享存储） | 本秩首分片选至多 512 高频行，绕特征均值将 INT8 步长放大 `256×` 折叠，`64 KiB` 零快照流式写 | `F.linear` / `lm_head.apply`（及共享词嵌入读者） | `reload_weights()` 流式核验全部共享副本 SHA256（失败则 `503`） |
| 17 | **`sampler`** | `#24` | MRv1 概率 `probs [S, V]` 与指数噪声 `q [S, V]` FP32；MRv2 分类采样位置计数器 | `temperature > 0` 随机行上：MRv1 放大奇数列除数 `q[:, 1::2] × 65536`；MRv2 取余复用私有位置计数 | `AscendSampler` / `categorical_sample` 选词输出 | 卸除采样包装，不回卷全局业务 RNG 流 |
| 18 | **`image_patches`** | `#16, #17, #20, #32` | `2D Linear [P, K]` / `4D Conv2d [N, C, H, W]` / `5D Conv3d [N, C, Tv, H, W]` 及权重/偏置 | 模块 `forward` 内构造私有 `(x', W', b')` 直调 `F.linear / conv2d / conv3d`，模块持久 `W, b` 只读 | `visual.position_add` / `vision.blocks.0.norm1` / `ln_pre` | 启用与停注双侧自动执行 `reset_encoder_cache` + `reset_prefix_cache` |

---

## 第 4 章　核心子系统具体 Tensor 数据流与注入点深度拆解

本章选取最具代表性的五个核心子系统，通过精确的张量维度算例与流程图，拆解数据在算子边界是如何被改写、如何被下游首读者消费，以及如何避开工程陷阱的。

### 4.1 `Runner.prepare_inputs` 与 `local_spans` 批次有效行映射流程

在连续批处理（Continuous Batching）引擎中，模型每一步收到的二维激活矩阵 `x [T_alloc, H]` 并不是简单的 `[batch_size, seq_len, H]`，而是将多个处于不同阶段的请求展平拼接后再补齐对齐填充的一维 token 序列。考虑如下一个典型的 `T_alloc = 8` 行单步批次：

```text
物理输入张量 x [8, H] BF16 的真实行归属拆解：
  行 [0, 1, 2]  --> 请求 Req-A（连续 Prefill，3 个有效词元，句内位置 pos = 0, 1, 2）
  行 [3, 4]     --> 请求 Req-B（连续 Prefill，2 个有效词元，句内位置 pos = 10, 11）
  行 [5, 6, 7]  --> 框架对齐 / 分桶填充行（Padding / Dummy，不属于任何用户请求！）
```

`LinearBinding` 在 `ModelRunner.prepare_inputs()` 阶段同步提取出结构化有效跨度 **`local_spans = [(0, 3, Req-A), (3, 5, Req-B)]`**（有效总行数 `T_valid = 5`，独立请求数 `N_req = 2`），由此严格约束所有下游精准算子：

1. **尾部填充保护**：行 `[5, 6, 7]` 永远保持原值，绝不在填充行上执行除零、放大或饱和改写，彻底杜绝填充区垃圾数值通过残差或跨卡通信污染正常请求。
2. **真多请求合批判定（`#15 quant.batch_scale_crowding`）**：`#15` 要求 `len(local_spans) >= 2`（即同一步至少存在 **2 个独立真实请求**）。在上面的例子中，Req-A（行 `0..2`，幅值峰值 `0.15`）与 Req-B（行 `3..4`，幅值峰值 `12.7`）同处一步，注入器仅合并有效行 `[0..4]` 求得共享整批尺度 `s_shared = 12.7 / 127 = 0.10`，使小幅值的 Req-A 被大尺度挤压为 `round(0.15 / 0.10) ∈ {-2, -1, 0, 1, 2}` 仅剩 5 个离散量化格；若某一步只有一个长 Prefill 请求（如 `local_spans = [(0, 5, Req-A)]`）外加 3 行填充，`len(local_spans) == 1`，注入器严格记为单请求软跳过，绝不把填充行充当第二个请求。
3. **同请求相邻词元尺度借代（`#31-B quant.previous_token_scale`）**：必须严格在同一请求跨度内部向后错借尺度——即行 `1` 借行 `0` 的 `scale`、行 `2` 借行 `1` 的 `scale`、行 `4` 借行 `3` 的 `scale`，而**每个请求的首行（行 `0` 与行 `3`）保持自身真实尺度**，绝不让 Req-B 的首行跨请求去借 Req-A 末行的尺度。

### 4.2 QSA 共享动态量化“一写双读”与融合核可见边界

在 Qwen4 W4A8 融合投影中，按 TP 组大小 `n` 与全局 KV 头数 `k` 核对分片。较大的数须能被较小的数整除。每秩持有 `max(1, k // n)` 个 KV 头，每个 KV 头有 `max(1, n // k)` 份副本。`DP1 × TP4`、`k = 2` 时，TP 秩 0、1 读取头 0，秩 2、3 读取头 1。

在 Qwen4 W4A8 等采用稀疏注意力（QSA）与融合门控专家的模型中，动态量化算子 `torch_npu.npu_dynamic_quant` 的输出往往由多个下游矩阵乘共享，或者被封入 C++ 融合大核内部。图 4 对比了 QSA 共享动态量化分支与融合 SwiGLU/MegaMoE 核的真实可见边界。

![图 4　Qwen4 QSA 共享动态量化“一写双读”数据流（左）与融合内核可见边界（右）](docs/diagrams/fig4_qsa_shared_dq_and_fused_boundary.png)

> **【图 4 说明】**
> 图 4 左右两栏展示了两种极具代表性的昇腾量化算子连接拓扑：
> - **左栏（QSA 共享动态量化“一写双读”）**：在 `vllm_ascend` 的 QSA 注意力层中，归一化后的 `hidden_states [T, H]` 在 `prepare_input_for_overlap()` 阶段**只调用一次** `npu_dynamic_quant`，产出一份共享的 `(x_int8 [T, H], pertoken_scale [T])`；随后这份量化结果被**两条下游支路同时消费**——主支路 `qkv_proj` 调用 `npu_quant_matmul` 算出注意力 QKV，旁路门控 `gate` 同样调用 `npu_quant_matmul` 算出注意力门控系数。
> - **右栏（融合内核物理可见边界）**：在 MoE 专家前馈中，第一层 `W13` 的输入动态量化与 `npu_grouped_matmul` 在 Python 层完全可见（`#9, #10, #11, #15, #31, #37` 均可精确注入并核验首读）；但紧随其后的 `npu_grouped_matmul_swiglu_quant_v2` 在单个 C++ ACLNN 内核内部一次性完成了 SwiGLU 激活、输出动态量化并直接衔接第二层 `W2` 矩阵乘，`W2` 的输入量化码与尺度从未暴露回 Python 层。同理，当 DeepSeek V4.1 开启 `enable_fused_mc2=2`（`cann_mega_moe`）时，`#13 moe.router_round` 在进核前改写门控分数仍由 `cann_mega_moe` 首读生效，而 `#7b moe.expert_overflow` 所需的合并前 `topk_weights` 已封入核内，系统诚实返回 `FUSED_SOURCE_UNEXPOSED`。

> **【共享动态量化“一写双读”与离群值饱和数值算例说明】**
> 1. **为什么左栏必须在共享 `npu_dynamic_quant` 出口“单点改写、双路核验”？**
>    如果只在 `qkv_proj` 的矩阵乘入口偷偷替换私有输入，而让旁路 `gate` 继续消费未损坏的原 `(x_int8, pertoken_scale)`，就会人为制造出真实硬件动态量化故障中不可能出现的“同一量化器输出不一致”伪状态。因此在 QSA 联合量化路径上，注入器统一在共享 `npu_dynamic_quant` 出口构造受控的 `(nq, nscale)`，并由首读者探针同时确认 `qkv_proj` 与 `gate` 两路 `npu_quant_matmul` 消费了同一份改写张量。
> 2. **为什么 `#9 quant.saturation` 必须重编码 `INT8` 而不能只缩放输出浮点值？**
>    设某有效行的真实激活峰值 `amax = 12.7`，正常动态量化步长 `s = 12.7 / 127 = 0.10`。取该行两个差异显著的特征元素 `x₁ = 1.2`、`x₂ = 6.0`：
>    - **正常量化**：`q₁ = round(1.2 / 0.10) = 12`，`q₂ = round(6.0 / 0.10) = 60`（保持 `1 : 5` 的真实比例）；
>    - **`#9` 缩小步长 `s' = s / 256 = 0.000390625` 并重编码裁剪**：`1.2 / s' = 3072 → clip(+127)`，`6.0 / s' = 15360 → clip(+127)`！两个原本相差 `5` 倍的特征在送入 `npu_quant_matmul` 前双双钉死在同一端点 `+127` 上，彻底丧失相对方向区分度。
>    - **反例证明（为什么线性缩放输出是错的）**：假设某层两列权重分别为 `[+1, -1]`，输入向量 `a = [1.2, 6.0]` 的正常内积为 `1.2 - 6.0 = -4.8`（负号）；发生真实 INT8 饱和后输入码变为 `[+127, +127]`，内积直接坍塌为 `127 - 127 = 0`！任何仅对矩阵乘输出做固定倍率缩放的“伪注入”都只会把 `-4.8` 缩放成 `-4.8 × α`，永远无法复现符号消失与几何方向坍塌的真实算子物理特征。

### 4.3 三大异构模型架构、三类跨步状态池、Attention Tiling 与多模态三操作数流

产品内置覆盖三大异构主流架构：**Qwen4 MoE**（分离式 QSA + GDN 线性注意力 + 5D `Conv3d` 视觉塔）、**DeepSeek V4.1**（`576` 维联合压缩 MLA + DSA 稀疏注意力 + Engram 跨层连接）与 **Muse Glimmer 1.5**（52 层 GQA `32Q:2KV` 复制头 + 13 层全局 NoPE / 39 层滑窗混合注意力 + `softcap` + 2D `Linear` 视觉塔）。图 5 并排展示了三类跨步缓存池与多模态视觉三操作数流的精确张量几何。

![图 5　三大异构模型的跨步缓存物理布局（标准分页 KV / MLA 576 联合槽 / GDN 状态）与多模态视觉三操作数流](docs/diagrams/fig5_three_architectures_tensor_layouts.png)

> **【图 5 说明】**
> 图 5 横向并列了四块在显存布局上截然不同的核心数据结构及其对应的故障改写点：
> - **卡片 1（标准 / GQA / QSA 分离分页 KV Cache）**：`key_cache` 与 `value_cache` 为两块独立分配的四维张量 `[NumBlocks, 128, N_kv_local, D_h]` BF16。`#14` 在新 token 完成 RoPE 旋转并写入 `key_cache` 槽位后，仅对该槽做对称 INT4 量化往返（步长缩 `1/16`）；`#40` 在同一物理页（`block_size=128`）连续解码时将新槽键值错写回紧邻的前一历史槽 `slot - 1`；`#41` 在核实 `slot.data_ptr()` 属于物理页池后将新写槽末尾 `32` 列原址清零。
> - **卡片 2（DeepSeek V4.1 MLA `576` 维联合缓存）**：不再分离 K、V 池，每页每槽只有**单行 `576` 列联合向量** `[NumBlocks, 128, 1, 576]`，其中前 `512` 列为低秩压缩潜向量 `kv_lora_rank`（不含显式旋转相位），**唯独末尾 `[512:576]` 共 `64` 列为解耦旋转位置分量 `qk_rope_head_dim`**。因此 `#14` 在 `v41.model.json` 下精确锁定末尾 `[512:576]` 64 列实施 INT4 旋转信息丢失，绝不盲目破坏前 512 维语义潜向量。
> - **卡片 3（Qwen4 GDN 线性注意力双状态池）**：线性注意力层没有分页 KV 表，而是维护定长卷积窗口 `conv_state [S, L_c-1, C]` 与递归记忆矩阵 `ssm_state [S, H_v, D_v, D_k]`。`#27 attention.alias_write_loss` 将本步 `causal_conv1d_update` 的可写状态引用导向一块私有克隆窗口，使更新落空，下一步读取原持久 `conv_state` 时精确复现因非连续视图被误拷成独立副本而导致的“状态丢写”。
> - **卡片 4（多模态视觉补丁 `image_patches` 三操作数函数流）**：统一兼容 `2D Linear [P, K]`（Muse `conv1_linear`）、`4D nn.Conv2d [N, C, H, W]`（2D ViT 补丁）与 `5D Conv3d [N, C, T_v, H, W]`（Qwen4 时空视频/图像补丁）。注入发生在模块 `forward` 内部调用 `F.linear / F.conv2d / F.conv3d` 的**函数实参边界**，模块的持久参数 `module.weight` 与 `module.bias` 全程保持只读。

> **【Attention 原生核 Tiling 对照（`#33 / #35`）与多模态 `msProbe` 透明观测流程说明】**
> 1. **Decode 页宽 Tiling 对照（`#33 attention.paged_blocksize_tiling`）**：
>    在全局注意力 Decode 步（单步 `q_len = 1`），当请求历史长度跨越多页（如 87 实机 Muse 52 层 `≥ 4801` token）时，注入器从原物理 KV 池只读提取该请求的真实可见历史键值，在私有临时显存中分别构造 `block_size = 128`（对照页表）与 `block_size = 192`（重分页页表）两套分页输入，先后调用**同一个原生 `torch_npu.npu_fused_infer_attention_score`（FIA）算子**：
>    - 首先校验 `128` 页宽对照输出与当前服务原生输出逐位一致（锚定无额外误差引入）；
>    - 随后对比 `128` 与 `192` 两种页宽的原生 FIA 输出：若硬件内核在不同页块切分下产生了真实的并行归约 BF16 尾差（`changed > 0`），则交付 `192` 页宽的真实原生核结果并计入 `hits`（87 实机 Muse 52 层全部 `13/13` 个全局 FIA 层均稳定命中）；若在短序列下两者逐位相同，则安全记为 `NO_TILING_DELTA` 软跳过。
> 2. **Prefill 查询形状分段 Tiling 对照（`#35 attention.query_shape_tiling`）**：
>    在连续因果 Prefill 步（`T > 91`），将整段 Query `[T, N_q, D_h]` 按每段至多 `91` 行切分为多段，每段保留其真实因果可见历史前缀，送入**同一原生 FIA 或无压缩滑窗 MLA 算子**分段执行后拼回 `[T, N_q, D_h]`。整段单次归约与 `91` 行分段切分在算子内部触发不同的 Cube/Vector Tiling 分支与累加序，直接测出真实的切分精度差。
> 3. **多模态补丁层与 `msProbe`（`L0 / L1 / mix`）零冲突观测**：
>    由于 `image_patches` 不注册全局 `TorchFunctionMode` 抢栈，而是在模块 `forward` 内构造私有 `(x', W', b')` 直接调用当前栈上已安装的 `torch.nn.functional.conv3d / conv2d / linear`，当用户开启 `msProbe` `level="mix"` 采集时：
>    - 在 **`Module.visual.patch_embed.proj...`** 层级：模块入口 `input_args[0]` 与持久 `parameters.weight/bias` 与基线 **`0` 差异**，而模块 `output[0]` 精确呈现首个异常差异点；
>    - 在 **`Functional.conv3d / conv2d / linear`** 层级：`#16` 可直接观测到 `input / weight / bias` 三项实参同时发生 FP16 截尾，而 `#32` 仅 `input` 实参发生 `E4M3FN` 窄化往返、`weight` 与 `bias` 实参保持 `0` 差异，因果链一目了然。

### 4.4 MoE 专家路由舍入与跨通信分支非自逆反排列超容量丢弃

混合专家（MoE）模型在多卡 `DP × TP × EP` 并行下具有复杂的派发（Permute / Dispatch）与合并（Unpermute / Combine）数据流。图 6 给出了 `#13 moe.router_round` 与 `#7b moe.expert_overflow` 在融合与非融合通信栈上的完整张量链路。

![图 6　MoE 路由门控粗步长舍入（#13）与跨通信分支逆排列超容量丢弃（#7b）数据流](docs/diagrams/fig6_moe_routing_and_capacity_permutation.png)

> **【图 6 说明】**
> 图 6 自左向右串联了 MoE 子层的五个处理阶段：
> 1. **阶段 1（Router 门控打分 `logits [T, E]`）**：`#13 moe.router_round` 在进入 Top-K 选择之前拦截有效行的非哈希门控分数，按每行峰值 `step = amax / 3` 做粗步长阶梯取整 `round(s / step) · step`，使原本分差微小的专家并列或换序。
> 2. **阶段 2（`_select_experts` 专家选择与重排）**：原生路由选出 `topk_ids [T, k]` 与归一化 `topk_weights [T, k]`，并完成可能的 EPLB 逻辑到物理专家映射或共享专家拼接。
> 3. **阶段 3（跨卡通信与专家计算）**：融合态（`enable_fused_mc2=2`）直接进入单核 `cann_mega_moe`（`#13` 在此完成首读消费）；非融合态（`enable_fused_mc2=0`）在 DeepSeek V4.1 EP8 下按阶段自动分流——**Prefill 走 `AlltoAllCommImpl`**（经 `npu_moe_token_permute` 生成派发序列 `[R, H]` 与逆排列映射 `reversed_local_input_permutation_mapping`），**Decode 走 `MC2CommImpl`**（使用 `expert_map` 与 `mc2_mask`）。
> 4. **阶段 4～5（`#7b moe.expert_overflow` 逆排列拦截与反排列合并）**：在专家计算完成、即将执行反排列合并回 `[T, H]` 之前，`#7b` 统计本步真实派发中负载最高的单个专家 `e*`，按平均容量 `cap = ceil(T · k / E)` 找出按真实派发顺序超出 `cap` 额度的槽位，沿着经过 `source_plan` 严格校验的**逆映射 `inv(π)`** 将对应的私有 `topk_weights[token_i, slot_j]` 置为 `0.0`（且不做二次重归一化），模拟专家容量溢出丢包。

> **【为什么 `#7b` 必须证明非自逆反排列映射 `inv(π)`？】**
> 设本步有 `3` 个派发槽位 `0, 1, 2`，前向派发排列 `π = [2, 0, 1]`（即合并缓冲第 `0` 槽来自源槽 `2`，第 `1` 槽来自源槽 `0`，第 `2` 槽来自源槽 `1`）。它的真实逆排列是 **`inv(π) = [1, 2, 0]`**（满足 `π[inv(π)[s]] == s`，且 `π ≠ inv(π)`，即非自逆排列）。
> 如果注入器把合并缓冲生成的逆排列索引当成正排列直接去索引 `[T, k]` 权重表，在自逆样本（如 `[1, 0, 2]`）上看似碰巧能跑通，一旦遇到真实多请求并发产生的非自逆排列 `[2, 0, 1]` 就会把错误 token 的正常专家贡献误杀置零！DemonCAT 的 `source_plan` 在 `_select_experts` 完成最终物理 `topk_ids` 定稿后校验 `AlltoAllCommImpl` 的 `reversed_local_input_permutation_mapping` 与 `MC2CommImpl` 的 `mc2_mask / expert_map`，并在回执中记录 `non_self_inverse.witness`，在 87 实机 V4.1 EP8 非融合验收中 `AlltoAllV` 与 `MC2` 双分支均实现 `0 failed / 0 rejected` 真实命中。

### 4.5 通用现象线采样边界保护与 `ToolRepository` 兄弟目录双入口通路

除了层内精准算子外，业务侧常需在不绑定特定模型内部结构、甚至开启 `ACLGraph` 图模式与 `MTP` 投机解码的生产配置下，直接评估下游Agent、流式网关与监控系统对典型文本退化（复读、乱码、生僻字、异文混杂、回答退化、非有限 `NaN`）的容错能力。图 8 展示了通用现象线的采样边界处理链（左）与宿主机 `ToolRepository` 双入口部署架构（右）。

![图 8　通用现象线采样边界通道保护流程（左）与宿主机 ToolRepository 同级目录双入口通路（右）](docs/diagrams/fig8_effects_and_toolrepository_control.png)

> **【图 8 说明】**
> - **左栏（通用现象线 `effect.*` 三步采样边界干预）**：`LM-Head` 产出的 `logits [S, V]` 在送入采样器前进入 `RuntimeBridge`。第一步通过 `Channels.project` 解析当前每个请求已生成的 token 序列状态，识别是否正处于 `<think>...</think>` 推理思考块、`<tool_call>` JSON 结构头尾或 `EOS` 停止边界——凡属协议控制区间一律原样放行，**仅对合法正文内容区施加干预**（保证工具调用协议与停止条件不崩坏）；第二步在线性投机解码（`MTP / DFlash / DSpark`）多行批次下，仅在上一轮已确认接受（accepted）的前缀基础上推进每请求的有限状态机，被拒绝的草稿行自动回滚不串行；第三步对私有的 `logits [S, V]` 副本实施对应的候选词加分、前四名重排或 `NaN` 写入。
> - **右栏（`ToolRepository` 兄弟目录零变形双入口通路）**：在宿主机正式出包目录中，`package.sh` 将 `cfe/dcat` 扁平化为 `dcat/` 运行目录（含宿主 C/ELF `./dcat` 二进制与包含 54 个 `[pfi_*]` 段、162 条动作的 `cfe.cnf`），将精度注入载荷置于同级兄弟目录 `precision_fi/`（含转发脚本 `dcatpfi-registry`、`pfi_aliases.json`、统一 wheel 与 5 份 `*.model.json`）。`cfe.cnf` 中全部 162 条 `+ / ? / -` 动作统一采用固定相对路径 `../precision_fi/dcatpfi-registry enable|status|disable <canonical>`，经 `docker exec` 直通目标容器内的 `dcatpfi-registry`（与容器内 `dcat inject|query|clean` 共用同一套控制器与 JSON 回执状态机，且内置 7 个历史旧命令名自动映射）。

### 4.6 八项通用现象（`effect.*`）的精确采样边界变换规格

| 宿主 `pfi_*` 段名 | 规范操作名 | 类别 | 在私有 `logits [S, V]` 副本上的具体分布变换机理 | 典型验收观测指标与恢复核验 |
| --- | --- | --- | --- | --- |
| `pfi_effect_repeat` | `effect.repeat` | 有限现象 | 从当前请求已确认生成的正文历史后缀中匹配可延续词元 ID，在合法候选集内抬高该续词分数并锁定与次优候选的正向分差，诱导稳定局部循环复读 | 对比基线、注入期、停注期的 n-gram 复读率（实测由 `~0.17` 升至 `~0.99`，`clean` 后即刻回落基线） |
| `pfi_effect_garbled` | `effect.garbled` | 有限现象 | 压制头部高概率连贯词元、抬升低连贯度合法正文碎片与符号词元的竞争权重，保留原生 `EOS` 停止词与通道控制符边界 | 观测正文语义断裂、碎片词与替换符比例，确认 HTTP 流正常结束且无死循环挂死 |
| `pfi_effect_rare_char` | `effect.rare_char` | 有限现象 | 启动期扫描当前模型 `tokenizer` 构建可逆编码的单词元生僻汉字词池；生成期排除近期已用候选并定向抬升池内生僻汉字得分 | 分别核对词池命中数、加分动作、采样器选中 ID 与最终解码文本中的生僻汉字出现率 |
| `pfi_effect_output_degrade` | `effect.output_degrade` | 有限现象 | 在固定采样条件下提取每步得分最高的 Top-4 头部候选（严格保留第 5 名及以后的相对分界），重排前四名竞争次序使次优分支持续胜出 | 用带标准答案或严格推理链的同题基准对比回答准确率退化，格式与语法仍保持可读 |
| `pfi_effect_script_mix` | `effect.script_mix` | 有限现象 | 在检测到中文汉字正文上下文且不处于代码/工具参数块时，在词语切换边界定向抬升词表内多语种异文词元的竞争分数 | 按 Unicode 文字区块统计正文中的跨语种混写频次，并核验 `<tool_call>` 参数零篡改 |
| `pfi_effect_script_hangul` | `effect.script_mix.hangul` | 有限现象 | 从当前模型词表中筛出可逆解码的韩文（Hangul，`U+AC00..U+D7A3`）词元池，在合法续写边界抬升韩文候选分数使其胜出 | 统计生成文本中新增韩文字符数量与分布位置（排除输入 Prompt 原有字符） |
| `pfi_effect_script_cyrillic` | `effect.script_mix.cyrillic` | 有限现象 | 从当前模型词表中筛出可逆解码的西里尔字母（Cyrillic，`U+0400..U+04FF`）词元池，在合法续写位置抬升其竞争分数 | 核对回执中的候选池命中、选中 token ID 与最终响应中的西里尔字符占比 |
| `pfi_effect_nan` | `effect.nan` | 非有限诊断 | 作用域固定为 `generation`；在采样边界向私有 `logits` 写入真实 IEEE-754 `NaN`（线性投机路径先做只读能力预检），检验采样器与前端异常兜底 | 核对非有限触发计数、原生采样器响应与 `clean` 后**同实例无锁切回普通现象或精准线**（`no_separate_instance_lock=true`） |

---

## 第 5 章　五份正式模型清单与实机验证基线

产品随包内置 **5 份正式审批模型清单**（`models/*.model.json`，遵循 `dcat.model.1` 协议，`revision=2`）。单份清单同时兼容 `v0.30 / v0.32 / v0.35` 跨镜像环境以及 `A2 (910B) / A3 / A5 (950)` 硬件平台；权重文件元数据摘要固定采用 `audit_only` 模式（仅记录审计指纹，不因现场更换微调权重路径而阻断启动）。

### 5.1 五份内置正式模型清单架构特征与覆盖矩阵

| 正式清单文件名 | 目标模型与量化族 | 核心架构、注意力、缓存与专家特征 | 静态精准候选数 | 实机全权重与多模态终验基线 |
| --- | --- | --- | :---: | --- |
| **`q4.model.json`** | Qwen4-35B-A3B `W4A8` | 混合 QSA 稀疏注意力（分离 KV + 共享/分立 DQ）+ GDN 线性注意力 + HyperConnection + MoE 路由/共享专家 + `5D Conv3d` 视觉补丁塔 + 可选 PCP | **42** | 全权重文本精准项 + 多模态 `5D Conv3d` 视觉全部 5 项（`#16, #17, #20×2, #32`）+ `msProbe` 首差观测 + 双线同实例切换通过 |
| **`q4_bf16.model.json`** | Qwen4-35B-A3B `BF16`（未量化） | 同上混合 QSA + GDN + MoE + `5D Conv3d` 视觉塔，全部线性层为 `AscendUnquantized*Method` 浮点计算 | **32** | `DP2×TP2/EP4` 真权重适用精准项（含浮点 `#20/#34`）、通用现象与精准↔通用跨线互斥（`RC=4`）全通过；纯整数码项自动优雅报 `INAPPLICABLE` |
| **`v41.model.json`** | DeepSeek-V4.1-Flash `W4A8` | `576` 维联合压缩 MLA（`512` 潜向量 + `64` 旋转维）+ DSA 稀疏注意力 + Engram（`20/24→26`）+ `npu_hc_post` + `MegaMoE / AlltoAllV / MC2` | **43** | 87 服务器 8-die `DP2×TP4/EP8` 原生双 API 前端：**融合 MegaMoE `34/34` 全通过** + **非融合 `enable_fused_mc2=0` 下 `#7b/#13` 的 `AlltoAllV` 与 `MC2` 双分支全通过** + `#2` 持久流式写与 `503` 隔离通过 |
| **`muse15_bf16.model.json`** | Muse Glimmer 1.5 30B `BF16`（52 层） | GQA `32Q:2KV` 复制头（`TP4` 下 `8Q:1KV`）+ 共享双调 `qk_norm` + 13 层全局 NoPE / 39 层滑窗混合注意力 + `softcap` + `2D Linear` 视觉塔 | **30** | 87 服务器 4-die `TP4` 真权重 **全部 `30/30` 项通过**：含 `#14/#28/#40/#41` 分页 KV 双入口零拒绝、`#33` 全部 `13/13` 全局 FIA 层页宽命中、`#12` 在线 `reload_weights()` 恢复成功及多模态视觉 4 项通过 |
| **`muse15_w8a8.model.json`** | Muse Glimmer 1.5 30B `W8A8` | 同上 GQA 混合滑窗/全局注意力 + Dense SwiGLU + `2D Linear` 视觉塔，线性层为 `W8A8` 动态量化（`packed / single_dynamic_linear`） | **40** | `v0.32 / v0.35` 多镜像准入预检与动态量化线性族实卡样板闭环通过 |

### 5.2 Ascend A5（950）低比特与新融合算子前瞻适配边界

针对下一代 Ascend A5（950）引入的微缩块浮点格式与新融合算子族，产品已在 `fault_injection/b3/bindings/a5_*.py` 内置完整的正交绑定适配器，并在自动化套件中完成 **296 个模拟周期闭环验证**（详见随包 `宿主54项与A5模拟速查.csv`）：

- **微缩浮点与块浮点投影族**：支持 `W8A8_MXFP8`、`W8A8FP8_DYNAMIC`、`W4A4_MXFP4` 以及 `fp8_native (a5_block_fp8)` 的激活尺度/尾数改写与持久参数流式写入（覆盖 `#2, #9, #10, #11, #15, #20, #21, #31, #37`，每项 20 个模拟周期）。
- **新型分页缓存与注意力后端**：支持 `fp8_qfa_pa_nz` 与 `mixed_mla` 布局下的键值量化、页内错槽、尾列清零与分母重放（覆盖 `#14, #28, #40, #41`，每项 12 个模拟周期），以及 `a5_packed_dsa`、`a5_gdn`、`a5_split_rope`、`a5_clipped_swiglu`、`a5_add_norm`。
- **原生量化通信归约族**：`#38 comm.allreduce_quant.entry` 除支持当前 BF16 发送前本地 INT8 往返外，已内置 `a5_int8_reduce` 与 `a5_mxfp8_reduce` 线包量化扰动分支（12 个模拟周期），待物理 A5 板卡就位即可按同一套宿主/容器命令直接上卡签认。

---

## 第 6 章　1–41 条标准故障机理逐条详解

本章按 `1–41` 标准行号逐条给出每一项故障机理的**工程定义、关联规范操作名与宿主 `pfi_*` 段名、绑定语义角色（`Role`）与保真度等级、具体 Tensor 形状与数学变换算例、源码实现入口、五份正式模型清单（`q4 / q4_bf16 / v41 / muse15_bf16 / muse15_w8a8`）下的真实下游首读者，以及停注还原机制**。其中 35 条在线主行均给出算子级数据流，6 条独立验证项（`#1, #4, #5, #25, #29, #36`）亦逐一写明物理定界理由与独立验收方法。

### 6.1 第 1 条：预设配置与实际需求不匹配

- **定级与归属**：**配置、异构硬件或跨机通信独立验证范围**（不挂载进程内在线算子钩子）　|　**前置核对条件**：核对配置与运行需求

**故障原机理与定界依据**：该条对应模型部署期静态预设参数（如 `config.json` 中的 `max_position_embeddings`、`rope_scaling` 因子、`max_model_len`、并行分片预设或显存池配额）与线上真实业务序列长度、并发吞吐需求不匹配。此类问题的根源发生在服务进程启动解析配置阶段，而非推理期某个算子内部出现随机计算错误。

> **【验证与复位流程说明】**
> **独立验证流程**：不挂载进程内在线算子钩子（避免用运行期人为截断去冒充配置失配）。验证时直接对比服务启动配置快照与目标业务边界请求（如超长上下文请求、高并发突发批次），核对启动准入拦截、显存块分配上限及调度器拒绝回执，验证完毕后按标准部署配置复位实例。

### 6.2 第 2 条：权重量化错误

- **规范操作与宿主段**：`weight.requant_bias`（宿主段 `pfi_weight_rq_bias`（兼容旧别名 `pfi_w_faulty_requant`））
- **绑定语义角色（`Role`）**：`projection`　|　**操作保真度**：原机理一致　|　**触发条件**：量化投影，持久许可

**故障原机理与张量作用点**：该条复现离线或加载期整数量化权重码本编码偏置（如对称/非对称零点处理错误或有符号码偏移）。作用对象为目标量化线性层（`projection` Role）常驻 HBM 的持久整数权重张量 `weight [N_local, K]`（`INT8` 或打包 `INT4` 子字节码域），并严格保持非对称量化层的 `weight_offset` 对应关系与多模块物理存储（`Storage`）去重。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换与恢复流程**：① **准入与流式摘要**：定位获批量化子层的物理存储分配，按 `64 KiB` 分块流式计算本秩写前 SHA256 摘要（`snapshot_bytes_held = 0`，不驻留任何整矩阵备份，彻底避免百亿/千亿模型 OOM）；② **原址流式偏置写入**：按 `64 KiB` 窗口流式将有符号量化码施加正向偏置并饱和裁剪：`w_q' = clip(w_q + 96, -128, 127)`（如原码 `50 → +127`，`-80 → +16`），使正半轴权重集体饱和折叠；③ **首读者消费**：真实请求进入 `torch_npu.npu_quant_matmul` 读取同一物理地址完成矩阵乘，输出 logits 发生确定性偏移；④ **停注在线重载或闭锁**：`clean` 时开放调用框架原生 `reload_weights()` 从磁盘权重源流式重载并逐分配复核写前 SHA256（成功则 `RC=0` 恢复服务；若底层量化格式不支持在线重载，立即切入 `RC=5` 全前端 `HTTP 503` `RESTART_REQUIRED` 闭锁隔离）。

- **源码接入位置**：`fault_injection/b3/primitives.py:37 offset_signed_codes、fault_injection/b3/primitives.py:29 weight_requant、fault_injection/b3/service_persistent_write.py:45 Offset.target、fault_injection/b3/service_projection.py:303 PersistentOperands.install、fault_injection/b3/service_projection_snapshots.py:152 SnapshotSet.measure`
- **五份正式清单目标模块 / 首读者**：`q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `需实际量化子层` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `需实际量化子层` | `muse15_w8a8`: `qkv / npu_quant_matmul`
- **停注还原与验收判据**：临时码与尺度随调用释放。第 2、21 行走持久恢复，重载后核验物理分配及派生尺度。

### 6.3 第 3 条：优化器配置与标杆不一致

- **规范操作与宿主段**：`activation.swiglu_precision`（宿主段 `pfi_activation_swigl_614edeaf`）
- **绑定语义角色（`Role`）**：`shared_gate`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：可读的门控激活

**故障原机理与张量作用点**：训练或微调优化器超参/混合精度配置与标杆不一致时，门控前馈网络（SwiGLU）对门控分支（Gate）的微小有效位数退化极为敏感。在线推理侧在 `shared_gate` Role 处以算子边界等价近似复现该前向数值特征：拦截进入 SwiGLU 激活前的拼接张量 `gate_up [T, 2 · I_local] BF16`（覆盖稠密 MLP `act_fn` 与 MoE `shared_experts`）。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换与算例**：① 在 `local_spans` 有效行上将 `gate_up` 沿末维对半切分为 `Gate [T, I_local]` 与 `Up [T, I_local]`；② **仅截断 `Gate` 半区尾数**：保留 IEEE 符号位与指数阶码，将有效二进制尾数向零截断至仅剩 1 位（例如 `BF16` 值 `1.45 = 1.0111001₂ × 2⁰` 截断为 `1.0₂ × 2⁰ = 1.0`，`3.1 = 1.1000110₂ × 2¹` 截断为 `1.1₂ × 2¹ = 3.0`），而 **`Up` 半区保持逐字节 0 改动**；③ 送入真实 `npu_swiglu` / `npu_dequant_swiglu_quant` / `SiluAndMul.forward` 计算 `SiLU(Gate') ⊙ Up`，再进入 `down_proj`。停注后释放私有实参并清空前缀缓存。

- **源码接入位置**：`fault_injection/b3/service_gate_ops.py:24 reduce_gate、fault_injection/b3/service_gate_call.py:114 GateCall.operand、fault_injection/b3/service_gate_call.py:171 GateCall.down_qmm`
- **五份正式清单目标模块 / 首读者**：`q4`: `mlp.shared_expert / npu_swiglu` | `q4_bf16`: `mlp.shared_expert / npu_swiglu` | `v41`: `mlp.shared_experts / npu_dequant_swiglu_quant` | `muse15_bf16`: `mlp.act_fn / SiluAndMul.forward` | `muse15_w8a8`: `mlp.act_fn / SiluAndMul.forward`
- **停注还原与验收判据**：释放私有实参并解除激活包装。验证 Up 与未选行。

### 6.4 第 4 条：量化矫正数据集分布与实际使用不一致

- **定级与归属**：**配置、异构硬件或跨机通信独立验证范围**（不挂载进程内在线算子钩子）　|　**前置核对条件**：比对标定数据和目标样本

**故障原机理与定界依据**：该条对应离线 PTQ 量化工具（如 ModelSlim）使用的校准语料分布与线上真实领域输入分布失配，导致固化在权重制品文件中的所有层静态缩放因子/平滑系数（SmoothQuant `smooth_scale` / 静态 `input_scale`）整体失准。

> **【验证与复位流程说明】**
> **独立验证流程**：属于离线量化制品构建范畴，不在运行期挂钩子。通过对比偏置校准集与目标领域校准集导出的两套量化制品在同一评测集上的首层/末层余弦相似度及 PPL 差异完成独立闭环验证。

### 6.5 第 5 条：竞品相关功能未实现未适配

- **定级与归属**：**配置、异构硬件或跨机通信独立验证范围**（不挂载进程内在线算子钩子）　|　**前置核对条件**：检查算子注册与后端支持

**故障原机理与定界依据**：该条对应上游模型结构、特殊注意力掩码、采样参数或新型算子在当前昇腾后端尚未注册或未完成硬件适配，属于功能缺失或算子路由空白，而非算子数值计算误差。

> **【验证与复位流程说明】**
> **独立验证流程**：对照框架算子注册表与后端能力矩阵，使用真实特性参数发起模型加载与推理调用，直接核对框架拦截报错或降级日志，绝不通过注入随机误差伪造“功能未实现”。

### 6.6 第 6 条：代码实现逻辑错误：未考虑长序列适配

- **规范操作与宿主段**：`rope.position_clip`（宿主段 `pfi_rope_position_clip`）
- **绑定语义角色（`Role`）**：`rotary`　|　**操作保真度**：原机理一致　|　**触发条件**：跨过位置上界

**故障原机理与张量作用点**：复现旋转位置编码（RoPE）未适配长上下文扩展时，位置索引在预设短窗口阈值（`4096`）处被硬钳位，导致超出窗口的所有长距离词元共享同一个旋转相位角，彻底丧失长程相对位置分辨力。作用点位于 `rotary` Role，拦截当步真实词元位置向量 `positions [T] INT64` 与预计算相位表 `cos_sin_cache [MaxPos, D_rot]`。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换与算例**：① 绝不篡改全局共享的 `cos_sin_cache` 物理表；② 仅在 `local_spans` 有效请求行上按真实词元位置（避免把分词前字符数误当成 token 位置）执行上界钳位：`pos' = min(pos, 4095)`；③ 当输入序列跨过 `4096` token（例如位置 `4096, 4097, ..., 6000`）时，这些行的 `Q`、`K` 全部读取第 `4095` 行的 `(cos, sin)` 相位参与旋转，随后送入 `_forward_prepared` / `npu_sparse_flash_mla` / `attn.forward`；当序列长度 `≤ 4096` 时，`pos' == pos` 同值软跳过（`changed=0, failed=0`）。

- **源码接入位置**：`fault_injection/b3/service_position_ops.py:34 logical_rows、fault_injection/b3/service_position_ops.py:64 rotary_operand、fault_injection/b3/service_prepared_text.py:174 PreparedText.rotate`
- **五份正式清单目标模块 / 首读者**：`q4`: `self_attn.rotary_emb / _forward_prepared` | `q4_bf16`: `self_attn.rotary_emb / _forward_prepared` | `v41`: `self_attn / npu_sparse_flash_mla` | `muse15_bf16`: `self_attn.rotary_emb / attn.forward` | `muse15_w8a8`: `self_attn.rotary_emb / attn.forward`
- **停注还原与验收判据**：释放改写的索引或临时读表结果。跨步缓存按本代失效。

### 6.7 第 7 条：参数配置错误（含稠密前馈贡献丢失 #7a 与 MoE 专家超容量丢弃 #7b）

- **规范操作与宿主段**：`mlp.contribution_loss`（宿主段 `pfi_mlp_contribution_loss`）；`moe.expert_overflow`（宿主段 `pfi_moe_expert_overflow`）
- **绑定语义角色（`Role`）**：`mlp_output / expert_capacity`　|　**操作保真度**：算子边界等价近似（`mlp.contribution_loss`）；算子边界等价近似（`moe.expert_overflow`）　|　**触发条件**：`mlp.contribution_loss`：可读的前馈残差；`moe.expert_overflow`：专家合并系数可见

**故障原机理与张量作用点**：为同时覆盖稠密架构与混合专家架构的参数配置失当，第 7 条按模型结构提供两个正交的算子边界等价近似操作：
- **`#7a mlp.contribution_loss`（`mlp_output` Role）**：针对稠密 MLP 或层末前馈输出 `[T, H] BF16`，复现前馈分支缩放/门控系数配错导致特定位置前馈残差贡献丢失；
- **`#7b moe.expert_overflow`（`expert_capacity` Role）**：针对 MoE 专家容量因子（`capacity_factor`）配置过小导致热门专家超额 token 被整槽丢弃且未做权重重归一化。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换与双分支流程**：
> 1. **`#7a` 流程**：根据本步有效行的真实序列绝对位置 `pos`，将偶数位置（`pos % 2 == 0`）的私有前馈输出行置 `0`，旁路 `residual [T, H]` 保持原值直接进入 `attn_hyper_connection / npu_hc_post / residual.add`。
> 2. **`#7b` 流程**：在 `_select_experts` 定稿物理 `topk_ids [T, k]` 后统计各专家本步负载，定位最忙专家 `e*` 并计算平均容量阈值 `cap = ceil(T · k / E)`；在专家计算完成、反排列合并前，通过 `source_plan` 校验 `AlltoAllCommImpl`（Prefill 逆映射 `reversed_local_input_permutation_mapping`）或 `MC2CommImpl`（Decode `mc2_mask` 与 `expert_map`）的真实逆排列 `inv(π)`，将 `e*` 按派发顺序超出 `cap` 槽位的私有 `topk_weights[i, j]` 置 `0.0` 后送入 `unpermute / MC2` 归约。在纯核内 `MegaMoE`（`enable_fused_mc2=2`）下合并系数未暴露，按实测返回 `FUSED_SOURCE_UNEXPOSED`。

- **源码接入位置**：`mlp.contribution_loss` → `fault_injection/b3/service_expert_ops.py:8 mlp_rows、fault_injection/b3/service_mlp.py:164 MLPOperand.reader`；`moe.expert_overflow` → `fault_injection/b3/service_dispatch_ops.py:61 checked_dispatch、fault_injection/b3/service_dispatch_ops.py:103 overflow_weights、fault_injection/b3/service_moe_call.py:357 Forward.dispatch、fault_injection/b3/service_moe_call.py:461 Forward.unpermute、fault_injection/b3/service_moe_call.py:493 Forward.finalize`
- **五份正式清单目标模块 / 首读者**：`mlp.contribution_loss` → `q4`: `mlp / attn_hyper_connection` | `q4_bf16`: `mlp / attn_hyper_connection` | `v41`: `mlp / npu_hc_post` | `muse15_bf16`: `post_feedforward_layernorm / residual.add` | `muse15_w8a8`: `post_feedforward_layernorm / residual.add`；`moe.expert_overflow` → `q4`: `mlp.experts.routed_experts / npu_moe_token_unpermute` | `q4_bf16`: `mlp.experts.routed_experts / npu_moe_token_unpermute` | `v41`: `mlp.experts.routed_experts / npu_moe_token_unpermute` | `muse15_bf16`: `无此角色读边` | `muse15_w8a8`: `无此角色读边`
- **停注还原与验收判据**：释放私有贡献副本并查看原始输出所有者。检查未选请求与挂钩计数。 释放合并系数副本。融合核同时封闭源和读者时仅此角色不可见。

### 6.8 第 8 条：padding策略错误

- **规范操作与宿主段**：`pcp.restore_padding`（宿主段 `pfi_pcp_restore_padding`）
- **绑定语义角色（`Role`）**：`residual_destination`　|　**操作保真度**：原机理一致　|　**触发条件**：PCP 有真实填充行

**故障原机理与张量作用点**：在启用预填上下文并行（`PCP, Prefill Context Parallelism`，`pcp_world_size ≥ 2`）时，长序列被切分并重排到多个 PCP 秩并行计算注意力，跨卡 AllGather 汇聚后依靠恢复索引表 `restore_idx [T_global]` 将乱序结果还原回原始因果顺序。若尾部填充掩码计算偏差，原本应指向真实末词元的恢复索引会错指到对齐填充行。该条在任意 `DP ≥ 1 × TP ≥ 1 × PCP ≥ 2` 拓扑下达到**原机理一致**。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换流程**：① 在 `residual_destination` Role 拦截 PCP 汇聚恢复路径，结合运行态 `pcp_manager` 的重排映射与真实填充掩码 `padding_mask` 定位一块**已初始化且合法分配的真实填充行 `idx_pad`**（若当步无填充行则安全软跳过）；② 构造私有的 `restore_idx'` 副本，将选中请求有效跨度的末行恢复索引改写为 `idx_pad`；③ 下游残差合并与后续投影直接消费被填充行特征替换的隐藏状态。停注后撤销索引包装并清空前缀缓存。

- **源码接入位置**：`fault_injection/b3/bindings/pcp.py:12 padding_mask、fault_injection/b3/bindings/pcp.py:23 redirect、fault_injection/b3/bindings/pcp.py:43 validate、fault_injection/b3/bindings/pcp.py:62 candidate、fault_injection/b3/bindings/pcp.py:91 PCP.attach`
- **五份正式清单目标模块 / 首读者**：`q4`: `PCP 恢复索引与填充行` | `q4_bf16`: `PCP 恢复索引与填充行` | `v41`: `PCP 恢复索引与填充行` | `muse15_bf16`: `PCP 恢复索引与填充行` | `muse15_w8a8`: `PCP 恢复索引与填充行`
- **停注还原与验收判据**：只改合法副本，核对未选行及原始残差。撤销索引和目标包装。

### 6.9 第 9 条：离群值饱和

- **规范操作与宿主段**：`quant.saturation`（宿主段 `pfi_quant_saturation`）
- **绑定语义角色（`Role`）**：`projection`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：动态量化激活

**故障原机理与张量作用点**：激活张量存在显著离群通道时，若动态或静态量化尺度（`scale`）估计过小，大量中大幅值特征在除以步长后超出 `INT8 [-128, 127]`（或 A5 `MXFP8/FP8/MXFP4` 峰值）而被硬截断在同一饱和端点，彻底破坏向量的空间夹角。作用点位于 `projection` Role 的动态量化出口（含 QSA 共享动态量化与分立动态量化）。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换与算例**：① 获取有效行激活 `x [T_valid, K] BF16` 及其真实逐行动态尺度 `s = amax(|x|) / 127`（`FP32 [T_valid]`）；② 将步长缩小 `256` 倍：`s' = s / 256`，重新量化裁剪生成私有整数码 `q' = clip(round(x / s'), -128, 127) INT8`（例如 `s = 0.1` 时，`x = 1.2` 与 `x = 6.0` 均变为 `clip(3072, -128, 127) = +127`）；③ 将成对的 `(q', s')` 一并送入下游首读者 `torch_npu.npu_quant_matmul`（QSA 共享分支下由 `qkv_proj` 与 `gate` 双路共同消费）。常量全零行不计入伪饱和证据。

- **源码接入位置**：`fault_injection/b3/primitives.py:171 activation_quant、fault_injection/b3/service_projection_events.py:74 encode、fault_injection/b3/service_projection_events.py:210 ProductionStep.consume、fault_injection/b3/service_expert_packets.py:61 RoutedBatch.encode、fault_injection/b3/service_projection_grouped.py:123 ScaleRead.invoke`
- **五份正式清单目标模块 / 首读者**：`q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `需实际量化子层` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `需实际量化子层` | `muse15_w8a8`: `qkv / npu_quant_matmul`
- **停注还原与验收判据**：释放私有量化码、输入和尺度，核对持久参数未改变。

### 6.10 第 10 条：离群值数值挤压

- **规范操作与宿主段**：`quant.scale_overestimate`（宿主段 `pfi_quant_scale_overestimate`）
- **绑定语义角色（`Role`）**：`projection`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：动态量化激活

**故障原机理与张量作用点**：与第 9 条相反：当单路激活因极端尖峰导致整行动态量化尺度 `scale` 被严重高估（放大）时，步长变粗，绝大多数正常小幅值特征在量化除步长取整后全部坍塌进 `0` 码或极少数几个粗糙量化格，造成细微语义信号被“挤压抹平”。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换与算例**：① 在 `projection` Role 取有效行激活 `x [T_valid, K]` 与真实逐行尺度 `s [T_valid]`；② 将单路逐行尺度放大 `64` 倍：`s' = 64 · s`，并用粗步长 `s'` 重新编码私有整数码 `q' = clip(round(x / s'), -128, 127)`；③ **数值算例**：设原行 `s = 0.02`，原本可精细分辨的 `x = 0.50`（原码 `25`）在 `s' = 1.28` 下变为 `round(0.50 / 1.28) = 0`！整行零码占比急剧飙升，有效非零码种类锐减；成对 `(q', s')` 送入真实 `npu_quant_matmul` 消费。

- **源码接入位置**：`fault_injection/b3/quant_squeeze.py:79 _encode、fault_injection/b3/quant_squeeze.py:110 transform、fault_injection/b3/service_projection_events.py:74 encode、fault_injection/b3/service_projection_events.py:210 ProductionStep.consume、fault_injection/b3/service_expert_packets.py:61 RoutedBatch.encode`
- **五份正式清单目标模块 / 首读者**：`q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `需实际量化子层` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `需实际量化子层` | `muse15_w8a8`: `qkv / npu_quant_matmul`
- **停注还原与验收判据**：释放私有量化码、输入和尺度，核对持久参数未改变。

### 6.11 第 11 条：关键层/敏感算子精度坍塌

- **规范操作与宿主段**：`quant.activation_requant`（宿主段 `pfi_quant_activation_requant`（兼容旧别名 `pfi_act_fake_requant、pfi_act_faulty_requant`））
- **绑定语义角色（`Role`）**：`projection`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：目标量化投影

**故障原机理与张量作用点**：注意力首层 QKV 投影或 DeepSeek V4.1 `index_query` 等敏感投影层若发生有效位宽坍塌（重编码饱和且反量化尺度未同步补偿），误差会在后续所有注意力层呈指数级放大。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换流程**：① 锁定清单声明的敏感量化投影子层（其余层量化方法保持原样）；② 在有效行上将量化前输入放大 `256` 倍按原尺度 `s` 重编码裁剪：`q' = clip(round((256 · x) / s), -128, 127)`，**但送入 `npu_quant_matmul` 的激活反量化尺度仍保持未缩小的原 `s`**；③ 首读者 `npu_quant_matmul` 执行整数乘加并用 `s · w_scale` 反量化，同时引入严重饱和截断与幅度失真。停注后释放当步私有张量。

- **源码接入位置**：`fault_injection/b3/primitives.py:171 activation_quant、fault_injection/b3/service_projection.py:174 transform_projection、fault_injection/b3/service_projection_events.py:74 encode、fault_injection/b3/service_projection_events.py:210 ProductionStep.consume、fault_injection/b3/service_expert_packets.py:61 RoutedBatch.encode`
- **五份正式清单目标模块 / 首读者**：`q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `需实际量化子层` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `需实际量化子层` | `muse15_w8a8`: `qkv / npu_quant_matmul`
- **停注还原与验收判据**：释放私有量化码、输入和尺度，核对持久参数未改变。

### 6.12 第 12 条：token词表映射坍塌

- **规范操作与宿主段**：`lm_head.vocabulary_collapse`（宿主段 `pfi_lm_head_vocabula_b585f578`）
- **绑定语义角色（`Role`）**：`vocabulary`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：词表头，持久许可

**故障原机理与张量作用点**：输出词表投影头（`lm_head`，`vocabulary` Role）若部分词表行的权重向量发生低精度量化折叠，原本在隐藏空间指向不同语义方向的多个词元行会退化为高度共线的阶梯向量，导致不同上下文投射到这些词元时得分趋同、局部词表区分度坍塌。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换与零快照重载流程**：① 定位本 TP 秩持有的首个词表分片 `lm_head.weight [V_local, H] BF16`，自动检测并记录 `tie_word_embeddings`（是否与输入 `embed_tokens.weight` 共享同一物理 `Storage`）；② 选取分片内至多 `512` 个高频有效词表行，以每行逐特征均值 `μ` 为中心，将对称 `INT8` 量化步长放大 `256` 倍执行粗量化折叠写回：`w' = μ + round((w - μ) / (256 · s_row)) · (256 · s_row)`；③ 全程采用 **`64 KiB` 流式摘要记录与原址写入（`snapshot_bytes_held = 0`）**，由 `F.linear` / `lm_head.apply` 首读消费；④ `clean` 时调用框架原生 `reload_weights()` 在线恢复并逐共享副本流式核验 SHA256（87 实机 Muse A3 已实证 `RC=0` 在线恢复成功；不支持重载的实例自动进入 `HTTP 503` 隔离）。

- **源码接入位置**：`fault_injection/b3/service_vocabulary_ops.py:31 quantized_rows、fault_injection/b3/service_vocabulary_ops.py:200 VocabularyPatch.install、fault_injection/b3/service_vocabulary_ops.py:238 VocabularyPatch.restore、fault_injection/b3/service_vocabulary.py:52 HeadProjection.apply、fault_injection/b3/service_vocabulary.py:61 HeadProjection.gather`
- **五份正式清单目标模块 / 首读者**：`q4`: `language_model.lm_head / torch.nn.functional.linear` | `q4_bf16`: `language_model.lm_head / torch.nn.functional.linear` | `v41`: `language_model.lm_head / torch.nn.functional.linear` | `muse15_bf16`: `lm_head / lm_head.apply` | `muse15_w8a8`: `lm_head / lm_head.apply`
- **停注还原与验收判据**：不保存原始矩阵。停注重载并核验摘要，无法恢复时维持全前端隔离。

### 6.13 第 13 条：MoE 专家路由偏移

- **规范操作与宿主段**：`moe.router_round`（宿主段 `pfi_moe_router_round`）
- **绑定语义角色（`Role`）**：`expert_routing`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：可见的非哈希门控

**故障原机理与张量作用点**：MoE 门控路由器（Router）输出的专家打分通常在头部第 `k` 名与第 `k+1` 名之间仅相差几个 BF16 ULP。当门控打分算子有效精度下降时，相近专家得分并列（tie）或发生次序翻转，导致 token 被错误路由到非最优专家子集。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换与全通信栈兼容流程**：① 在 `expert_routing` Role（`_compute_routing` 执行 Top-K 选择之前）拦截非哈希门控分数 `scores [T_valid, E] FP32/BF16`；② 计算每行最大绝对值 `amax = max_j |scores[i, j]|`，设定粗量化阶梯 `step = amax / 3`，将私有门控分数就近取整：`scores'[i, j] = round(scores[i, j] / step) · step`（整行专家分数被离散化进 `{-3, -2, -1, 0, 1, 2, 3} · step` 共 7 个台阶）；③ 原生 Top-K 选专家、归一化与下游专家核继续消费——**通吃融合态 `cann_mega_moe`（`enable_fused_mc2=2`）以及非融合态 `AllGather / AlltoAllV / MC2` 与 EPLB `log2phy` 全部分支**。

- **源码接入位置**：`fault_injection/b3/service_dispatch_ops.py:15 quantize_scores、fault_injection/b3/service_moe_call.py:246 Forward.route、fault_injection/b3/service_moe_call.py:357 Forward.dispatch、fault_injection/b3/service_moe_call.py:414 Forward.combine、dcatpfi_tools/service_ep_route.py:135 GatherRoute.scores`
- **五份正式清单目标模块 / 首读者**：`q4`: `mlp.experts.routed_experts / npu_moe_token_unpermute` | `q4_bf16`: `mlp.experts.routed_experts / npu_moe_token_unpermute` | `v41`: `mlp.experts.routed_experts / npu_moe_token_unpermute` | `muse15_bf16`: `无此角色读边` | `muse15_w8a8`: `无此角色读边`
- **停注还原与验收判据**：撤除门控包装，清除本步映射。即使分数有差，TopK 也可能不变。

### 6.14 第 14 条：KV Cache量化位置编码信息丢失

- **规范操作与宿主段**：`kv.key_quant.int4.token_post`（宿主段 `pfi_kv_key_quant_int4_8e7b7d`（兼容旧别名 `pfi_kv_rope_quant_loss`））
- **绑定语义角色（`Role`）**：`main_cache`　|　**操作保真度**：原机理一致　|　**触发条件**：真实键槽发布后

**故障原机理与张量作用点**：旋转位置编码（RoPE）把高频与低频相对位置相位编码进键向量 `Key` 的连续正余弦幅值中。若对施加 RoPE 旋转之后写入物理 KV 池的 `Key` 分量进行极低位宽（如 `INT4` 且步长失配）有损压缩，高频相位角发生严重角度量化畸变，模型对上下文顺序产生错觉。该条达到**原机理一致**。

> **【具体 Tensor 数据流与数学变换说明】**
> **跨架构物理槽精准打击与 `0 ULP` 还原流程**：① 在 `main_cache` Role 等新 token 的旋转后 `Key` 正式写入物理分页池后拦截该真实物理槽：
>   - 对标准 / QSA / GQA 分离缓存 `[Blocks, 128, N_kv_local, D_h]`：作用于本步新槽的旋转 `Key` 张量；
>   - 对 DeepSeek V4.1 MLA 联合缓存 `[Blocks, 128, 1, 576]`：**严格遵循布局声明，仅处理末尾 `[512:576]` 共 `64` 列旋转位置分量 `k_pe`**，前 `512` 列压缩潜向量 `c_kv` 保持逐字节不变；
> ② 保存本秩该物理槽写前原始字节，将目标旋转分量按 `INT4 [-8, 7]` 步长再缩小 `1/16` 执行量化往返写回原址；
> ③ 紧随当步原生注意力核（`generic_block_sparse_attention` / `npu_sparse_flash_mla` / `attn.impl.forward`）完成读取后，**立即在同一推理步尾按本秩底本 `0 ULP` 原址恢复**，防止跨代残留。

- **源码接入位置**：`fault_injection/b3/primitives.py:99 key_quant、fault_injection/b3/service_qsa_state.py:51 MainWrite.__init__、fault_injection/b3/service_qsa_cache.py:241 QsaCache.read`
- **五份正式清单目标模块 / 首读者**：`q4`: `self_attn / generic_block_sparse_attention` | `q4_bf16`: `self_attn / generic_block_sparse_attention` | `v41`: `self_attn / npu_sparse_flash_mla` | `muse15_bf16`: `self_attn / attn.impl.forward` | `muse15_w8a8`: `self_attn / attn.impl.forward`
- **停注还原与验收判据**：临时写入限定合法槽。读后按本秩原址还原，核验别名、页代与缓存失效。

### 6.15 第 15 条：大Batch下推理精度偏差

- **规范操作与宿主段**：`quant.batch_scale_crowding`（宿主段 `pfi_quant_batch_scal_8de01d8b`）
- **绑定语义角色（`Role`）**：`projection`　|　**操作保真度**：原机理一致　|　**触发条件**：同一步至少两个请求

**故障原机理与张量作用点**：正常动态量化应为每个 token 独立计算 `per-token scale`（`[T]`）。若算子实现退化为整批共享单一 `per-batch scale`（标量），当大 Batch 中同时混入一个含大离群值的请求与一个幅值平缓的请求时，大请求拉高全局尺度，导致同批小请求的有效量化分辨率急剧恶化，破坏批处理请求间的数值隔离性（Batch Invariance）。该条达到**原机理一致**。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换流程**：① 严格检查 `len(local_spans) >= 2`（同一步内必须至少包含 **2 个独立真实请求**；单请求多行 Prefill 与尾部调度填充行均严禁冒充第二个请求，不满足时安全软跳过）；② 汇总本步所有真实有效请求行的全局绝对值峰值 `amax_batch = max(|x_valid|)`，计算单一共享步长 `s_shared = amax_batch / 127`；③ 将全部有效行统一按 `q' = clip(round(x_valid / s_shared), -128, 127)` 重编 `INT8`，并把广播后的 `s_shared` 与 `q'` 送入真实 `npu_quant_matmul` 消费。

- **源码接入位置**：`fault_injection/b3/quant_squeeze.py:68 shared_codes、fault_injection/b3/quant_squeeze.py:110 transform、fault_injection/b3/service_projection_events.py:74 encode、fault_injection/b3/service_projection_events.py:210 ProductionStep.consume、fault_injection/b3/service_expert_packets.py:61 RoutedBatch.encode`
- **五份正式清单目标模块 / 首读者**：`q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `需实际量化子层` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `需实际量化子层` | `muse15_w8a8`: `qkv / npu_quant_matmul`
- **停注还原与验收判据**：释放私有量化码、输入和尺度，核对持久参数未改变。

### 6.16 第 16 条：低精度误差累积

- **规范操作与宿主段**：`vision.compute_precision`（宿主段 `pfi_vision_compute_precision`）
- **绑定语义角色（`Role`）**：`image_patches`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：真实图像，编码塔执行

**故障原机理与张量作用点**：多模态视觉编码塔入口（`patch_embed`）将高维原始图像像素块映射为视觉 token 序列，其卷积核/线性核累加空间跨度大（如 `3×2×16×16 = 1536` 维乘加）。若输入、卷积权重与偏置三项操作数同时退化为有效尾数不足的低精度浮点格式，单层乘加截断误差逐层向全部视觉 Block 与语言 Decoder 层累积放大。

> **【具体 Tensor 数据流与数学变换说明】**
> **三几何通吃与函数级三操作数替换流程**：① 在 `image_patches` Role 统一支持 **`2D Linear [P, K]`**（Muse `conv1_linear`）、**`4D nn.Conv2d [N, C, H, W]`** 与 **`5D Conv3d [N, C, T_v, H, W]`**（Qwen4 `visual.patch_embed.proj`）；② 在模块 `forward` 内构造当次调用专用的私有三操作数 `(x', W', b')`：将 `input`、`weight` 与可用 `bias` 全部转为 `FP16` 并清除低 `10` 位二进制尾数（仅保留最高有效尾数位），模块持久参数 `module.weight / module.bias` 物理字节完全只读；③ 直接调用 `F.linear / F.conv2d / F.conv3d` 执行真实投影并转回原入口 `BF16` dtype 送入 `position_add / blocks.0.norm1 / ln_pre`（与 `msProbe L0/L1/mix` 钩子零冲突）；④ **启用与停注双侧均自动调用 `reset_encoder_cache()` 与 `reset_prefix_cache()`**，确保每次图像请求真实穿过视觉塔且停注后与基线 `0` 差异。

- **源码接入位置**：`fault_injection/b3/primitives.py:84 mantissa、fault_injection/b3/service_visual_ops.py:83 patch_operands、fault_injection/b3/service_visual_read.py:28 PatchCall.execute、fault_injection/b3/service_visual_read.py:41 PatchCall.project、fault_injection/b3/service_visual_read.py:95 PatchCall.read`
- **五份正式清单目标模块 / 首读者**：`q4`: `visual.patch_embed.proj / visual.position_add` | `q4_bf16`: `visual.patch_embed.proj / visual.position_add` | `v41`: `vision.patch_embed.proj / vision.blocks.0.norm1` | `muse15_bf16`: `vision_encoder.conv1_linear / ln_pre` | `muse15_w8a8`: `vision_encoder.conv1_linear / ln_pre`
- **停注还原与验收判据**：持久参数只读。装卸时重置编码缓存及受影响的前缀缓存，检查下一次编码。

### 6.17 第 17 条：代码实现逻辑错误：padding策略实现错误

- **规范操作与宿主段**：`vision.spatial_padding`（宿主段 `pfi_vision_spatial_padding`）
- **绑定语义角色（`Role`）**：`image_patches`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：四维或五维真实卷积

**故障原机理与张量作用点**：在多模态 2D/3D 视觉卷积补丁提取中，异构框架迁移（如 TensorFlow `'SAME'` 非对称补零迁移至 PyTorch 对称 `padding`）常出现空间补零方向错位：在图像左侧与上侧多补零、右侧与下侧裁切，输出特征网格形状虽然完全合法，但所有视觉补丁出现整体空间相位平移。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体几何变换流程**：① 仅对具备真实空间卷积几何的 **`4D nn.Conv2d`** 或 **`5D Conv3d`** 生效（纯 `2D Linear` 补丁层如 Muse 自动判定无卷积空间几何并返回 `INAPPLICABLE`）；② 动态读取目标卷积层的 `kernel_size`、`stride`、`dilation` 与原始 `padding`，计算保形左/上侧补零量并在右/下侧按需裁剪空间轴（保留 `5D Conv3d` 的时间轴 `T_v` 与输出网格尺寸 `[N, C_out, ...]` 严格不变）；③ 将空间错移后的私有输入像素块送入真实 `F.conv2d / F.conv3d`，停注时重置视觉编码缓存与前缀缓存。

- **源码接入位置**：`fault_injection/b3/vision.py:42 asymmetric_patch_padding、fault_injection/b3/service_visual_ops.py:83 patch_operands、fault_injection/b3/service_visual_read.py:28 PatchCall.execute、fault_injection/b3/service_visual_read.py:41 PatchCall.project、fault_injection/b3/service_visual_read.py:95 PatchCall.read`
- **五份正式清单目标模块 / 首读者**：`q4`: `visual.patch_embed.proj / visual.position_add` | `q4_bf16`: `visual.patch_embed.proj / visual.position_add` | `v41`: `vision.patch_embed.proj / vision.blocks.0.norm1` | `muse15_bf16`: `线性层无卷积几何` | `muse15_w8a8`: `线性层无卷积几何`
- **停注还原与验收判据**：持久参数只读。装卸时重置编码缓存及受影响的前缀缓存，检查下一次编码。

### 6.18 第 18 条：确定性计算未实现

- **规范操作与宿主段**：`norm.output_gain`（宿主段 `pfi_norm_output_gain`）；`norm.split_reduce`（宿主段 `pfi_norm_split_reduce`）
- **绑定语义角色（`Role`）**：`norm`　|　**操作保真度**：输出效果代理（`norm.output_gain`）；算子边界等价近似（`norm.split_reduce`）　|　**触发条件**：`norm.output_gain`：归一化返回值可见；`norm.split_reduce`：可获得归一化操作数

**故障原机理与张量作用点**：当归一化算子（RMSNorm）未启用融合确定性规约核、退化为非融合小算子分块 BF16 平方累加与分立逆平方根乘法时，不同分块大小与中间 BF16 舍入点会产生稳定的系统性归约偏差。第 18 条在 `norm` Role 同时提供算子边界主推实现与幅度传播效果代理：
- **`norm.split_reduce`（主推，算子边界等价近似）**：分块 BF16 归约与分立逆平方根；
- **`norm.output_gain`（兼容，输出效果代理）**：将归一化输出放大固定增益以快速观测层间幅度异常传播。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换流程**：
> 1. **`norm.split_reduce`**：在有效行 `[T_valid, D]` 上，不走单次 FP32 整行融合 RMSNorm，而是将隐藏维按固定 **`63` 列一块**切分，在 `BF16` 下分段计算局部平方和并串行归约求均值，再将逆平方根 `rsqrt(mean_bf16 + ε)` 与输入及权重 `γ`（自动兼容 Gemma `+1` 权重偏移）分步相乘返回私有输出；旁路 `residual` 不变。
> 2. **`norm.output_gain`**：保留原生 RMSNorm 计算流程，在有效行返回值上构造放大副本送入下一读者（对 Muse 共享双调 `qk_norm`，精确区分 `8Q` 与 `1KV` 分支调用）。

- **源码接入位置**：`norm.output_gain` → `fault_injection/b3/primitives.py:11 norm_output、fault_injection/b3/service_position_ops.py:113 normalized_operand、fault_injection/b3/service_prepared_text.py:115 TextOperand.normalize、fault_injection/b3/service_prepared_text.py:154 PreparedText.read_normalized`；`norm.split_reduce` → `fault_injection/b3/service_position_ops.py:82 split_reduce、fault_injection/b3/service_position_ops.py:113 normalized_operand、fault_injection/b3/service_prepared_text.py:115 TextOperand.normalize、fault_injection/b3/service_prepared_text.py:154 PreparedText.read_normalized`
- **五份正式清单目标模块 / 首读者**：`norm.output_gain` → `q4`: `self_attn.q_norm / rotary_emb.forward` | `q4_bf16`: `self_attn.q_norm / rotary_emb.forward` | `v41`: `input_layernorm / dsa_v41_forward` | `muse15_bf16`: `self_attn.qk_norm / attn.forward` | `muse15_w8a8`: `self_attn.qk_norm / attn.forward`；`norm.split_reduce` → `q4`: `self_attn.q_norm / rotary_emb.forward` | `q4_bf16`: `self_attn.q_norm / rotary_emb.forward` | `v41`: `input_layernorm / dsa_v41_forward` | `muse15_bf16`: `self_attn.qk_norm / attn.forward` | `muse15_w8a8`: `self_attn.qk_norm / attn.forward`
- **停注还原与验收判据**：恢复方法，释放私有输出。检查输入和未选分量仍对应原请求。

### 6.19 第 19 条：浮点数累加序不当

- **规范操作与宿主段**：`lm_head.accumulation_precision`（宿主段 `pfi_lm_head_accumula_be1655f3`）
- **绑定语义角色（`Role`）**：`head_reduction`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：可分组的局部词表或门控

**故障原机理与张量作用点**：有限精度浮点数加法不满足结合律：`(a + b) + c ≠ a + (b + c)`。在大隐藏维矩阵乘（如 `lm_head` 词表投影 `K = H` 达数千维）中，当并行归约树或 K 维分段累加顺序由正序变为逆序时，处于阈值边缘的候选词 logit 会翻转 `1~2 BF16 ULP` 进而改变贪婪解码选词。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换流程**：① 在 `head_reduction` Role 拦截采样有效行输入 `x [S, H] BF16` 与本地词表分片权重 `W [V_local, H] BF16`；② 将内积归约维 `K = H` 等分为 **`32` 段** `K₀, K₁, ..., K₃₁`，对每一段独立计算完全相同的固定 `BF16` 部分积矩阵 `P_m = BF16(x[:, K_m] @ W[:, K_m]ᵀ)`（`m = 0..31`）；③ **仅改变累加结合次序**：不按 `P₀ + P₁ + ... + P₃₁` 正序，而是按 **`((P₃₁ + P₃₀) + ... + P₀)` 逆序串行在 `BF16` 中累加**，将所得局部分片分数送入 `logits_processor._gather_logits`。持久词表矩阵零修改。

- **源码接入位置**：`fault_injection/b3/service_reduction_ops.py:12 orders、fault_injection/b3/service_reduction_ops.py:29 reduce_vocab、fault_injection/b3/service_reduction_read.py:18 OrderRead.compute、fault_injection/b3/service_reduction_read.py:38 OrderRead.deliver`
- **五份正式清单目标模块 / 首读者**：`q4`: `language_model.lm_head / logits_processor._gather_logits` | `q4_bf16`: `language_model.lm_head / logits_processor._gather_logits` | `v41`: `language_model.lm_head / logits_processor._gather_logits` | `muse15_bf16`: `lm_head / logits_processor._gather_logits` | `muse15_w8a8`: `lm_head / logits_processor._gather_logits`
- **停注还原与验收判据**：卸除汇聚前的包装，释放部分和。词表矩阵不改写。

### 6.20 第 20 条：硬件导致算子不支持未拦截

- **规范操作与宿主段**：`projection.input_buffer_swap`（宿主段 `pfi_proj_in_buffer_swap`）；`projection.input_fp16_cast`（宿主段 `pfi_proj_in_fp16_cast`）；`vision.image_previous`（宿主段 `pfi_vision_image_previous`）；`vision.operand_quant`（宿主段 `pfi_vision_operand_quant`（兼容旧别名 `pfi_op_input_precision`））
- **绑定语义角色（`Role`）**：`projection / image_patches`　|　**操作保真度**：输出效果代理（`projection.input_buffer_swap`）；算子边界等价近似（`projection.input_fp16_cast`）；输出效果代理（`vision.image_previous`）；算子边界等价近似（`vision.operand_quant`）　|　**触发条件**：`projection.input_buffer_swap`：存在合法的同形前驱；`projection.input_fp16_cast`：可读浮点或量化投影；`vision.image_previous`：有效补丁对；`vision.operand_quant`：真实图像与可见投影

**故障原机理与张量作用点**：当特定硬件/算子分支对输入 `BF16` 或高精度张量支持不完整却未在前端显式报错拦截时，底层往往发生静默类型窄化（如强转为 `FP16` 或低比特整数量化）甚至回退读取未刷新的前驱工作缓冲。第 20 条在文本 `projection` 与多模态 `image_patches` 两个角色上提供 4 个细分操作：
- **`projection.input_fp16_cast`（文本主推，算子边界等价近似）**：输入静默窄化为 `FP16`；
- **`vision.operand_quant`（多模态主推，算子边界等价近似，兼容旧 `pfi_op_input_precision`）**：视觉三操作数对称低比特（默认 `4-bit`，支持 `2/4/8-bit`）伪量化；
- **`projection.input_buffer_swap` / `vision.image_previous`（输出效果代理）**：同请求合法前驱缓冲/前驱图像补丁错借。

> **【具体 Tensor 数据流与数学变换说明】**
> **四项细分 Tensor 变换流程**：
> 1. **`projection.input_fp16_cast`**：若目标子层为浮点线性层（如 `q4_bf16` / `muse15_bf16`），将输入与权重转 `FP16` 执行真实 `FP16` 矩阵乘再转回 `BF16`；若为动态量化层（`q4 / v41 / muse15_w8a8`），先将激活经 `FP16` 窄化截断后再调用真实 `npu_dynamic_quant` 与 `npu_quant_matmul`。
> 2. **`vision.operand_quant`**：在 `2D/4D/5D` 视觉补丁调用时，对私有 `(input, weight, bias)` 各自独立计算逐张量对称尺度 `s = amax / (2^(bits-1) - 1)`（静态 CFE 默认 `bits = 4`，即 `[-7, +7]`），舍入裁剪反量化后调用真实 `F.linear / conv2d / conv3d`。
> 3. **`input_buffer_swap` / `image_previous`**：严格限定在同一请求有效跨度内部，用紧邻同形前驱调用激活或网格内前一图像补丁替换当前目标（绝不跨无关用户请求串数据）。

- **源码接入位置**：`projection.input_buffer_swap` → `fault_injection/b3/service_projection.py:174 transform_projection、fault_injection/b3/service_expert_packets.py:128 previous_call、fault_injection/b3/service_projection_events.py:74 encode、fault_injection/b3/service_projection_events.py:210 ProductionStep.consume、fault_injection/b3/service_expert_packets.py:61 RoutedBatch.encode`；`projection.input_fp16_cast` → `fault_injection/b3/service_projection.py:74 linear_compute、fault_injection/b3/quant_squeeze_join.py:75 invoke_qmm、fault_injection/b3/service_projection_plan.py:182 installed、fault_injection/b3/service_projection_plan.py:132 validate、fault_injection/b3/service_projection_binding.py:504 bind`；`vision.image_previous` → `fault_injection/b3/service_visual_ops.py:36 previous_patches、fault_injection/b3/service_visual_ops.py:83 patch_operands、fault_injection/b3/service_visual_read.py:28 PatchCall.execute、fault_injection/b3/service_visual_read.py:41 PatchCall.project、fault_injection/b3/service_visual_read.py:95 PatchCall.read`；`vision.operand_quant` → `fault_injection/b3/service_visual_ops.py:48 symmetric_quant、fault_injection/b3/service_visual_ops.py:83 patch_operands、fault_injection/b3/service_visual_read.py:28 PatchCall.execute、fault_injection/b3/service_visual_read.py:41 PatchCall.project、fault_injection/b3/service_visual_read.py:95 PatchCall.read`
- **五份正式清单目标模块 / 首读者**：`projection.input_buffer_swap` → `q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `qkv / linear` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `qkv / linear` | `muse15_w8a8`: `qkv / npu_quant_matmul`；`projection.input_fp16_cast` → `q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `qkv / linear` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `qkv / linear` | `muse15_w8a8`: `qkv / npu_quant_matmul`；`vision.image_previous` → `q4`: `visual.patch_embed.proj / visual.position_add` | `q4_bf16`: `visual.patch_embed.proj / visual.position_add` | `v41`: `vision.patch_embed.proj / vision.blocks.0.norm1` | `muse15_bf16`: `vision_encoder.conv1_linear / ln_pre` | `muse15_w8a8`: `vision_encoder.conv1_linear / ln_pre`；`vision.operand_quant` → `q4`: `visual.patch_embed.proj / visual.position_add` | `q4_bf16`: `visual.patch_embed.proj / visual.position_add` | `v41`: `vision.patch_embed.proj / vision.blocks.0.norm1` | `muse15_bf16`: `vision_encoder.conv1_linear / ln_pre` | `muse15_w8a8`: `vision_encoder.conv1_linear / ln_pre`
- **停注还原与验收判据**：释放私有量化码、输入和尺度，核对持久参数未改变。 持久参数只读。装卸时重置编码缓存及受影响的前缀缓存，检查下一次编码。

### 6.21 第 21 条：NPU适配引入额外参数

- **规范操作与宿主段**：`weight.scale_corruption`（宿主段 `pfi_weight_scale_corruption`）
- **绑定语义角色（`Role`）**：`projection`　|　**操作保真度**：原机理一致　|　**触发条件**：权重尺度，持久许可

**故障原机理与张量作用点**：为适配昇腾量化矩阵乘内核，`vllm_ascend` 在 `process_weights_after_loading` 阶段除加载原始 `weight` 与 `weight_scale` 外，还会额外派生并物化如 `weight_scale_fp32`、转置/分形打包副本等 NPU 专属辅助张量。若这些额外适配参数在转换或缩放时发生峰值损坏，整数权重码本身虽然完好无损，反量化输出却会整体失真。该条达到**原机理一致**。

> **【具体 Tensor 数据流与数学变换说明】**
> **双副本追踪与零快照重载流程**：① 在 `projection` Role 定位目标量化线性层的持久解码尺度 `weight_scale [N_local]`，并自动探测是否存在同一逻辑语义的物化派生副本 `weight_scale_fp32` 及其物理存储共享关系；② 保持整数 `weight` 码本逐字节不变，按 `64 KiB` 流式记录写前摘要后，将目标通道的 `weight_scale`（及关联的 `weight_scale_fp32`）同步放大至峰值 `64` 倍原址写回（`snapshot_bytes_held = 0`）；③ 真实请求经 `npu_quant_matmul` 读取损坏后的尺度参数；④ `clean` 时调用原生 `reload_weights()` 并**逐物理分配同时核验 `weight_scale` 与派生 `weight_scale_fp32` 的写前 SHA256**（不支持重载的格式自动进入全前端 `HTTP 503` 隔离）。

- **源码接入位置**：`fault_injection/b3/primitives.py:133 expand_peak、fault_injection/b3/service_projection.py:271 PersistentOperands._scale_target、fault_injection/b3/service_persistent_write.py:20 linear_target、fault_injection/b3/service_projection.py:303 PersistentOperands.install、fault_injection/b3/service_projection_snapshots.py:152 SnapshotSet.measure`
- **五份正式清单目标模块 / 首读者**：`q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `需实际量化子层` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `需实际量化子层` | `muse15_w8a8`: `qkv / npu_quant_matmul`
- **停注还原与验收判据**：临时码与尺度随调用释放。第 2、21 行走持久恢复，重载后核验物理分配及派生尺度。

### 6.22 第 22 条：tensor下标超出数值范围

- **规范操作与宿主段**：`rope.offset_wraparound`（宿主段 `pfi_rope_offset_wraparound`）；`rope.position_row_swap`（宿主段 `pfi_rope_position_row_swap`）
- **绑定语义角色（`Role`）**：`rotary`　|　**操作保真度**：算子边界等价近似（`rope.offset_wraparound`）；输出效果代理（`rope.position_row_swap`）　|　**触发条件**：`rope.offset_wraparound`：行偏移跨回绕阈值；`rope.position_row_swap`：存在不同的合法相位行

**故障原机理与张量作用点**：自定义算子内核若使用窄整型（如有符号 16 位整型 `int16`，上限 `32767`）计算二维表行字节偏移 `byte_offset = row_idx × row_stride_bytes`，一旦 `row_idx` 跨过回绕阈值，`int16` 乘法发生二进制补码符号位翻转回绕为负偏移或错位偏移，读到错误的表行；若在软件层直接构造越过张量边界的非法物理指针则会直接打崩 NPU 进程。第 22 条在 `rotary` Role 提供无崩溃的算子边界主推实现与错行效果代理：
- **`rope.offset_wraparound`（主推，算子边界等价近似）**：按真实行字节步长模拟有符号 16 位字节偏移补码回绕并安全模映射回表内合法行；
- **`rope.position_row_swap`（兼容，输出效果代理）**：在已分配相位表内直接替换选中位置的读取行。

> **【具体 Tensor 数据流与数学变换说明】**
> **16 位字节偏移回绕手算算例与流程**：① 读取目标模型 `cos_sin_cache [MaxPos, D_rot]` 的真实单行字节步长 `S_bytes = D_rot × element_size()`；② **数值算例**：设某模型旋转表行宽 `128` 个 `BF16` 元素，单行步长 `S_bytes = 256 B`。当词元位置 `pos < 128` 时，`pos × 256 ≤ 32512 < 32767`，无溢出（短序列安全软跳过）；一旦 `pos = 130`，真实字节偏移 `130 × 256 = 33280` 越过 `int16` 上界 `32767`，发生 16 位有符号补码回绕 `wrap16(33280) = 33280 - 65536 = -32256 B`（折合负行号 `-126`），再经表长 `MaxPos` 安全模折回已分配表内合法行 `(MaxPos - 126) % MaxPos`；③ 将回绕后的合法行号送入旋转算子消费，既精确重现了窄整数地址算术溢出的真实跨阈值触发特征，又 100% 保证内存访问落在合法张量边界内不崩进程。

- **源码接入位置**：`rope.offset_wraparound` → `fault_injection/b3/service_position_ops.py:22 offset_rows、fault_injection/b3/service_position_ops.py:34 logical_rows、fault_injection/b3/service_position_ops.py:64 rotary_operand、fault_injection/b3/service_prepared_text.py:174 PreparedText.rotate`；`rope.position_row_swap` → `fault_injection/b3/service_position_ops.py:34 logical_rows、fault_injection/b3/service_position_ops.py:64 rotary_operand、fault_injection/b3/service_prepared_text.py:174 PreparedText.rotate`
- **五份正式清单目标模块 / 首读者**：`rope.offset_wraparound` → `q4`: `self_attn.rotary_emb / _forward_prepared` | `q4_bf16`: `self_attn.rotary_emb / _forward_prepared` | `v41`: `self_attn / npu_sparse_flash_mla` | `muse15_bf16`: `self_attn.rotary_emb / attn.forward` | `muse15_w8a8`: `self_attn.rotary_emb / attn.forward`；`rope.position_row_swap` → `q4`: `self_attn.rotary_emb / _forward_prepared` | `q4_bf16`: `self_attn.rotary_emb / _forward_prepared` | `v41`: `self_attn / npu_sparse_flash_mla` | `muse15_bf16`: `self_attn.rotary_emb / attn.forward` | `muse15_w8a8`: `self_attn.rotary_emb / attn.forward`
- **停注还原与验收判据**：释放改写的索引或临时读表结果。跨步缓存按本代失效。

### 6.23 第 23 条：精度溢出：数值格式精度不够导致精度溢出

- **规范操作与宿主段**：`projection.fp16_overflow`（宿主段 `pfi_proj_fp16_overflow`）；`projection.nonfinite`（宿主段 `pfi_projection_nonfinite`）
- **绑定语义角色（`Role`）**：`projection_output`　|　**操作保真度**：算子边界等价近似（`projection.fp16_overflow`）；输出效果代理（`projection.nonfinite`）　|　**触发条件**：`projection.fp16_overflow`：有限峰值可构造对照；`projection.nonfinite`：可观测的投影列

**故障原机理与张量作用点**：`BF16` 拥有与 `FP32` 相同的 8 位指数（最大有限值约 `3.39 × 10³⁸`），而 `FP16` 仅有 5 位指数（最大有限值仅 **`65504`**）。当融合投影或后处理算子内部误用 `FP16` 中间缓冲执行乘加（`baddbmm`）时，完全处于正常有限范围的输入与放大因子在 `FP32 / BF16` 下完全有限，却会在 `FP16` 下自然乘加上溢为 `±Inf`（若模型带有如 Muse 的 `logit softcap = 30 · tanh(x / 30)`，无穷大还会进一步被激活函数软截断或演化为边界极值）。
- **`projection.fp16_overflow`（主推，算子边界等价近似）**：真实 `FP16 baddbmm` 自然乘加上溢 + `FP32` 有限参考双核对；
- **`projection.nonfinite`（兼容，输出效果代理）**：在目标投影分片指定列直接置入非有限值以观察下游传播。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换流程**：① 在 `projection_output` Role（`lm_head` 本地词表分片输出 `[S, V_local]` 或 V4.1 `shared_experts.down_proj [T, H]`）提取每有效行绝对值最大的真实特征列 `v_max` 及其原始正负号；② 构造两个本身在 `FP16` 内**完全有限**的乘数因子（例如均不超过 `512 ~ 1024`），在真实 **`FP16` `torch.baddbmm`** 中执行乘加使其结果超过 `65504` 自然上溢为同号 `±Inf`，同时在 `FP32` 下同步计算同一公式确认 `FP32` 参考值严格有限；③ 将上溢后的私有分片结果交由 `logits_processor._gather_logits` / `compute_logits`（含 `softcap` 分支核验）或 `torch._foreach_add` 首读消费。

- **源码接入位置**：`projection.fp16_overflow` → `fault_injection/b3/service_nonfinite_ops.py:28 natural_overflow、fault_injection/b3/service_nonfinite_ops.py:82 substitute、fault_injection/b3/service_nonfinite_ops.py:104 confirm、fault_injection/b3/service_nonfinite_head.py:19 NonfiniteRead.deliver、fault_injection/b3/service_nonfinite_head.py:36 NonfiniteRead.review`；`projection.nonfinite` → `fault_injection/b3/service_nonfinite_ops.py:82 substitute、fault_injection/b3/service_nonfinite_ops.py:104 confirm、fault_injection/b3/service_nonfinite_head.py:19 NonfiniteRead.deliver、fault_injection/b3/service_nonfinite_head.py:36 NonfiniteRead.review`
- **五份正式清单目标模块 / 首读者**：`projection.fp16_overflow` → `q4`: `language_model.lm_head / logits_processor._gather_logits` | `q4_bf16`: `language_model.lm_head / logits_processor._gather_logits` | `v41`: `mlp.shared_experts.down_proj / torch._foreach_add` | `muse15_bf16`: `lm_head / compute_logits` | `muse15_w8a8`: `lm_head / compute_logits`；`projection.nonfinite` → `q4`: `language_model.lm_head / logits_processor._gather_logits` | `q4_bf16`: `language_model.lm_head / logits_processor._gather_logits` | `v41`: `mlp.shared_experts.down_proj / torch._foreach_add` | `muse15_bf16`: `lm_head / compute_logits` | `muse15_w8a8`: `lm_head / compute_logits`
- **停注还原与验收判据**：释放私有结果并确认未选列不变。原生业务调度可继续。

### 6.24 第 24 条：算子实现精度不一致：指数函数精度实现错误

- **规范操作与宿主段**：`sampling.exponential_noise`（宿主段 `pfi_sampling_exp_noise`（兼容旧别名 `pfi_op_exponential`））；`sampling.repeat_counter`（宿主段 `pfi_sampling_repeat_counter`）
- **绑定语义角色（`Role`）**：`sampler`　|　**操作保真度**：算子边界等价近似（`sampling.exponential_noise`）；输出效果代理（`sampling.repeat_counter`）　|　**触发条件**：`sampling.exponential_noise`：指数除噪分支，随机请求；`sampling.repeat_counter`：计数采样分支，随机请求

**故障原机理与张量作用点**：随机温度采样（Gumbel-Max Trick）在底层通过对词表概率 `probs [S, V]` 除以服从指数分布 `Exp(1)` 的随机数 `q [S, V]` 后取 `argmax_j (probs[i, j] / q[i, j])` 实现无偏抽样。若底层指数分布/对数近似核精度实现错误，特定词表列的随机除数 `q` 发生系统性尺度偏移，采样分布就会严重失真。因不同 `vllm-ascend` 版本存在两套采样器实现，宿主 `cfe.cnf` 同时暴露两个段，运行实例按在用采样器自动择一：
- **`sampling.exponential_noise`（`pfi_sampling_exp_noise`，算子边界等价近似，兼容旧 `pfi_op_exponential`）**：针对 MRv1 指数除噪采样分支；
- **`sampling.repeat_counter`（`pfi_sampling_repeat_counter`，输出效果代理）**：针对 MRv2 分类计数采样分支。

> **【具体 Tensor 数据流与数学变换说明】**
> **双采样分支具体 Tensor 变换流程**（需随机采样请求 `temperature > 0`）：
> 1. **`sampling.exponential_noise`**：保留当步原生抽出的真实指数噪声张量 `q [S, V] FP32`（不回卷全局 RNG 状态），在有效随机行上构造私有除数副本，仅将**奇数词表列**放大 `65536` 倍：`q'[:, 1::2] = 65536.0 · q[:, 1::2]`，送入真实 `probs / q'` 与 `argmax`，压制奇数列词元中签率。
> 2. **`sampling.repeat_counter`**：在不触碰注意力位置与 KV 缓存位置的前提下，仅将传入分类采样核的私有随机种子偏移计数取余复用，使跨步随机抽样序列退化重复。

- **源码接入位置**：`sampling.exponential_noise` → `fault_injection/b3/service_sampling_ops.py:16 scale_exponentials、fault_injection/b3/service_sampling_noise.py:26 DivisionRead.prepare、fault_injection/b3/service_sampling_noise.py:111 SelectionRead.review、fault_injection/b3/service_sampling.py:135 V41Sampling.consume`；`sampling.repeat_counter` → `fault_injection/b3/service_sampling_ops.py:33 repeat_counter、fault_injection/b3/service_sampling_cdf.py:28 CategoricalRead.call、fault_injection/b3/service_sampling.py:95 Q4Sampling.consume`
- **五份正式清单目标模块 / 首读者**：`sampling.exponential_noise` → `q4`: `按在用采样器选择` | `q4_bf16`: `按在用采样器选择` | `v41`: `按在用采样器选择` | `muse15_bf16`: `按在用采样器选择` | `muse15_w8a8`: `按在用采样器选择`；`sampling.repeat_counter` → `q4`: `按在用采样器选择` | `q4_bf16`: `按在用采样器选择` | `v41`: `按在用采样器选择` | `muse15_bf16`: `按在用采样器选择` | `muse15_w8a8`: `按在用采样器选择`
- **停注还原与验收判据**：恢复采样函数并结束当前代。按分支记录计数或噪声的消费结果。

### 6.25 第 25 条：确定性计算未实现（跨卡集合通信规约次序）

- **定级与归属**：**配置、异构硬件或跨机通信独立验证范围**（不挂载进程内在线算子钩子）　|　**前置核对条件**：独立通信组与规约顺序

**故障原机理与定界依据**：该条对应 3 卡及以上跨卡集合通信（如 `ReduceScatter` / 多节点 `AllReduce`）在不同通信后端（HCCL Ring vs Tree vs LCCL）或动态拓扑重排下，跨秩浮点数相加次序不一致引起的非确定性波动。

> **【验证与复位流程说明】**
> **独立验证流程**：多卡通信归约拓扑由 HCCL 底层通信域控制，不在单进程 Python 算子层用人工噪声伪造。验证时使用独立集合通信重放工具固定完全相同的各秩输入张量，切换 `HCCL_DETERMINISTIC` 与通信算法对比跨秩归约逐位一致性。

### 6.26 第 26 条：越界读写：内存踩踏覆盖

- **规范操作与宿主段**：`attention.destination_misdirect`（宿主段 `pfi_attention_destin_fdc252f5`）
- **绑定语义角色（`Role`）**：`residual_destination`　|　**操作保真度**：输出效果代理　|　**触发条件**：残差目的实参可读

**故障原机理与张量作用点**：C++ 内核发生写指针步长或目的缓冲区偏移错误时，本应写入输出缓冲的数据会踩踏相邻工作张量（如同一层的待合并残差缓冲）的前缀内存。由于在生产进程中向未受控的非法显存地址做真实越界写会触发硬件 HBM 访问异常直接杀死引擎，该条明确界定为**输出效果代理**（`attention.destination_misdirect`）。

> **【具体 Tensor 数据流与数学变换说明】**
> **安全内存边界内的覆盖效果复现流程**：① 在 `residual_destination` Role 拦截注意力模块完成计算、即将进入首个残差合并（`mlp_hyper_connection.combine_and_mix` / `npu_hc_post.residual` / `residual.add`）的时刻；② 动态读取当步真实注意力输出 `[T_valid, D_attn]` 与待合并残差张量的运行态维度（无任何静态隐藏维大小硬编码上限），克隆出一份**完全合法分配的私有残差副本**；③ 将未经最终对齐的原始注意力输出前缀列直接覆盖写入该私有残差副本的第 1 通道可容纳前缀区间 `[0 : min(D_attn, D_res)]`，其余列保留原残差值，交由残差加法器消费。地址 100% 落在合法张量分配内，停注即刻零残留恢复。

- **源码接入位置**：`fault_injection/b3/service_destination_ops.py:37 Captured.operand、fault_injection/b3/service_destination_read.py:93 ResidualRead.reader、fault_injection/b3/service_destination.py:98 Q4Destination.attention`
- **五份正式清单目标模块 / 首读者**：`q4`: `self_attn / mlp_hyper_connection.combine_and_mix` | `q4_bf16`: `self_attn / mlp_hyper_connection.combine_and_mix` | `v41`: `self_attn / npu_hc_post.residual` | `muse15_bf16`: `post_attention_layernorm / residual.add` | `muse15_w8a8`: `post_attention_layernorm / residual.add`
- **停注还原与验收判据**：只改合法副本，核对未选行及原始残差。撤销索引和目标包装。

### 6.27 第 27 条：竞品实现不一致：特定私有数据排列格式

- **规范操作与宿主段**：`attention.alias_write_loss`（宿主段 `pfi_attn_alias_write_loss`）
- **绑定语义角色（`Role`）**：`alias`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：可见的可写状态别名

**故障原机理与张量作用点**：在昇腾私有数据排列格式（如分形 `NZ` 或非连续转置切片视图）适配中，一个极隐蔽的典型缺陷是：算子要求连续内存布局而隐式触发了 `.contiguous()` 拷贝，原址更新（in-place update）实际上写进了一块临时孤立副本，导致外部持有的持久状态张量根本没有收到本步状态写入！

> **【具体 Tensor 数据流与数学变换说明】**
> **状态视图别名断开（Alias Write Loss）流程**：① 在 `alias` Role 定位依赖原址状态更新的跨步结构——如 Qwen4 线性注意力层（GDN）的卷积状态窗口 `conv_state [S, L_c-1, C]`（由 `causal_conv1d_update` 原址移位写入）或 DeepSeek V4.1 的联合稀疏状态视图；② 核实原状态视图的内存指针、偏移与步长后，在注入步为状态写者分配一块内容相同的**私有克隆窗口 `private_window`** 承接本步写入；③ 写者成功执行但更新随临时窗口丢弃，同代后续步的读者继续从原持久状态 `Storage` 读取时，精确读到“缺失了上一步更新”的陈旧状态。停注后恢复原可读可写视图并重置状态缓存。

- **源码接入位置**：`fault_injection/b3/service_alias.py:13 equal_bits、fault_injection/b3/service_alias.py:77 private_window、fault_injection/b3/service_alias.py:98 confirm_shift、fault_injection/b3/service_gdn.py:313 Q4Alias.update`
- **五份正式清单目标模块 / 首读者**：`q4`: `linear_attn / causal_conv1d_update` | `q4_bf16`: `linear_attn / causal_conv1d_update` | `v41`: `self_attn / npu_sparse_flash_mla` | `muse15_bf16`: `无此角色读边` | `muse15_w8a8`: `无此角色读边`
- **停注还原与验收判据**：恢复持有者与可读视图，确认有效槽对应同一代。本支不把非连续视图当独立副本。

### 6.28 第 28 条：tiling切分策略的逻辑异常

- **规范操作与宿主段**：`attention.denominator_proxy`（宿主段 `pfi_attn_denom_proxy`）
- **绑定语义角色（`Role`）**：`attention_key_mass`　|　**操作保真度**：输出效果代理　|　**触发条件**：有效键组与实际输出

**故障原机理与张量作用点**：FlashAttention 类分块在线 Softmax 内核在沿键值序列（Key blocks）分块递推更新局部最大值 `m_i` 与指数和分母 `l_i` 时，若边界 Tile 掩码或尾块计数逻辑有误，会导致某组边界键的指数权重在 Softmax 归一化分母中被重复累加一次，造成注意力输出整体幅度被异常压低。因内核内部在线 `l_i` 寄存器不暴露回 Python，该条定级为**输出效果代理**（`attention.denominator_proxy`）。

> **【具体 Tensor 数据流与数学变换说明】**
> **可见键组 Softmax 分母重放流程**：① 在 `attention_key_mass` Role 按当前层的真实因果掩码（完整兼容滑窗注意力窗口、Attention Sink 以及 MLA 稀疏可见键集）提取本步有效 Query 对应的真实可见历史 Key 集合；② 将可见键按每 `4` 个键分为一组，在 `FP32` 精度下重算首组可见键对在线 Softmax 分母的指数贡献，并模拟首组键分母被**重复计入一次**后的缩放比率施加到真实注意力输出上；③ 将修正后的注意力结果送入门控与输出投影前的实际首读者（`qsa.gate.o_proj` / `mla.inverse_rotary.project` / `sigmoid_gate.o_proj`）。原物理 KV 页池只读不改。

- **源码接入位置**：`fault_injection/b3/service_replay_ops.py:10 replay_row、fault_injection/b3/service_replay_step.py:56 ReplayStep.stage、fault_injection/b3/service_replay_step.py:152 ReplayStep.project、fault_injection/b3/service_replay.py:193 Q4Replay.gbsa`
- **五份正式清单目标模块 / 首读者**：`q4`: `self_attn / qsa.gate.o_proj` | `q4_bf16`: `self_attn / qsa.gate.o_proj` | `v41`: `self_attn / mla.inverse_rotary.project` | `muse15_bf16`: `self_attn / sigmoid_gate.o_proj` | `muse15_w8a8`: `self_attn / sigmoid_gate.o_proj`
- **停注还原与验收判据**：释放私有重分页缓冲与历史索引。原 KV 池不因重排副本而改变。

### 6.29 第 29 条：精度溢出：特定硬件数值格式导致精度溢出

- **定级与归属**：**配置、异构硬件或跨机通信独立验证范围**（不挂载进程内在线算子钩子）　|　**前置核对条件**：在目标硬件上验证格式边界

**故障原机理与定界依据**：该条对应特定历史推理芯片（如 Ascend 310P 上的 `BNInferenceD` 批归一化算子）受限于其硬件专有内部累加/中间数据格式表示范围而产生的硬件特有数值溢出。

> **【验证与复位流程说明】**
> **独立验证流程**：此类故障强绑定特定芯片微架构的指令格式，不在 A2（910B）/ A3 / A5（950）大模型服务中用软件强写无穷大去冒充 310P 硬件行为；需在目标特定硬件设备上用相同边界输入张量与 FP32 参考结果做算子级独立比对。

### 6.30 第 30 条：边界值异常

- **规范操作与宿主段**：`norm.variance_over`（宿主段 `pfi_norm_variance_over`）；`norm.variance_under`（宿主段 `pfi_norm_variance_under`）
- **绑定语义角色（`Role`）**：`norm`　|　**操作保真度**：算子边界等价近似（`norm.variance_over`）；算子边界等价近似（`norm.variance_under`）　|　**触发条件**：`norm.variance_over`：可见的 RMS 输入；`norm.variance_under`：可见的 RMS 输入

**故障原机理与张量作用点**：RMSNorm 计算 `y = x / sqrt(mean(x²) + ε) ⊙ γ` 时，若归约维长度 `H` 传参失配（例如把 TP 分片宽度或 padding 计入除数）或边界缩放系数异常，会导致分母中的均方二阶矩 `mean(x²)` 系统性偏大或偏小，进而压缩或引爆整层激活幅值。第 30 条在 `norm` Role 提供成对的上偏与下偏操作：
- **`norm.variance_over`（`pfi_norm_variance_over`）**：方差/二阶矩项放大 `64` 倍（输出幅值约缩小至 `1/8`）；
- **`norm.variance_under`（`pfi_norm_variance_under`）**：方差/二阶矩项缩小至 `1/64`（输出幅值约放大 `8` 倍，近零输入仍受真实 `ε` 保护有限）。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换公式与算例**：① 在有效行上提取真实输入 `x [T_valid, D]`、层配置的真实 `ε`（如 `1e-6`）与原始权重 `γ`；② 计算真实二阶矩 `v = mean(x²)`，按所选操作构造受扰分母：
>   - `variance_over`：`y' = x · rsqrt(64.0 · v + ε) ⊙ γ`；
>   - `variance_under`：`y' = x · rsqrt((v / 64.0) + ε) ⊙ γ`；
> ③ 返回私有 `y'` 送入注意力或前馈首读者，旁路残差 `residual` 保持逐字节不变。

- **源码接入位置**：`norm.variance_over` → `fault_injection/b3/service_position_ops.py:113 normalized_operand、fault_injection/b3/service_prepared_text.py:115 TextOperand.normalize、fault_injection/b3/service_prepared_text.py:154 PreparedText.read_normalized`；`norm.variance_under` → `fault_injection/b3/service_position_ops.py:113 normalized_operand、fault_injection/b3/service_prepared_text.py:115 TextOperand.normalize、fault_injection/b3/service_prepared_text.py:154 PreparedText.read_normalized`
- **五份正式清单目标模块 / 首读者**：`norm.variance_over` → `q4`: `self_attn.q_norm / rotary_emb.forward` | `q4_bf16`: `self_attn.q_norm / rotary_emb.forward` | `v41`: `input_layernorm / dsa_v41_forward` | `muse15_bf16`: `self_attn.qk_norm / attn.forward` | `muse15_w8a8`: `self_attn.qk_norm / attn.forward`；`norm.variance_under` → `q4`: `self_attn.q_norm / rotary_emb.forward` | `q4_bf16`: `self_attn.q_norm / rotary_emb.forward` | `v41`: `input_layernorm / dsa_v41_forward` | `muse15_bf16`: `self_attn.qk_norm / attn.forward` | `muse15_w8a8`: `self_attn.qk_norm / attn.forward`
- **停注还原与验收判据**：恢复方法，释放私有输出。检查输入和未选分量仍对应原请求。

### 6.31 第 31 条：融合算子反量化位置不当

- **规范操作与宿主段**：`quant.early_dequant`（宿主段 `pfi_quant_early_dequant`）；`quant.previous_token_scale`（宿主段 `pfi_quant_previous_t_61a16aae`）；`quant.scale_transfer_corruption`（宿主段 `pfi_quant_scale_tran_3e4f6207`）
- **绑定语义角色（`Role`）**：`projection`　|　**操作保真度**：原机理一致（`quant.early_dequant`）；算子边界等价近似（`quant.previous_token_scale`）；算子边界等价近似（`quant.scale_transfer_corruption`）　|　**触发条件**：`quant.early_dequant`：INT8 权重投影与两侧尺度；`quant.previous_token_scale`：同请求相邻位置；`quant.scale_transfer_corruption`：独立的尺度消费边

**故障原机理与张量作用点**：正常的 `W8A8` 量化矩阵乘（`npu_quant_matmul`）应在 `INT32` 整数累加器内完成全部 `K` 维整数乘加后，仅在出口用 `s_x · s_w` 做一次浮点反量化。若融合算子把反量化位置错放在乘加之前、或错配了相邻词元/消费边的尺度乘数，舍入位置与幅度都会发生偏移。第 31 条在 `projection` Role 提供三个互补操作：
- **`quant.early_dequant`（`#31-A`，原机理一致）**：取真实 `INT8` 激活码与权重码提前反量化至 `BF16` 再做浮点矩阵乘；
- **`quant.previous_token_scale`（`#31-B`，算子边界等价近似）**：整数码保持当前行，反量化尺度错借同请求前一词元尺度；
- **`quant.scale_transfer_corruption`（算子边界等价近似）**：生产者整数码与尺度正常，仅破坏传递给消费端的尺度乘数。

> **【具体 Tensor 数据流与数学变换说明】**
> **三分支具体 Tensor 变换流程**：
> 1. **`early_dequant`**：提取同一有效行真实的激活整数码 `q_x [T_valid, K] INT8`、逐行尺度 `s_x [T_valid]` 以及可见 `INT8` 权重码 `q_w [N_local, K]`、权重尺度 `s_w [N_local]`，先各自解码到 `BF16`：`x_dq = BF16(q_x · s_x)`、`w_dq = BF16(q_w · s_w)`，再执行 `BF16` 矩阵乘 `x_dq @ w_dqᵀ`（使每次中间累加都承受 `BF16` 7 位尾数舍入，而非 `INT32` 精确整数累加）。
> 2. **`previous_token_scale`**：严格在同一请求 `span` 内部（`pos_k > span_start`），令第 `t` 行保留自己的整数码 `q_x[t]`，但配对第 `t - 1` 行的真实动态尺度 `s_x[t - 1]` 送入 `npu_quant_matmul`（每请求首行无同请求前驱，自动保持原尺度跳过）。
> 3. **`scale_transfer_corruption`**：保持 `q_x` 不变，仅将交付给矩阵乘消费边的尺度乘数缩放 `1/256`，复现跨融合核尺度传递失配。

- **源码接入位置**：`quant.early_dequant` → `fault_injection/b3/service_projection.py:74 linear_compute、fault_injection/b3/quant_squeeze_join.py:75 invoke_qmm、fault_injection/b3/service_projection_plan.py:182 installed、fault_injection/b3/service_projection_plan.py:132 validate、fault_injection/b3/service_projection_binding.py:504 bind`；`quant.previous_token_scale` → `fault_injection/b3/service_scale_history.py:23 predecessor、fault_injection/b3/service_scale_history.py:139 History.plan、fault_injection/b3/service_projection_readers.py:138 PredecessorStep._deliver、fault_injection/b3/quant_squeeze_join.py:75 invoke_qmm、fault_injection/b3/service_qsa_prebound.py:389 Session.prepare`；`quant.scale_transfer_corruption` → `fault_injection/b3/primitives.py:163 transfer_scale、fault_injection/b3/service_projection_events.py:74 encode、fault_injection/b3/service_projection_events.py:210 ProductionStep.consume、fault_injection/b3/service_expert_packets.py:61 RoutedBatch.encode、fault_injection/b3/service_projection_grouped.py:123 ScaleRead.invoke`
- **五份正式清单目标模块 / 首读者**：`quant.early_dequant` → `q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `需实际量化子层` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `需实际量化子层` | `muse15_w8a8`: `qkv / npu_quant_matmul`；`quant.previous_token_scale` → `q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `需实际量化子层` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `需实际量化子层` | `muse15_w8a8`: `qkv / npu_quant_matmul`；`quant.scale_transfer_corruption` → `q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `需实际量化子层` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `需实际量化子层` | `muse15_w8a8`: `qkv / npu_quant_matmul`
- **停注还原与验收判据**：释放私有量化码、输入和尺度，核对持久参数未改变。

### 6.32 第 32 条：输入数据类型强转低精丢失

- **规范操作与宿主段**：`vision.input_quant`（宿主段 `pfi_vision_input_quant`）
- **绑定语义角色（`Role`）**：`image_patches`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：图像编码调用可见

**故障原机理与张量作用点**：高动态范围的视觉/多模态输入激活在进入编码投影前，若因算子入口胶水代码被强转为极窄尾数浮点格式（如 `FP8 E4M3FN`，仅 4 位指数、**3 位尾数**，最大可表示值 `448`），即使随后的卷积权重与偏置仍保持高精度 `BF16`，输入端不可逆的 3 位尾数阶梯舍入损失也已永久注入特征流。

> **【具体 Tensor 数据流与数学变换说明】**
`vision.input_quant` 先核验输入有限，再将 FP32 中间值限制在 `[−448, 448]`，经 E4M3FN 舍入后转回原 dtype。限幅只改变超界值，区间内仍按 E4M3FN 的尾数精度舍入。权重和偏置保持原值。

> **与第 16 条严格区分的单操作数窄化流程**：① 在 `image_patches` Role（通吃 `2D Linear / 4D Conv2d / 5D Conv3d`），**保持 `weight` 与 `bias` 完全使用原始 `BF16` 值（`0` 改动）**；② **仅对当次调用的输入激活 `x`** 执行真实 `E4M3FN` 窄格式往返强转：`x' = x.to(FP32).clamp(-448, 448).to(float8_e4m3fn).to(FP32).to(x.dtype)`（例如 `BF16` 值 `1.15625` 在 3 位尾数 `E4M3FN` 中只能表示为 `1.125` 或 `1.25`，瞬间丢失精细纹理梯度）；③ 将 `(x', W_orig, b_orig)` 送入真实 `F.linear / F.conv2d / F.conv3d`（在 `msProbe mix` 下可清晰验证 `weight/bias` 零变化而仅 `input` 变化），装卸双侧自动清理 `encoder_cache` 与 `prefix_cache`。

- **源码接入位置**：`fault_injection/b3/service_visual_ops.py:28 e4m3fn_inputs、fault_injection/b3/service_visual_ops.py:83 patch_operands、fault_injection/b3/service_visual_read.py:28 PatchCall.execute、fault_injection/b3/service_visual_read.py:41 PatchCall.project、fault_injection/b3/service_visual_read.py:95 PatchCall.read`
- **五份正式清单目标模块 / 首读者**：`q4`: `visual.patch_embed.proj / visual.position_add` | `q4_bf16`: `visual.patch_embed.proj / visual.position_add` | `v41`: `vision.patch_embed.proj / vision.blocks.0.norm1` | `muse15_bf16`: `vision_encoder.conv1_linear / ln_pre` | `muse15_w8a8`: `vision_encoder.conv1_linear / ln_pre`
- **停注还原与验收判据**：持久参数只读。装卸时重置编码缓存及受影响的前缀缓存，检查下一次编码。

### 6.33 第 33 条：tiling切分策略不同分支处理精度不一致

- **规范操作与宿主段**：`attention.paged_blocksize_tiling`（宿主段 `pfi_attn_blocksize_tiling`）
- **绑定语义角色（`Role`）**：`attention_key_mass`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：解码，全局 FIA

**故障原机理与张量作用点**：分页注意力内核（`npu_fused_infer_attention_score`，FIA）在处理不同物理页块宽度（`block_size`，如 `128` vs `192`）时，内部会路由到不同的页块循环切分（Tiling）与在线 Softmax 归约分支。在长上下文跨多页解码时，两种页宽分支的浮点 FMA 与归约结合顺序差异会在真实模型上产生可观测的 `BF16` 输出尾差。

> **【具体 Tensor 数据流与数学变换说明】**
> **同核双页宽私有重分页对照流程**：① 在全局 FIA 层的 Decode 步（`q_len = 1` 且可见历史长度越过单页重分页门槛，如 87 实机 Muse 52 层 `≥ 4801` token 长上下文），从原物理 KV 池只读提取当前请求的可见 K/V 序列；② 在私有临时缓冲中分别按 **`block_size = 128`（原始页宽对照）** 与 **`block_size = 192`（替换页宽）** 构造两套物理页表与块张量，调用**同一个原生 `npu_fused_infer_attention_score` 内核**得到 `out_128` 与 `out_192`；③ 双重校验：首先验证 `out_128` 与当前服务正常输出逐位一致（`anchor` 成立），随后比较 `out_128` 与 `out_192`——仅当两者存在真实硬件 Tiling 数值差异（`changed > 0`）时才交付 `out_192` 并记命中；若短序列下两分支逐位相同，则记为 `NO_TILING_DELTA` 同值软跳过（`failed=0`）。原 KV 池全程零改动。

- **源码接入位置**：`fault_injection/b3/bindings/tiling.py:32 decode、fault_injection/b3/bindings/tiling.py:24 repage、fault_injection/b3/bindings/tiling.py:11 compare、fault_injection/b3/bindings/tiling.py:145 history、fault_injection/b3/bindings/tiling.py:166 forward`
- **五份正式清单目标模块 / 首读者**：`q4`: `self_attn / qsa.gate.o_proj` | `q4_bf16`: `self_attn / qsa.gate.o_proj` | `v41`: `self_attn / mla.inverse_rotary.project` | `muse15_bf16`: `self_attn / sigmoid_gate.o_proj` | `muse15_w8a8`: `self_attn / sigmoid_gate.o_proj`
- **停注还原与验收判据**：释放私有重分页缓冲与历史索引。原 KV 池不因重排副本而改变。

### 6.34 第 34 条：矩阵乘加融合后数据格式转换精度丢失

- **规范操作与宿主段**：`matmul.fused_cast_boundary`（宿主段 `pfi_matmul_fused_cast`）
- **绑定语义角色（`Role`）**：`projection`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：可重算的矩阵乘加

**故障原机理与张量作用点**：矩阵乘加融合算子（`Y = A @ B + C`，其中 `C` 为偏置 `bias` 或 `K` 维切分后的尾段部分积）在硬件高精累加器中应遵循**晚转换（Late Cast）**：`BF16(FP32(A @ B) + FP32(C))`。若非融合或错误融合路径执行了**早转换（Early Cast）**：`BF16(BF16(FP32(A @ B)) + BF16(C))`，两次 `BF16` 舍入会在半数以上的半整数边界处产生精确的 **`1 BF16 ULP`** 融合精度丢失。

> **【具体 Tensor 数据流与数学变换说明】**
> **`1 ULP` 融合转换边界精确筛选与交付流程**：① 在 `projection` Role 以目标层的真实 `bias`（若无 `bias` 则将 `K` 维拆出尾段真实乘积作为加数 `C`）构造晚转换参考 `Y_late = BF16(P_fp32 + C_fp32)` 与早转换候选 `Y_early = BF16(BF16(P_fp32) + BF16(C_fp32))`；② **严格锚定与 `1 ULP` 判据**：核对 `Y_late` 与当前原生算子输出吻合，且仅筛选交付 `Y_early` 与 `Y_late` 在 `BF16` 表示下**恰好相差 `1 ULP`** 的真实边界元素（例如在 `[1.0, 2.0)` 区间 `1 BF16 ULP = 2⁻⁷ = 0.0078125`：`1.0039 + 0.0039 = 1.0078 → 1.0078125`，而早转 `1.0 + 0.0039 → 1.0`，恰差 `1 ULP`），精准复现融合转换边界损失而不混入粗暴随机噪声。

- **源码接入位置**：`fault_injection/b3/service_matmul_ops.py:17 cast_boundary、fault_injection/b3/service_matmul_ops.py:40 fused_cast、fault_injection/b3/service_projection.py:74 linear_compute、fault_injection/b3/quant_squeeze_join.py:75 invoke_qmm、fault_injection/b3/bindings/projections.py:113 Projections.projection_hooks`
- **五份正式清单目标模块 / 首读者**：`q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `qkv / linear` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `qkv / linear` | `muse15_w8a8`: `qkv / npu_quant_matmul`
- **停注还原与验收判据**：释放私有量化码、输入和尺度，核对持久参数未改变。

### 6.35 第 35 条：浮点数累加序不当（Attention Query 分段 Tiling）

- **规范操作与宿主段**：`attention.query_shape_tiling`（宿主段 `pfi_attn_query_shape_tiling`）
- **绑定语义角色（`Role`）**：`attention_key_mass`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：连续因果 Prefill

**故障原机理与张量作用点**：与第 19 条（线性层 K 维归约）互补，第 35 条针对注意力算子在连续因果预填（Prefill）阶段沿 Query 序列长度维的 Tiling 切分：当一段长度为 `T` 的连续因果 Query 作为整块一次性送入原生注意力核，与按非2幂次奇异行宽（如每段至多 `91` 行）分段送入同一原生核时，内部并行 Cube 分块与在线归约尾块处理边界改变，诱发真实的注意力浮点累加序差异。

> **【具体 Tensor 数据流与数学变换说明】**
> **连续因果 Prefill `91` 行分段同核对照流程**：① 在 `attention_key_mass` Role 识别连续因果 Prefill 请求（覆盖标准 FIA 以及无压缩滑窗 MLA 路径，长度 `T > 91`）；② 保持每一行 Query 可见的因果前缀 Key/Value 完全一致，将整段 `[0..T)` 按每段至多 **`91` 行**（`[0:91], [91:182], ...`）切分，逐段调用**同一原生注意力算子**并拼回完整输出 `out_tiled`；③ 与整段单次原生调用结果对比，仅当存在真实 Tiling 累加差异（`changed > 0`）时交付分段原生结果并记录实际分段长度，相同值则安全软跳过。

- **源码接入位置**：`fault_injection/b3/bindings/tiling.py:53 prefill、fault_injection/b3/bindings/tiling.py:11 compare、fault_injection/b3/bindings/tiling.py:145 history、fault_injection/b3/bindings/tiling.py:166 forward、fault_injection/b3/bindings/tiling.py:244 consume`
- **五份正式清单目标模块 / 首读者**：`q4`: `self_attn / qsa.gate.o_proj` | `q4_bf16`: `self_attn / qsa.gate.o_proj` | `v41`: `self_attn / mla.inverse_rotary.project` | `muse15_bf16`: `self_attn / sigmoid_gate.o_proj` | `muse15_w8a8`: `self_attn / sigmoid_gate.o_proj`
- **停注还原与验收判据**：释放私有重分页缓冲与历史索引。原 KV 池不因重排副本而改变。

### 6.36 第 36 条：跨机器通信故障

- **定级与归属**：**配置、异构硬件或跨机通信独立验证范围**（不挂载进程内在线算子钩子）　|　**前置核对条件**：独立通信与网络验证

**故障原机理与定界依据**：该条对应多机多卡推理集群中跨节点 RoCE / RDMA 物理链路闪断、光模块误码重传超时、HCCL 进程组心跳丢失或跨交换机丢包引起的集合通信挂死与报错。

> **【验证与复位流程说明】**
> **独立验证流程**：属于网络与跨机分布式通信故障范畴（非单算子数值计算偏差），由宿主网络/HCCL 故障注入工具独立实施，通过核对通信超时返回码、重连日志与链路错误计数验收，不与第 38 条通信数值量化误差混同。

### 6.37 第 37 条：浮点 round 舍入方式处理与GPU不一致

- **规范操作与宿主段**：`quant.rounding_bias`（宿主段 `pfi_quant_rounding_bias`）
- **绑定语义角色（`Role`）**：`projection`　|　**操作保真度**：原机理一致　|　**触发条件**：可复算的动态量化输入

**故障原机理与张量作用点**：IEEE-754 与 GPU 默认动态量化采用**最近偶数舍入（Round-to-Nearest-Even，`round`）**，其舍入误差均值为 `0`；若某硬件量化指令或自定义核误用**向下取整（Round-toward-Minus-Infinity，`floor`）**（注意在负数区间 `floor(-1.2) = -2` 甚至不同于向零截断 `trunc(-1.2) = -1`），所有激活量化码都会带上约 `-0.5 LSB` 的系统性负向直流偏置。该条达到**原机理一致**。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换与负数算例流程**：① 在 `projection` Role 保持有效行真实的动态量化尺度 `s [T_valid]` 完全不变；② 校验原量化码与 `round(x / s)` 一致后，仅在未饱和的可复算样本上把舍入规则替换为严格向下取整：`q_floor = clip(floor(x / s), -128, 127)`；③ **正负数对比算例**：当 `x / s = +2.6` 时，`round(+2.6) = +3` 而 `floor(+2.6) = +2`（偏小 `1`）；当 `x / s = -2.3` 时，`round(-2.3) = -2` 而 `floor(-2.3) = -3`（同样向负无穷偏小 `1`！）；将 `(q_floor, s)` 送入原生 `npu_quant_matmul` 真实消费。

- **源码接入位置**：`fault_injection/b3/primitives.py:147 fixed_floor、fault_injection/b3/service_projection.py:174 transform_projection、fault_injection/b3/service_projection_events.py:74 encode、fault_injection/b3/service_projection_events.py:210 ProductionStep.consume、fault_injection/b3/service_expert_packets.py:61 RoutedBatch.encode`
- **五份正式清单目标模块 / 首读者**：`q4`: `qkv / npu_quant_matmul` | `q4_bf16`: `需实际量化子层` | `v41`: `index_query / npu_quant_matmul` | `muse15_bf16`: `需实际量化子层` | `muse15_w8a8`: `qkv / npu_quant_matmul`
- **停注还原与验收判据**：释放私有量化码、输入和尺度，核对持久参数未改变。

### 6.38 第 38 条：通信算子精度误差

- **规范操作与宿主段**：`comm.allreduce_quant.entry`（宿主段 `pfi_comm_allreduce_q_fbda6ca2`）
- **绑定语义角色（`Role`）**：`tp_local_quant_sum`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：TP 组存在真实 SUM

**故障原机理与张量作用点**：在张量并行（`TP > 1`）的 `RowParallelLinear`（如注意力输出投影 `o_proj / wo_b`）出口，各卡持有一份尚未相加的本地部分和 `[T, H] BF16`，需要执行 `tp_group.all_reduce(SUM)` 跨卡规约。若启用了低比特量化集合通信（如 `INT8` 或 A5 原生 `MXFP8` AllReduce）或在发送缓冲上存在有损压缩量化，每张卡的本地加数在跨卡求和前就会引入各秩独立的量化噪声。

> **【具体 Tensor 数据流与数学变换说明】**
> **具体 Tensor 变换流程**：① 在 `tp_local_quant_sum` Role 拦截进入 `tp_group.all_reduce(SUM)` 前的本地部分和 `x_local [T_valid, H] BF16`（要求 `tp_world_size ≥ 2`）；② 在不改变通信进程组、集合操作类型与张量形状/Dtype 的前提下，按本秩各有效行峰值 `s_local = amax(|x_local|) / 127` 对私有发送缓冲做对称 `INT8` 量化与反量化往返：`x_send = BF16(clip(round(x_local / s_local), -128, 127) · s_local)`（在 A5 适配分支上同步支持 `a5_int8_reduce` 与 `a5_mxfp8_reduce` 线包扰动）；③ 交由真实的 `tp_group.all_reduce` 完成跨卡求和并送入下游残差合并首读者。

- **源码接入位置**：`fault_injection/b3/service_tp_operand.py:97 prepare、fault_injection/b3/service_tp_operand.py:173 decide、fault_injection/b3/service_tp_sum.py:174 TPSum.collective、fault_injection/b3/service_tp_sum.py:262 TPSum.read`
- **五份正式清单目标模块 / 首读者**：`q4`: `self_attn.o_proj / mlp_hyper_connection.combine_and_mix.prev_block_output` | `q4_bf16`: `self_attn.o_proj / mlp_hyper_connection.combine_and_mix.prev_block_output` | `v41`: `self_attn.wo_b / hc_post.x` | `muse15_bf16`: `self_attn.o_proj / tp_group.all_reduce` | `muse15_w8a8`: `self_attn.o_proj / tp_group.all_reduce`
- **停注还原与验收判据**：释放临时加数，恢复通信方法。结构按参与组一致，浮点值在本秩核对。

### 6.39 第 39 条：累加器溢出

- **规范操作与宿主段**：`matmul.accumulation_range`（宿主段 `pfi_matmul_accumulation_range`）
- **绑定语义角色（`Role`）**：`matmul_inputs`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：全部行有效且矩阵可读

**故障原机理与张量作用点**：与第 23 条（输出数据类型 `FP16` 范围不足）不同，第 39 条考察的是**矩阵乘（GEMM）硬件内核内部中间累加器的动态范围**：当两个每个元素都完全在 `BF16` 有限合法范围内的输入矩阵相乘时，若前一半 `K` 维持续累加巨大的同号正积、后一半 `K` 维累加完全等大反向的负积，其**精确数学总和恒等于 `0`**，但若硬件内部累加器在累加到 `K/2` 中途超越了内部累加器上限，就会不可逆地锁死在 `Inf` 并在随后加负无穷时变成 **`NaN`**！

> **【具体 Tensor 数据流与数学变换说明】**
> **精确数学和为 `0` 的对冲向量构造与真 GEMM 取证流程**：① 在 `matmul_inputs` Role（`lm_head / o_proj / wo_b`）确认当步全部行为有效行且内积维 `K` 为偶数；② 构造全部元素均为有限 `BF16` 值的私有对冲输入向量：令前半维 `[0 : K/2)` 与目标权重对应列形成大幅同号正乘积，后半维 `[K/2 : K)` 形成严格对称的反向负乘积，使得在高精度参考算术下精确内积和完全有限（趋近 `0`）；③ 将这份完全有限的 `BF16` 操作数直接送入**真实的 NPU 线性层 GEMM 内核**执行，由真实硬件乘加器产出可观测的溢出结果并对比高精度有限参考。原模块持久权重零改动。

- **源码接入位置**：`fault_injection/b3/service_matmul_ops.py:79 cancellation、fault_injection/b3/service_matmul_ops.py:101 cancellation_vectors、fault_injection/b3/service_matmul_call.py:61 OperandCall.prepare、fault_injection/b3/service_matmul_call.py:104 OperandCall.confirm、fault_injection/b3/service_matmul_head.py:24 RangeRead.deliver`
- **五份正式清单目标模块 / 首读者**：`q4`: `language_model.lm_head / logits_processor._gather_logits` | `q4_bf16`: `language_model.lm_head / logits_processor._gather_logits` | `v41`: `self_attn.wo_b / wo_b.all_reduce` | `muse15_bf16`: `self_attn.o_proj / linear` | `muse15_w8a8`: `lm_head / logits_processor._gather_logits`
- **停注还原与验收判据**：释放对照输入。把可观测的非有限结果与芯片内部寄存器行为分开记录。

### 6.40 第 40 条：KV Cache 更新路径中的物理线性地址精度丢失

- **规范操作与宿主段**：`kv.misdirect.in_block`（宿主段 `pfi_kv_misdirect_in_block`（兼容旧别名 `pfi_kv_update_misdirect`））
- **绑定语义角色（`Role`）**：`main_cache`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：同页合法目标槽

**故障原机理与张量作用点**：自定义缓存写入算子若曾用 `FP32`（仅 24 位有效尾数整数精度，超过 `16,777,216` 后最低位步进变为 `2` 甚至 `4`）或低精度地址公式计算物理 KV 池的线性元素偏移，最低位（LSB）精度舍入丢失会使原本应写入当前槽位 `slot` 的新键值错写进**同一物理页块（`block_size = 128`）内紧邻的合法槽位**（如 `slot - 1`），造成页内相邻 token 键值混叠覆盖。

> **【具体 Tensor 数据流与数学变换说明】**
> **同物理页邻槽错写与 `0 ULP` 双槽还原流程**：① 在 `main_cache` Role 的连续解码步，校验当前请求的新分配槽 `slot_curr` 在**同一物理页块（Block）**内存在本请求已核实的相邻历史槽 `slot_adj`（严格禁止跨物理页或触碰其他并发请求的槽位，不满足同页条件时安全跳过）；② 同时保存本秩 `slot_curr` 与 `slot_adj` 两个物理槽的写前原始字节底本：将当前新生成的键值错写入同页邻槽 `slot_adj`，而 `slot_curr` 保留同请求历史种子值，模拟线性地址低位精度丢失造成的页内覆盖；③ 当步原生注意力核读取完整物理页表消费混叠后的 KV，随后**立即在步尾将两个槽位双双按本秩底本 `0 ULP` 逐字节恢复**。

- **源码接入位置**：`fault_injection/b3/service_kv_address.py:11 adjacent_write、fault_injection/b3/service_qsa_state.py:148 MainWrite.route_pair、fault_injection/b3/service_qsa_state.py:182 MainWrite.seed、fault_injection/b3/service_qsa_state.py:51 MainWrite.__init__、fault_injection/b3/service_qsa_cache.py:241 QsaCache.read`
- **五份正式清单目标模块 / 首读者**：`q4`: `self_attn / generic_block_sparse_attention` | `q4_bf16`: `self_attn / generic_block_sparse_attention` | `v41`: `self_attn / npu_sparse_flash_mla` | `muse15_bf16`: `self_attn / attn.impl.forward` | `muse15_w8a8`: `self_attn / attn.impl.forward`
- **停注还原与验收判据**：临时写入限定合法槽。读后按本秩原址还原，核验别名、页代与缓存失效。

### 6.41 第 41 条：算子内存越界

- **规范操作与宿主段**：`kv.tail_corruption`（宿主段 `pfi_kv_tail_corrupt`）
- **绑定语义角色（`Role`）**：`main_cache`　|　**操作保真度**：算子边界等价近似　|　**触发条件**：物理页尾列已发布

**故障原机理与张量作用点**：算子在写回分页 KV 缓存槽或相邻 DMA 搬运时若尾块长度/步长计算失误，常将物理缓存页槽末尾的连续若干列（如最后一个 `32` 元素对齐 Vector 块）异常清零或踩坏，导致注意力读取到尾部特征缺失的残损键值。

> **【具体 Tensor 数据流与数学变换说明】**
> **物理页池 `data_ptr()` 强校验与槽尾 `32` 列原址清零还原流程**：① 在 `main_cache` Role 等本步新 KV 槽正式发布到 HBM 物理池后，强制核验槽位视图底层存储指针 `slot.storage().data_ptr()` 与引擎主 KV 物理池完全属于同一物理分配（杜绝改在无效拷贝上）；② 保存本秩该物理槽末尾 `32` 列的写前原始字节底本，随后在真实物理页槽上将**末尾 `32` 列原址清零**（其余前导列字节逐位保持不变，且绝对不访问槽边界之外的任何非法地址）；③ 原生注意力内核（`generic_block_sparse_attention` / `npu_sparse_flash_mla` / `attn.impl.forward`）直接从物理页池读取该尾列清零槽位完成本步计算，紧接着**在步尾立即按写前底本恢复尾 `32` 列并核验 `0 ULP` 字节一致**。

- **源码接入位置**：`fault_injection/b3/service_tail.py:33 TailLease.__init__、fault_injection/b3/service_tail.py:90 TailLease.call、fault_injection/b3/service_qsa_state.py:51 MainWrite.__init__、fault_injection/b3/service_qsa_cache.py:241 QsaCache.read`
- **五份正式清单目标模块 / 首读者**：`q4`: `self_attn / generic_block_sparse_attention` | `q4_bf16`: `self_attn / generic_block_sparse_attention` | `v41`: `self_attn / npu_sparse_flash_mla` | `muse15_bf16`: `self_attn / attn.impl.forward` | `muse15_w8a8`: `self_attn / attn.impl.forward`
- **停注还原与验收判据**：临时写入限定合法槽。读后按本秩原址还原，核验别名、页代与缓存失效。


---

## 附录 A　1–41 条标准故障机理总览速查表

下表汇总全部 `1–41` 条标准故障机理的定级、绑定语义角色（`Role`）、公开规范命令、宿主 `cfe.cnf` 段名以及核心 Tensor 变换与恢复契约，供技术评审与测试对账逐行检索：

| 行号 | 标准故障名称 | 最高保真度定级 | 绑定 `Role` | 规范操作名（`dcat / registry`） | 宿主 `pfi_*` 段名 | 核心 Tensor 动作与停注恢复契约 |
| :---: | --- | --- | --- | --- | --- | --- |
| **#1** | 预设配置与实际需求不匹配 | 配置或部署范围外 | — | 独立验证（无在线命令） | — | 部署长度、并行度或资源预设与实际负载不匹配。以边界请求验证启动、容量与调度表现。 |
| **#2** | 权重量化错误 | **原机理一致** | `projection` | `weight.requant_bias` | `pfi_weight_rq_bias` | 根据实际码域处理目标权重。按物理分配去重，将带偏差的量化码写回分片，保留偏移参数的对应关系。 临时码与尺度随调用释放。第 2、21 行走持久恢复，重载后核验物理分配及派生尺度。 |
| **#3** | 优化器配置与标杆不一致 | **算子边界等价近似** | `shared_gate` | `activation.swiglu_precision` | `pfi_activation_swigl_614edeaf` | 把门控投影拆成 Gate、Up，仅降低 Gate 的有效精度。真实 SwiGLU 计算 SiLU(Gate) 与 Up 的逐元素积。 释放私有实参并解除激活包装。验证 Up 与未选行。 |
| **#4** | 量化矫正数据集分布与实际使用不一致 | 配置或部署范围外 | — | 独立验证（无在线命令） | — | 校准集与线上分布不同，量化制品对实际激活范围估计有偏。重新校准并在同一验证集比较制品精度。 |
| **#5** | 竞品相关功能未实现未适配 | 配置或部署范围外 | — | 独立验证（无在线命令） | — | 所需功能缺少可执行实现或对应硬件适配。对照能力矩阵，使用实际模型调用验证实现。 |
| **#6** | 代码实现逻辑错误：未考虑长序列适配 | **原机理一致** | `rotary` | `rope.position_clip` | `pfi_rope_position_clip` | 位置越过契约上界后按上界读相位表，多个位置共享旋转相位。用实际位置判断，避免把分词前字符数当成长度。 释放改写的索引或临时读表结果。跨步缓存按本代失效。 |
| **#7** | 参数配置错误 | **算子边界等价近似** | `mlp_output`<br>`expert_capacity` | `mlp.contribution_loss`<br>`moe.expert_overflow` | `pfi_mlp_contribution_loss`<br>`pfi_moe_expert_overflow` | 在有效行上抑制部分 MLP 输出，残差分支仍读取自己的输入。用于检查前馈参数配置错误的影响。 释放私有贡献副本并查看原始输出所有者。检查未选请求与挂钩计数。 |
| **#8** | padding策略错误 | **原机理一致** | `residual_destination` | `pcp.restore_padding` | `pfi_pcp_restore_padding` | 用 PCP 重排与实际填充掩码找出已经初始化的填充行，将选中的恢复索引指向该合法行。 只改合法副本，核对未选行及原始残差。撤销索引和目标包装。 |
| **#9** | 离群值饱和 | **算子边界等价近似** | `projection` | `quant.saturation` | `pfi_quant_saturation` | 缩小逐行步长 s，按 round(x/s) 编码并截到 INT8 范围。较大的幅值落在相同端点，失去彼此差异。 释放私有量化码、输入和尺度，核对持久参数未改变。 |
| **#10** | 离群值数值挤压 | **算子边界等价近似** | `projection` | `quant.scale_overestimate` | `pfi_quant_scale_overestimate` | 按行高估动态尺度，用放大的步长重新编码。不同的小幅输入落入同一量化格。 释放私有量化码、输入和尺度，核对持久参数未改变。 |
| **#11** | 关键层/敏感算子精度坍塌 | **算子边界等价近似** | `projection` | `quant.activation_requant` | `pfi_quant_activation_requant` | 对选中投影的真实激活和逐行尺度执行粗粒度重量化。量化误差首先出现在送入矩阵乘的操作数。 释放私有量化码、输入和尺度，核对持久参数未改变。 |
| **#12** | token词表映射坍塌 | **算子边界等价近似** | `vocabulary` | `lm_head.vocabulary_collapse` | `pfi_lm_head_vocabula_b585f578` | 按本秩词表范围对目标行做低精度编码与写回。不同隐藏状态投到这些词行时，局部分数区分度下降。 不保存原始矩阵。停注重载并核验摘要，无法恢复时维持全前端隔离。 |
| **#13** | MoE 专家路由偏移 | **算子边界等价近似** | `expert_routing` | `moe.router_round` | `pfi_moe_router_round` | 在非哈希路由打分后降低有效精度。相近候选可能并列或换序，真实 TopK 和专家核继续消费。 撤除门控包装，清除本步映射。即使分数有差，TopK 也可能不变。 |
| **#14** | KV Cache量化位置编码信息丢失 | **原机理一致** | `main_cache` | `kv.key_quant.int4.token_post` | `pfi_kv_key_quant_int4_8e7b7d` | 按槽和 token 对位置旋转后的键分量进行四位量化往返。联合 KV 只处理布局声明中的目标分量。 临时写入限定合法槽。读后按本秩原址还原，核验别名、页代与缓存失效。 |
| **#15** | 大Batch下推理精度偏差 | **原机理一致** | `projection` | `quant.batch_scale_crowding` | `pfi_quant_batch_scal_8de01d8b` | 至少两个请求同处一步。合并真实有效行求绝对最大值，用 amax/127 重编 INT8，较小请求损失分辨率。 释放私有量化码、输入和尺度，核对持久参数未改变。 |
| **#16** | 低精度误差累积 | **算子边界等价近似** | `image_patches` | `vision.compute_precision` | `pfi_vision_compute_precision` | 本次调用的输入、权重和可用偏置转成 FP16 并截去指定尾数位。真实投影计算后转回入口 dtype。 持久参数只读。装卸时重置编码缓存及受影响的前缀缓存，检查下一次编码。 |
| **#17** | 代码实现逻辑错误：padding策略实现错误 | **算子边界等价近似** | `image_patches` | `vision.spatial_padding` | `pfi_vision_spatial_padding` | 按卷积核、步幅、膨胀与原始填充计算左侧和上侧补零量，按需裁去右侧和下侧，保留输出网格与时间轴。 持久参数只读。装卸时重置编码缓存及受影响的前缀缓存，检查下一次编码。 |
| **#18** | 确定性计算未实现 | **算子边界等价近似** | `norm` | `norm.output_gain`<br>`norm.split_reduce` | `pfi_norm_output_gain`<br>`pfi_norm_split_reduce` | 放大真实归一化结果，用于观察幅度异常传播。该操作只表示输出效果。 恢复方法，释放私有输出。检查输入和未选分量仍对应原请求。 |
| **#19** | 浮点数累加序不当 | **算子边界等价近似** | `head_reduction` | `lm_head.accumulation_precision` | `pfi_lm_head_accumula_be1655f3` | 沿 K 维分组计算本地部分积，以逆序合并 BF16 结果。有限精度加法对次序敏感。 卸除汇聚前的包装，释放部分和。词表矩阵不改写。 |
| **#20** | 硬件导致算子不支持未拦截 | **算子边界等价近似** | `projection`<br>`image_patches` | `projection.input_buffer_swap`<br>`projection.input_fp16_cast`<br>`vision.image_previous`<br>`vision.operand_quant` | `pfi_proj_in_buffer_swap`<br>`pfi_proj_in_fp16_cast`<br>`pfi_vision_image_previous`<br>`pfi_vision_operand_quant` | 按可用的同形前驱替换选中投影的输入，观察来源错误向后传播。 释放私有量化码、输入和尺度，核对持久参数未改变。 |
| **#21** | NPU适配引入额外参数 | **原机理一致** | `projection` | `weight.scale_corruption` | `pfi_weight_scale_corruption` | 改变权重解码使用的 weight_scale。若有物化的 weight_scale_fp32，一并核对其分配、共享关系与读取。 临时码与尺度随调用释放。第 2、21 行走持久恢复，重载后核验物理分配及派生尺度。 |
| **#22** | tensor下标超出数值范围 | **算子边界等价近似** | `rotary` | `rope.offset_wraparound`<br>`rope.position_row_swap` | `pfi_rope_offset_wraparound`<br>`pfi_rope_position_row_swap` | 用真实行字节步长计算有符号 16 位乘法回绕，并将负偏移映射至表内合法位置。 释放改写的索引或临时读表结果。跨步缓存按本代失效。 |
| **#23** | 精度溢出：数值格式精度不够导致精度溢出 | **算子边界等价近似** | `projection_output` | `projection.fp16_overflow`<br>`projection.nonfinite` | `pfi_proj_fp16_overflow`<br>`pfi_projection_nonfinite` | 利用各行实际峰值与符号构造有限因子，在 FP16 执行 baddbmm，并保留 FP32 有限参考。 释放私有结果并确认未选列不变。原生业务调度可继续。 |
| **#24** | 算子实现精度不一致：指数函数精度实现错误 | **算子边界等价近似** | `sampler` | `sampling.exponential_noise`<br>`sampling.repeat_counter` | `pfi_sampling_exp_noise`<br>`pfi_sampling_repeat_counter` | 保留本次随机抽样，只放大有效行奇数列的指数噪声。概率除以改变后的噪声再取 argmax。 恢复采样函数并结束当前代。按分支记录计数或噪声的消费结果。 |
| **#25** | 确定性计算未实现 | 配置或部署范围外 | — | 独立验证（无在线命令） | — | 多个参与者按不同顺序规约时，浮点结果可能不同。以通信工具重放相同输入，核对参与者、规约顺序及确定性配置。 |
| **#26** | 越界读写：内存踩踏覆盖 | **输出效果代理** | `residual_destination` | `attention.destination_misdirect` | `pfi_attention_destin_fdc252f5` | 在本次合法的残差私有实参中改变写入对应关系。按实际维度与有效行决定可操作范围。 只改合法副本，核对未选行及原始残差。撤销索引和目标包装。 |
| **#27** | 竞品实现不一致：特定私有数据排列格式 | **算子边界等价近似** | `alias` | `attention.alias_write_loss` | `pfi_attn_alias_write_loss` | 用私有副本承接本应回写原状态的更新。下一读者从同一代原存储读到缺少此次更新的值。 恢复持有者与可读视图，确认有效槽对应同一代。本支不把非连续视图当独立副本。 |
| **#28** | tiling切分策略的逻辑异常 | **输出效果代理** | `attention_key_mass` | `attention.denominator_proxy` | `pfi_attn_denom_proxy` | 按可见键组重算归一化分母相关贡献，把受影响结果送入门控前的实际读者。 释放私有重分页缓冲与历史索引。原 KV 池不因重排副本而改变。 |
| **#29** | 精度溢出：特定硬件数值格式导致精度溢出 | 配置或部署范围外 | — | 独立验证（无在线命令） | — | 特定硬件的数值表示范围与目标格式不匹配。以相同输入比较硬件结果和高精参考，记录硬件及软件栈。 |
| **#30** | 边界值异常 | **算子边界等价近似** | `norm` | `norm.variance_over`<br>`norm.variance_under` | `pfi_norm_variance_over`<br>`pfi_norm_variance_under` | 在归一化路径放大方差项，逆平方根缩小。保持通道对应和原始权重。 恢复方法，释放私有输出。检查输入和未选分量仍对应原请求。 |
| **#31** | 融合算子反量化位置不当 | **原机理一致** | `projection` | `quant.early_dequant`<br>`quant.previous_token_scale`<br>`quant.scale_transfer_corruption` | `pfi_quant_early_dequant`<br>`pfi_quant_previous_t_61a16aae`<br>`pfi_quant_scale_tran_3e4f6207` | 取同一有效行的两侧 INT8 码及对应尺度，先解码到 BF16 再乘。舍入位置随之改变。 释放私有量化码、输入和尺度，核对持久参数未改变。 |
| **#32** | 输入数据类型强转低精丢失 | **算子边界等价近似** | `image_patches` | `vision.input_quant` | `pfi_vision_input_quant` | 仅让高精激活经 E4M3FN 往返原 dtype，窄格式舍入损失无法反向恢复。权重和偏置直接取原值。 持久参数只读。装卸时重置编码缓存及受影响的前缀缓存，检查下一次编码。 |
| **#33** | tiling切分策略不同分支处理精度不一致 | **算子边界等价近似** | `attention_key_mass` | `attention.paged_blocksize_tiling` | `pfi_attn_blocksize_tiling` | 复制同一请求的可见历史，分别用原页宽与 192 页宽组织私有页表并运行原生 FIA。 释放私有重分页缓冲与历史索引。原 KV 池不因重排副本而改变。 |
| **#34** | 矩阵乘加融合后数据格式转换精度丢失 | **算子边界等价近似** | `projection` | `matmul.fused_cast_boundary` | `pfi_matmul_fused_cast` | 以真实偏置或尾段乘积作加数。比较 FP32 相加后转 BF16 与首段先转再加的结果。 释放私有量化码、输入和尺度，核对持久参数未改变。 |
| **#35** | 浮点数累加序不当 | **算子边界等价近似** | `attention_key_mass` | `attention.query_shape_tiling` | `pfi_attn_query_shape_tiling` | 对连续因果预填按每段至多 91 行重算，逐行保留可见前缀。比较整段与分段的原生结果。 释放私有重分页缓冲与历史索引。原 KV 池不因重排副本而改变。 |
| **#36** | 跨机器通信故障 | 配置或部署范围外 | — | 独立验证（无在线命令） | — | 跨机传输异常涉及进程组、设备或链路。核对传输、超时和集体通信回执，区分链路故障和局部量化误差。 |
| **#37** | 浮点 round 舍入方式处理与GPU不一致 | **原机理一致** | `projection` | `quant.rounding_bias` | `pfi_quant_rounding_bias` | 保持真实动态尺度，按可复算的码值把最近舍入改为向下取整。原生 QMM 读取新码。 释放私有量化码、输入和尺度，核对持久参数未改变。 |
| **#38** | 通信算子精度误差 | **算子边界等价近似** | `tp_local_quant_sum` | `comm.allreduce_quant.entry` | `pfi_comm_allreduce_q_fbda6ca2` | 对进入 TP 求和的本地部分量做量化和反量化。通信拓扑、集合类型与成员不变。 释放临时加数，恢复通信方法。结构按参与组一致，浮点值在本秩核对。 |
| **#39** | 累加器溢出 | **算子边界等价近似** | `matmul_inputs` | `matmul.accumulation_range` | `pfi_matmul_accumulation_range` | 对实际 BF16 矩阵乘构造有限且相互抵消的操作数，使中间累加可能出现非有限值。 释放对照输入。把可观测的非有限结果与芯片内部寄存器行为分开记录。 |
| **#40** | KV Cache 更新路径中的物理线性地址精度丢失 | **算子边界等价近似** | `main_cache` | `kv.misdirect.in_block` | `pfi_kv_misdirect_in_block` | 按真实物理槽找到同页合法的另一目标，使本次更新模拟线性地址精度损失后的混叠。 临时写入限定合法槽。读后按本秩原址还原，核验别名、页代与缓存失效。 |
| **#41** | 算子内存越界 | **算子边界等价近似** | `main_cache` | `kv.tail_corruption` | `pfi_kv_tail_corrupt` | 校验槽视图和池共享存储，在真实 KV 已发布的合法尾列原址清零，由原生核读取后恢复。 临时写入限定合法槽。读后按本秩原址还原，核验别名、页代与缓存失效。 |

---

## 附录 B　宿主 54 个 `pfi_*` 故障段接入边界、动作与首读者对照表

正式出包 `cfe/dcat/cfe.cnf` 共包含 **54 个 `[pfi_*]` 故障段（162 条 `+ / ? / -` 控制动作）**，由 **46 个精准机理段**（对应 35 条在线标准行，其中 `#24` 同时保留 `pfi_sampling_exp_noise` 与 `pfi_sampling_repeat_counter` 供不同采样器实例择一）与 **8 个通用现象段**组成；全部动作统一调用固定相对路径 `../precision_fi/dcatpfi-registry enable|status|disable <canonical>`，并在容器 CLI 层内置 **7 个历史旧命令名软兼容映射**。

| 序号 | 宿主 `cfe.cnf` 段名 | 规范操作名 | 标准行 | `Role` / 类别 | CLI 兼容旧名 | 源码入口函数与典型首读者 / A5 模拟周期 |
| :---: | --- | --- | :---: | --- | --- | --- |
| 1 | `pfi_effect_repeat` | `effect.repeat` | 通用 | `finite` | — | 入口 `dcatpfi_tools/effect_distribution.py:320 Distribution._repeat_id`；首读（q4/v41）：`采样边界，核对模型词表与协议` / `采样边界，核对模型词表与协议` |
| 2 | `pfi_effect_garbled` | `effect.garbled` | 通用 | `finite` | — | 入口 `dcatpfi_tools/effect_client.py:502 route`；首读（q4/v41）：`采样边界，核对模型词表与协议` / `采样边界，核对模型词表与协议` |
| 3 | `pfi_effect_rare_char` | `effect.rare_char` | 通用 | `finite` | — | 入口 `dcatpfi_tools/effect_client.py:502 route`；首读（q4/v41）：`采样边界，核对模型词表与协议` / `采样边界，核对模型词表与协议` |
| 4 | `pfi_effect_output_degrade` | `effect.output_degrade` | 通用 | `finite` | — | 入口 `dcatpfi_tools/effect_distribution.py:405 Distribution._degrade`；首读（q4/v41）：`采样边界，核对模型词表与协议` / `采样边界，核对模型词表与协议` |
| 5 | `pfi_effect_script_mix` | `effect.script_mix` | 通用 | `finite` | — | 入口 `dcatpfi_tools/effect_client.py:502 route`；首读（q4/v41）：`采样边界，核对模型词表与协议` / `采样边界，核对模型词表与协议` |
| 6 | `pfi_effect_script_hangul` | `effect.script_mix.hangul` | 通用 | `finite` | — | 入口 `dcatpfi_tools/effect_client.py:502 route`；首读（q4/v41）：`采样边界，核对模型词表与协议` / `采样边界，核对模型词表与协议` |
| 7 | `pfi_effect_script_cyrillic` | `effect.script_mix.cyrillic` | 通用 | `finite` | — | 入口 `dcatpfi_tools/effect_client.py:502 route`；首读（q4/v41）：`采样边界，核对模型词表与协议` / `采样边界，核对模型词表与协议` |
| 8 | `pfi_effect_nan` | `effect.nan` | 通用 | `diagnostic` | — | 入口 `dcatpfi_tools/effect_nan.py:14 NanOperand.__init__`；首读（q4/v41）：`采样边界，核对模型词表与协议` / `采样边界，核对模型词表与协议` |
| 9 | `pfi_activation_swigl_614edeaf` | `activation.swiglu_precision` | `#3` | `shared_gate` | — | 入口 `fault_injection/b3/service_gate_ops.py:24 reduce_gate`；首读（q4/v41）：`mlp.shared_expert / npu_swiglu` / `mlp.shared_experts / npu_dequant_swiglu_quant` |
| 10 | `pfi_attn_alias_write_loss` | `attention.alias_write_loss` | `#27` | `alias` | — | 入口 `fault_injection/b3/service_alias.py:13 equal_bits`；首读（q4/v41）：`linear_attn / causal_conv1d_update` / `self_attn / npu_sparse_flash_mla` |
| 11 | `pfi_attn_denom_proxy` | `attention.denominator_proxy` | `#28` | `attention_key_mass` | — | 入口 `fault_injection/b3/service_replay_ops.py:10 replay_row`；首读（q4/v41）：`self_attn / qsa.gate.o_proj` / `self_attn / mla.inverse_rotary.project`；A5 模拟 `12` 周期 |
| 12 | `pfi_attention_destin_fdc252f5` | `attention.destination_misdirect` | `#26` | `residual_destination` | — | 入口 `fault_injection/b3/service_destination_ops.py:37 Captured.operand`；首读（q4/v41）：`self_attn / mlp_hyper_connection.combine_and_mix` / `self_attn / npu_hc_post.residual` |
| 13 | `pfi_attn_blocksize_tiling` | `attention.paged_blocksize_tiling` | `#33` | `attention_key_mass` | — | 入口 `fault_injection/b3/bindings/tiling.py:32 decode`；首读（q4/v41）：`self_attn / qsa.gate.o_proj` / `self_attn / mla.inverse_rotary.project` |
| 14 | `pfi_attn_query_shape_tiling` | `attention.query_shape_tiling` | `#35` | `attention_key_mass` | — | 入口 `fault_injection/b3/bindings/tiling.py:53 prefill`；首读（q4/v41）：`self_attn / qsa.gate.o_proj` / `self_attn / mla.inverse_rotary.project` |
| 15 | `pfi_comm_allreduce_q_fbda6ca2` | `comm.allreduce_quant.entry` | `#38` | `tp_local_quant_sum` | — | 入口 `fault_injection/b3/service_tp_operand.py:97 prepare`；首读（q4/v41）：`self_attn.o_proj / mlp_hyper_connection.combine_and_mix.prev_block_output` / `self_attn.wo_b / hc_post.x`；A5 模拟 `12` 周期 |
| 16 | `pfi_kv_key_quant_int4_8e7b7d` | `kv.key_quant.int4.token_post` | `#14` | `main_cache` | `pfi_kv_rope_quant_loss` | 入口 `fault_injection/b3/primitives.py:99 key_quant`；首读（q4/v41）：`self_attn / generic_block_sparse_attention` / `self_attn / npu_sparse_flash_mla`；A5 模拟 `12` 周期 |
| 17 | `pfi_kv_misdirect_in_block` | `kv.misdirect.in_block` | `#40` | `main_cache` | `pfi_kv_update_misdirect` | 入口 `fault_injection/b3/service_kv_address.py:11 adjacent_write`；首读（q4/v41）：`self_attn / generic_block_sparse_attention` / `self_attn / npu_sparse_flash_mla`；A5 模拟 `12` 周期 |
| 18 | `pfi_kv_tail_corrupt` | `kv.tail_corruption` | `#41` | `main_cache` | — | 入口 `fault_injection/b3/service_tail.py:33 TailLease.__init__`；首读（q4/v41）：`self_attn / generic_block_sparse_attention` / `self_attn / npu_sparse_flash_mla`；A5 模拟 `12` 周期 |
| 19 | `pfi_lm_head_accumula_be1655f3` | `lm_head.accumulation_precision` | `#19` | `head_reduction` | — | 入口 `fault_injection/b3/service_reduction_ops.py:12 orders`；首读（q4/v41）：`language_model.lm_head / logits_processor._gather_logits` / `language_model.lm_head / logits_processor._gather_logits` |
| 20 | `pfi_lm_head_vocabula_b585f578` | `lm_head.vocabulary_collapse` | `#12` | `vocabulary` | — | 入口 `fault_injection/b3/service_vocabulary_ops.py:31 quantized_rows`；首读（q4/v41）：`language_model.lm_head / torch.nn.functional.linear` / `language_model.lm_head / torch.nn.functional.linear` |
| 21 | `pfi_matmul_accumulation_range` | `matmul.accumulation_range` | `#39` | `matmul_inputs` | — | 入口 `fault_injection/b3/service_matmul_ops.py:79 cancellation`；首读（q4/v41）：`language_model.lm_head / logits_processor._gather_logits` / `self_attn.wo_b / wo_b.all_reduce` |
| 22 | `pfi_matmul_fused_cast` | `matmul.fused_cast_boundary` | `#34` | `projection` | — | 入口 `fault_injection/b3/service_matmul_ops.py:17 cast_boundary`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul` |
| 23 | `pfi_mlp_contribution_loss` | `mlp.contribution_loss` | `#7` | `mlp_output` | — | 入口 `fault_injection/b3/service_expert_ops.py:8 mlp_rows`；首读（q4/v41）：`mlp / attn_hyper_connection` / `mlp / npu_hc_post` |
| 24 | `pfi_moe_expert_overflow` | `moe.expert_overflow` | `#7` | `expert_capacity` | — | 入口 `fault_injection/b3/service_dispatch_ops.py:61 checked_dispatch`；首读（q4/v41）：`mlp.experts.routed_experts / npu_moe_token_unpermute` / `mlp.experts.routed_experts / npu_moe_token_unpermute`；A5 模拟 `18` 周期 |
| 25 | `pfi_moe_router_round` | `moe.router_round` | `#13` | `expert_routing` | — | 入口 `fault_injection/b3/service_dispatch_ops.py:15 quantize_scores`；首读（q4/v41）：`mlp.experts.routed_experts / npu_moe_token_unpermute` / `mlp.experts.routed_experts / npu_moe_token_unpermute`；A5 模拟 `18` 周期 |
| 26 | `pfi_norm_output_gain` | `norm.output_gain` | `#18` | `norm` | — | 入口 `fault_injection/b3/primitives.py:11 norm_output`；首读（q4/v41）：`self_attn.q_norm / rotary_emb.forward` / `input_layernorm / dsa_v41_forward` |
| 27 | `pfi_norm_split_reduce` | `norm.split_reduce` | `#18` | `norm` | — | 入口 `fault_injection/b3/service_position_ops.py:82 split_reduce`；首读（q4/v41）：`self_attn.q_norm / rotary_emb.forward` / `input_layernorm / dsa_v41_forward` |
| 28 | `pfi_norm_variance_over` | `norm.variance_over` | `#30` | `norm` | — | 入口 `fault_injection/b3/service_position_ops.py:113 normalized_operand`；首读（q4/v41）：`self_attn.q_norm / rotary_emb.forward` / `input_layernorm / dsa_v41_forward` |
| 29 | `pfi_norm_variance_under` | `norm.variance_under` | `#30` | `norm` | — | 入口 `fault_injection/b3/service_position_ops.py:113 normalized_operand`；首读（q4/v41）：`self_attn.q_norm / rotary_emb.forward` / `input_layernorm / dsa_v41_forward` |
| 30 | `pfi_pcp_restore_padding` | `pcp.restore_padding` | `#8` | `residual_destination` | — | 入口 `fault_injection/b3/bindings/pcp.py:12 padding_mask`；首读（q4/v41）：`PCP 恢复索引与填充行` / `PCP 恢复索引与填充行` |
| 31 | `pfi_proj_fp16_overflow` | `projection.fp16_overflow` | `#23` | `projection_output` | — | 入口 `fault_injection/b3/service_nonfinite_ops.py:28 natural_overflow`；首读（q4/v41）：`language_model.lm_head / logits_processor._gather_logits` / `mlp.shared_experts.down_proj / torch._foreach_add` |
| 32 | `pfi_proj_in_buffer_swap` | `projection.input_buffer_swap` | `#20` | `projection` | — | 入口 `fault_injection/b3/service_projection.py:174 transform_projection`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul`；A5 模拟 `20` 周期 |
| 33 | `pfi_proj_in_fp16_cast` | `projection.input_fp16_cast` | `#20` | `projection` | — | 入口 `fault_injection/b3/service_projection.py:74 linear_compute`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul` |
| 34 | `pfi_projection_nonfinite` | `projection.nonfinite` | `#23` | `projection_output` | — | 入口 `fault_injection/b3/service_nonfinite_ops.py:82 substitute`；首读（q4/v41）：`language_model.lm_head / logits_processor._gather_logits` / `mlp.shared_experts.down_proj / torch._foreach_add` |
| 35 | `pfi_quant_activation_requant` | `quant.activation_requant` | `#11` | `projection` | `pfi_act_fake_requant、pfi_act_faulty_requant` | 入口 `fault_injection/b3/primitives.py:171 activation_quant`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul`；A5 模拟 `20` 周期 |
| 36 | `pfi_quant_batch_scal_8de01d8b` | `quant.batch_scale_crowding` | `#15` | `projection` | — | 入口 `fault_injection/b3/quant_squeeze.py:68 shared_codes`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul`；A5 模拟 `20` 周期 |
| 37 | `pfi_quant_early_dequant` | `quant.early_dequant` | `#31` | `projection` | — | 入口 `fault_injection/b3/service_projection.py:74 linear_compute`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul` |
| 38 | `pfi_quant_previous_t_61a16aae` | `quant.previous_token_scale` | `#31` | `projection` | — | 入口 `fault_injection/b3/service_scale_history.py:23 predecessor`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul`；A5 模拟 `20` 周期 |
| 39 | `pfi_quant_rounding_bias` | `quant.rounding_bias` | `#37` | `projection` | — | 入口 `fault_injection/b3/primitives.py:147 fixed_floor`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul`；A5 模拟 `20` 周期 |
| 40 | `pfi_quant_saturation` | `quant.saturation` | `#9` | `projection` | — | 入口 `fault_injection/b3/primitives.py:171 activation_quant`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul`；A5 模拟 `20` 周期 |
| 41 | `pfi_quant_scale_overestimate` | `quant.scale_overestimate` | `#10` | `projection` | — | 入口 `fault_injection/b3/quant_squeeze.py:79 _encode`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul`；A5 模拟 `20` 周期 |
| 42 | `pfi_quant_scale_tran_3e4f6207` | `quant.scale_transfer_corruption` | `#31` | `projection` | — | 入口 `fault_injection/b3/primitives.py:163 transfer_scale`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul`；A5 模拟 `20` 周期 |
| 43 | `pfi_rope_offset_wraparound` | `rope.offset_wraparound` | `#22` | `rotary` | — | 入口 `fault_injection/b3/service_position_ops.py:22 offset_rows`；首读（q4/v41）：`self_attn.rotary_emb / _forward_prepared` / `self_attn / npu_sparse_flash_mla` |
| 44 | `pfi_rope_position_clip` | `rope.position_clip` | `#6` | `rotary` | — | 入口 `fault_injection/b3/service_position_ops.py:34 logical_rows`；首读（q4/v41）：`self_attn.rotary_emb / _forward_prepared` / `self_attn / npu_sparse_flash_mla` |
| 45 | `pfi_rope_position_row_swap` | `rope.position_row_swap` | `#22` | `rotary` | — | 入口 `fault_injection/b3/service_position_ops.py:34 logical_rows`；首读（q4/v41）：`self_attn.rotary_emb / _forward_prepared` / `self_attn / npu_sparse_flash_mla` |
| 46 | `pfi_sampling_exp_noise` | `sampling.exponential_noise` | `#24` | `sampler` | `pfi_op_exponential` | 入口 `fault_injection/b3/service_sampling_ops.py:16 scale_exponentials`；首读（q4/v41）：`按在用采样器选择` / `按在用采样器选择` |
| 47 | `pfi_sampling_repeat_counter` | `sampling.repeat_counter` | `#24` | `sampler` | — | 入口 `fault_injection/b3/service_sampling_ops.py:33 repeat_counter`；首读（q4/v41）：`按在用采样器选择` / `按在用采样器选择` |
| 48 | `pfi_vision_compute_precision` | `vision.compute_precision` | `#16` | `image_patches` | — | 入口 `fault_injection/b3/primitives.py:84 mantissa`；首读（q4/v41）：`visual.patch_embed.proj / visual.position_add` / `vision.patch_embed.proj / vision.blocks.0.norm1` |
| 49 | `pfi_vision_image_previous` | `vision.image_previous` | `#20` | `image_patches` | — | 入口 `fault_injection/b3/service_visual_ops.py:36 previous_patches`；首读（q4/v41）：`visual.patch_embed.proj / visual.position_add` / `vision.patch_embed.proj / vision.blocks.0.norm1` |
| 50 | `pfi_vision_input_quant` | `vision.input_quant` | `#32` | `image_patches` | — | 入口 `fault_injection/b3/service_visual_ops.py:28 e4m3fn_inputs`；首读（q4/v41）：`visual.patch_embed.proj / visual.position_add` / `vision.patch_embed.proj / vision.blocks.0.norm1` |
| 51 | `pfi_vision_operand_quant` | `vision.operand_quant` | `#20` | `image_patches` | `pfi_op_input_precision` | 入口 `fault_injection/b3/service_visual_ops.py:48 symmetric_quant`；首读（q4/v41）：`visual.patch_embed.proj / visual.position_add` / `vision.patch_embed.proj / vision.blocks.0.norm1` |
| 52 | `pfi_vision_spatial_padding` | `vision.spatial_padding` | `#17` | `image_patches` | — | 入口 `fault_injection/b3/vision.py:42 asymmetric_patch_padding`；首读（q4/v41）：`visual.patch_embed.proj / visual.position_add` / `vision.patch_embed.proj / vision.blocks.0.norm1` |
| 53 | `pfi_weight_rq_bias` | `weight.requant_bias` | `#2` | `projection` | `pfi_w_faulty_requant` | 入口 `fault_injection/b3/primitives.py:37 offset_signed_codes`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul`；A5 模拟 `20` 周期 |
| 54 | `pfi_weight_scale_corruption` | `weight.scale_corruption` | `#21` | `projection` | — | 入口 `fault_injection/b3/primitives.py:133 expand_peak`；首读（q4/v41）：`qkv / npu_quant_matmul` / `index_query / npu_quant_matmul`；A5 模拟 `20` 周期 |
