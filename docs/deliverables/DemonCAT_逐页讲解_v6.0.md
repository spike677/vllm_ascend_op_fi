# DemonCAT 推理故障注入与跨模型适配 · 逐页讲解（v6.0）

适用产品版本：`0.5.0.dev2026123102`（深色版与浅色版页码及内容完全一致，共 26 页）。

- **主讲篇（第 1–16 页）**：双线介入坐标、采样边界通用现象、动态量化饱和数值推导、QSA 共享输入“一写双读”、融合核可见性定界、三层解耦契约与四维绑定、源码调用链、有效行 `spans` 定界、六类接入机制，以及五大子系统（量化投影、Norm/RoPE/残差、分页 KV/MLA/GDN、注意力 Tiling/MoE、2D/4D/5D 视觉与持久权重重载）的具体 Tensor 数据流与注入点，最后以 41 条机理全景矩阵收束（第 17 页 `END` 分隔）。
- **专题深潜篇（第 18–26 页）**：模块 Hook 绕过原理、三大异构模型（Qwen4 / DeepSeek V4.1 / Muse 1.5）层内算子流对照、V4.1 跨层共享缓存与索引、Muse 共享 `qk_norm` 与 TP4 复制头结构共识、多前端 `DP×TP×PCP×EP` 拓扑协同、跨镜像自动选路、`dcat.model.1` 零代码接入、`ToolRepository` 双入口架构与五类代表机理闭环判据。

---

## 第 1 页　DemonCAT 推理故障注入原理与跨模型适配

**本页核心**：通用现象在采样边界改写 logits 分布，精准机理在模型算子边界改写 Tensor 与驻留参数

本演示聚焦 DemonCATPFI (0.5.0.dev2026123102) 的核心工程原理、Tensor 数据流向与实际算子注入点。单一纯 Python wheel 与唯一 Worker 扩展 DemonCATWorkerExtension 同时承载通用现象（8 项）与精准机理（41 条标准机理 / 45 项在线操作）。模型结构差异由外置 dcat.model.1 清单声明，运行时在各 Worker 内定位真实生产者与首读者并保证本秩 0 ULP 恢复。

## 第 2 页　一条推理请求穿过模型时，两类故障在不同张量边界介入

**本页核心**：精准机理作用在视觉塔、Decoder 算子读写边与 LM-Head；通用现象作用在采样前的候选词元分数副本

全图展示一次 vLLM-Ascend 前向步骤的完整张量流：请求经分词与图像预处理进入 ModelRunner，prepare_inputs 生成本步有效行跨度 spans。多模态分支经 2D Linear / 4D Conv2d / 5D Conv3d 生成图像补丁嵌入，与词嵌入合并为 hidden_states [T, H] 进入 N 层 Decoder。Decoder 内依次经历归一化、输入投影/动态量化、RoPE 旋转、分页 KV / MLA / GDN 状态读写、注意力核心与 Tiling、残差/TP AllReduce、MoE/Dense MLP，最后进入 LM-Head [S, Vr] 与 Sampler logits [S, V]。

> **核对要点**：精准线必须核对“目标张量已按公式改变 + 下游首读者真实读取”；通用线固定在采样边界，与内部层名解耦。

## 第 3 页　通用现象在原生采样器选词前改写 logits 副本，不侵入内部算子

**本页核心**：薄 RuntimeBridge 对齐 MRv1/MRv2 与线性投机采样行，通道状态机保护思考段与工具 JSON 结构

通用现象线通过同一 DemonCATWorkerExtension 挂载在 ModelRunner 采样入口，无需公开 LogitsProcessor。每步推理先由模型算出原始词元分数 logits [S, V]，RuntimeBridge 提取有效请求与历史已接受词元，Recipient / PairedTag 状态机判断当前位置是否已进入最终用户正文（scope=auto），随后在私有副本上执行 7 类有限分布调整或 NaN 诊断，再交还原生采样器选词。

> **核对要点**：固定的是采样边界：换模型只需动态筛查当前 tokenizer 词池，无需依赖模型内部投影或注意力层名。

## 第 4 页　尺度偏小触发 INT8 编码非线性截断，改模块输出无法等价复现

**本页核心**：同一份浮点激活在动态量化时尺度缩小为 1/256，超出 [-128, 127] 的分量被硬截断，方向信息随之改变

左侧展示单元素饱和算例：x=1.2，正常 s=0.1 时量化码为 12；当 s 缩小 256 倍变为 0.1/256 时，x/s=3072 被 INT8 上限截断为 127，乘回新尺度仅剩约 0.0496。右侧进一步给出二维向量反例：权重 w=(1,1,0)，输入 A=(127,-64,127) 与输入 B=(63,0,127) 正常内积都是 63；若只给投影输出除以 256 两者都得 0.2461，但真实尺度饱和后 A 编码为 (127,-128,127) 输出 -0.0039，B 编码为 (127,0,127) 输出 +0.4961——一正一负，证明下游输出 Hook 根本无法反推上游截断！

> **核对要点**：要复现量化饱和，注入点必须位于 npu_dynamic_quant 产生产物之后、npu_quant_matmul 读取实参之前。

## 第 5 页　两条投影共用同一份量化输入时，在生产端改写一次、消费端核验两次

**本页核心**：Qwen4 分离权重分支先调用 npu_dynamic_quant 生成 PreparedLinearInput，再由主投影与索引投影分别读取

在 Qwen4 QSA 分离权重路径中，prepare_qsa_dynamic_quant 先对输入激活 x [T_phys, H] 执行一次 npu_dynamic_quant 产出共享 (quantized, scale)。DemonCAT 在 QsaProduction.dq() 返回处调用 activation_quant() 仅对有效行 spans 重算 (q', s') 并封装进 PreparedLinearInput。随后 qkv_proj.quant_method.apply 读取完整物理行，而 index_qk_proj.quant_method.apply 通过 qsa_dynamic_quant_prefix 截取前 num_actual_tokens 行；两个分支都不经过 nn.Module.__call__，工具在两次 npu_quant_matmul 入口分别核对 x1 与 pertoken_scale 同源消费。

> **核对要点**：一次生产改写、两次独立矩阵乘实参核对：主投影读全物理行，索引投影读有效前缀，各自权重保持不变。

## 第 6 页　按“单角色生产点与首读点是否同时封入黑盒”定界融合算子

**本页核心**：核外仍可见的输入张量照常绑定注入；仅当源与首读者均藏在融合核内部时，局部诚实记录 FUSED_SOURCE_UNEXPOSED

本页对比两类典型昇腾融合算子边界：上半幅是路由专家 grouped_matmul_swiglu_quant_v2，把 W13、SwiGLU 和 W2 前的动态量化封入一次内核调用，直接返回量化后的 (q, s)，W2 量化前的浮点激活不可见；下半幅是 DeepSeek V4.1 的 CANN MegaMoE 融合核（enable_fused_mc2=2）：进入融合核之前，router 门控分数 [T, E] 仍在 Python/Torch 层可见，因此 #13 moe.router_round 照常注入并核验 cann_mega_moe 首读；而派发与反排列合并封在核内，故仅 #7b expert_capacity 返回 FUSED_SOURCE_UNEXPOSED（切回 enable_fused_mc2=0 非融合 AlltoAllV/MC2 时 #7b 即完整暴露并命中）。

> **核对要点**：不因存在融合核就整层拉黑，也不用篡改输出去伪装核内中间故障——每个 Role 按真实可见读边独立判定。

## 第 7 页　把“怎么算错”、“在哪类张量边改写”与“具体模型/镜像实例”彻底解耦

**本页核心**：不拉 M×N 模型×故障代码分支：45 项精准操作复用纯数学原语，通过 18 个语义 Role 与四维运行时绑定落到实参

继承并升级 v3.1 第 5 页的三层分离思想：第一层 Contract 定义与模型名无关的纯数学扰动与不变量（primitives.py / service_catalogue.py）；第二层 18 个固定语义 Role 约束目标张量形态、生产时机、下游首读者与恢复责任；第三层在 Worker 启动和准入时执行四维正交绑定（dcat.model.1 清单 × 框架源码 AST/补丁探测 × HardwareProfile 算子能力 × ReplicaDiscovery 动态并行拓扑），组装为唯一的 CompositePlan / CompositeSession。

> **核对要点**：同类新模型复用已有 Role 与 BranchAdapter 时零新增 Python 代码，仅需提供一份外置 dcat.model.1 清单。

## 第 8 页　从 dcat 命令经单主控步边界排空，直达各 Worker 内部算子注入点

**本页核心**：1 至 N 个原生 API 前端共享同一个 0600 control.sock 主控；全体 DP EngineCore 在步边界协同安装与撤销

本页将 v3.1 第 6 页源码调用链更新至现役架构：第一行是宿主与多前端控制链：dcat / dcatpfi-registry 经 service_entry.py 解析规范名，连接同 UID 私有 0600 control.sock（支持 --api-server-count 1..N），Controller.switch 广播全体 DP EngineCore 执行步边界排空（默认上限 90s，空闲立即通过），再经 collective_rpc 调用 DemonCATWorkerExtension.dcat_service()；第二行是 Worker 内绑定链：读取 dcat.model.1 清单，组装 CompositePlan 并激活 CompositeSession；第三行是前向算子执行链：Runner.prepare_inputs 提取本步有效行 spans，Role Adapter 调用 primitives.py 改写目标 Tensor 并核验真实算子（如 npu_quant_matmul / FIA / F.conv3d）首读消费。

> **核对要点**：挂钩与卸钩一律在全体 EngineCore 排空在途推理步后原子执行，彻底杜绝半途改写或跨卡代际撕裂。

## 第 9 页　同一物理输入张量混有多个请求与对齐填充，改写严格按 spans 定界

**本页核心**：从 Runner.prepare_inputs 对齐 scheduler_output.num_scheduled_tokens，映射出本秩每条请求的精确行区间

在连续批处理与对齐填充下，算子收到的二维激活 X [T_alloc, H] 并非全部是有效 token。例如物理分配 8 行：请求 A 预填 3 个 token 占 [0,3)，请求 B 解码 1 个 token 占 [3,4)，末尾 [4,8) 是未使用的 padding 行。local_spans 把全局请求跨度与当前秩分片视图求交集：既防止污染 padding 引发非预期 NaN，又精确区分 #15（跨请求 A+B 共享峰值尺度）与 #31-B（仅在请求 A 内部 [1],[2] 借用前驱尺度，请求 B 的第 [3] 行绝不偷读请求 A 的末行 [2]）。

> **核对要点**：填充行绝不计入有效请求数；同请求前驱操作（如 #31-B）严格阻断跨请求串读，同批共享操作（#15）跨至少两个真实请求。

## 第 10 页　注入接口决定能触达哪一层 Tensor，恢复契约保证停注后零残留

**本页核心**：覆盖模块输出、量化/算子分派包装、原生算子配对重算、跨步缓存受控写回、持久参数流式改写与 TP 归约前包装

在 v3.1 第 8 页基础上整理现役全部 45 项精准操作的六类标准接入技术：纯 Python wheel 无外部私有 C++ .so 耦合，所有非持久操作只替换本次调用的私有操作数副本或受控恢复当前请求合法槽位；持久权重操作（#2/#12/#21）采用 0 字节快照、64 KiB 流式原址写入，并在停注时开放框架原生 reload_weights() 在线恢复（不支持重载的量化格式则 HTTP 503 闭锁隔离）。

> **核对要点**：无论采用哪种接入机制，停注均以“全组 hooks=0 + 本秩原址逐字节 0 ULP + 派生缓存失效”为唯一放流标准。

## 第 11 页　沿“浮点输入 → 动态量化 → 矩阵乘 → 格式转换”定位 13 项投影故障

**本页核心**：同一条投影链路上，每一个 Tensor 节点对应不同物理机理：区分输入源、生产码/尺度、消费端尺度、驻留权重与舍入边界

本页在一张完整 Tensor 数据流图上标出 projection 角色全部 13 个精准操作的精确坐标：上游浮点输入 X [T, K] 处有 #20 input_buffer_swap（借用同请求前一行输入）与 input_fp16_cast（输入窄化 FP16）；进入 npu_dynamic_quant 生产节点有 #9 saturation（s÷256 重算 q）、#10 scale_overestimate（s×64 重算 q）、#11 activation_requant（低位宽重量化）、#15 batch_scale_crowding（跨请求共享 amax/127）、#37 rounding_bias（保留真实 s 改用 floor 向下取整）；在 DQ 到 QMM 的尺度传递边上有 #31 scale_transfer_corruption（仅消费端 pertoken_scale 失配）与 previous_token_scale（借用同请求前驱尺度），以及 #31 early_dequant（提前反量化至 BF16 做浮点乘）；权重输入边上有持久写入 #2 weight.requant_bias 与 #21 weight.scale_corruption；乘加输出转换边界有 #34 fused_cast_boundary（先转 BF16 再加偏置 vs 先加再转的 1 ULP 差异）。

> **核对要点**：准入只看目标投影子层自身属性：量化主干中的浮点线性层走浮点计算契约（#20/#34），动态量化层走 DQ→QMM 契约。

## 第 12 页　沿“RMSNorm → 相位查表旋转 → 注意力残差合并”定位数值与寻址机理

**本页核心**：覆盖分块 BF16 平方归约、方差偏置、cos/sin 表长序列截断与 16 位字节偏移回绕、残差错位与 PCP 填充恢复

上半幅展示 Norm → RoPE 数据流：在 norm Role 上，#18 split_reduce 将输入在 BF16 下平方并按 63 列分块归约求和（算子边界等价近似），norm.output_gain 放大归一化输出（效果代理）；#30 variance_over / under 在 rsqrt(moment * gain + eps) 内直接缩放均方项改变方差分母。在 rotary Role 上，cos_sin_cache [L, D_rot] 按位置 positions 索引：#6 position_clip 将 ≥4096 的位置钳位到 4095；#22 offset_wraparound 用真实表行字节步长 stride 计算 p * stride 的有符号 16 位补码溢出并折回表内合法行，position_row_swap 模拟跨 4096 读错相位行。下半幅展示 residual_destination Role：#26 将注意力头输出错写入私有残差前缀列；#8 在 PCP>1 预填汇聚后将有效末行的 restore_hidden_states 恢复索引改指已初始化的真实填充行。

> **核对要点**：#22 通过有符号 16 位字节偏移回绕落回表内合法行，既精确复现下标溢出算术，又绝不触发设备内存越界崩溃。

## 第 13 页　标准分页 KV、MLA 576 维联合缓存与 GDN 递推状态的读写注入点

**本页核心**：不靠固定维度猜地址：从 slot_mapping 定位物理写槽，从 block_table 与可见长度反查同代注意力首读者

现代大模型并非只有单一 KV Cache 形态，DemonCAT 统一覆盖三类跨步状态：1) 标准分页 K/V（Muse 1.5 / Qwen4 主缓存）：K/V 各自按 [Pages, BlockSize, H_kv, D] 分页存储，#14 对旋转后写入的新 K 做逐 token INT4 对称量化往返，#40 将本步 K/V 改写至同物理页前一合法槽覆盖历史词元，#41 将新写 V 槽每头尾部 32 列清零；2) DeepSeek V4.1 MLA 联合缓存：[Pages, BlockSize, 1, 576] 单行同时承载 512 维压缩潜向量 kv_c 与 64 维旋转位置分量 k_pe，适配器先解析物理分区再对 64 维旋转段（#14）、槽地址（#40）或压缩段尾列（#41）精确落点；3) Qwen4 GDN 线性注意力状态：无 token 级分页槽，而是按请求槽维护 BF16 卷积状态 [Slots, Lc-1, C] 与 FP32 递归状态 [Slots, Hv, Dv, Dk]；#27 alias_write_loss 将更新写往断开别名的连续私有副本，使原状态视图丢失本步递推更新。

> **核对要点**：三种状态布局均只在当前请求合法拥有的槽位或私有视图上操作，核验真实首读后立即按本秩还原或失效缓存。

## 第 14 页　在原生 FIA 上构造配对切分重算，在 MoE 派发逆排列上定位超额贡献

**本页核心**：#33/#35 用真实昇腾注意力核对比不同页宽与查询分段的归约序；#13/#7b 分别介入 TopK 前门控与 Combine 前系数

上半幅讲解 attention_key_mass 角色的三项操作：#33 paged_blocksize_tiling 在单步解码时取同一可见 KV 历史，私有重分页为原页宽 128 与替代页宽 192 两次调用原生 npu_fused_infer_attention_score，仅当 128 对照与服务原值逐位相同且 192 产生真实归约差时替换（如 Muse TP4 8Q:1KV 在长上下文 >4608 tokens 时全局 13 层全部产生真实 FIA 差值）；#35 query_shape_tiling 在预填 >91 行时按 91 行切分连续 Query 并保留完整因果可见前缀调用原生注意力；#28 denominator_proxy 按每 4 个可见键重复首组键质量作输出分母代理。下半幅讲解 MoE 两条核心链路：#13 router_round 在 TopK 前按 amax/3 步长量化非哈希门控分数；#7b expert_overflow 在 AllGather / AlltoAllV / MC2 合并前找出路由最拥挤专家，沿真实逆排列映射将超出 ceil(valid*k/E) 容量的权重置零。

> **核对要点**：Tiling 机理不伪造随机噪声，只传递真实算子双切分路径产生的确定性 FMA 差值；MoE 容量严格校验非自逆反排列。

## 第 15 页　视觉投影在函数级替换三操作数，持久权重按 64 KiB 零快照流式写入并重载

**本页核心**：统一适配 2D Linear / 4D Conv2d / 5D Conv3d 视觉入口；输出端与持久参数各自核对首读者与本秩还原

左半幅展示 image_patches 角色的统一算子流：无论模型视觉塔使用 2D F.linear（Muse conv1_linear）、4D F.conv2d 还是 5D F.conv3d（Qwen4 patch_embed.proj），PatchCall 保持模块属性 weight/bias 只读，在底层投影函数调用处按图像网格传入私有 (x', W', b')：#16 对三操作数转 FP16 并截去 10 位尾数，#32 仅对输入 x 做 E4M3FN 往返，#20 operand_quant 对三操作数各自做 4-bit 对称伪量化，#20 image_previous 令每图末补丁复用前一补丁，#17 对 4D/5D 卷积做左上错移补零。右半幅展示输出端/通信/持久权重：#19 lm_head K 维 32 段逆序 BF16 累加，#23 FP16 乘加自然上溢与列 Inf，#38 TP AllReduce 前本地 INT8 往返，#39 全 K 正负对冲致中间累加器溢出；以及 #2/#12/#21 零快照 64 KiB 流式写入 → 停注调用原生 reload_weights()（成功则 RC=0 在线恢复，失败则全前端 HTTP 503 隔离）。

> **核对要点**：视觉模块原参数与入口张量保持只读（msProbe L0/L1/mix 可直接观测首差）；持久权重无内存容量上限且优先原生在线重载。

## 第 16 页　35 条在线机理行通过 18 个 Role 落到精确读写边，6 条非在线项独立分列

**本页核心**：保真度诚实分列：原机理一致 8 行 · 算子边界等价近似 25 行 · 输出效果代理 2 行 · 配置/制品/硬件/跨机独立验证 6 行

本页将 1–41 条标准故障机理完整收敛到 7 大计算域与 18 个语义 Role 中，供现场快速检索任一编号的注入位置：在线推理覆盖 35/35 主行（45 个精准操作，静态 CFE 46 段，因 #24 按实例采样器在 repeat_counter 与 exponential_noise 中择一），另 #1（部署参数不匹配）、#4（离线校准集偏移）、#5（后端功能未适配）、#25（独立集合通信确定性）、#29（特定硬件数值格式）、#36（跨机通信/BIOS）共 6 行由配置、离线制品或硬件专项验证，不用运行时加噪冒充。

## 第 17 页　END · 主讲收束与专题讨论导引

主讲部分聚焦通用现象与精准机理的核心 Tensor 数据流与注入点；后续页面供跨模型源码深潜讨论。

## 第 18 页　仍然叫 qkv_proj，普通 nn.Module 前向 Hook 却可能一次也不触发

**本页核心**：PyTorch 的 forward_hook 只在经过 Module.__call__() 时执行；共享量化与多流路径经常直接调用底层方法

本页直接继承 v3.1 第 16 页的经典对比图并扩充 DeepSeek V4.1 实例：上方是标准模块调用链 self.qkv_proj(x) -> nn.Module.__call__ -> forward -> forward_hook 正常触发；下方是 Qwen4 QSA 分离投影与 V4.1 多流预处理路径：框架先算好 prepared 或调用 cv_wq_b.quantize()，再直接调 layer.qkv_proj.quant_method.apply(layer.qkv_proj, prepared) 或 wq_b.matmul(...)。此时 qkv_proj 仅作为数据持有对象被读取权重，根本没进 __call__()，挂在模块上的 PyTorchFI 类前向 Hook 命中数为 0！

> **核对要点**：定位注入点必须沿实际调用链核对入口：改模块返回值找 __call__，改量化码与尺度必须挂到 quant_method 与算子入口。

## 第 19 页　同一套 18 个语义 Role 如何适配三种截然不同的大模型层内数据流

**本页核心**：Qwen4（混合线性+稀疏注意力+MoE）、DeepSeek V4.1（MLA 跨层共享+MegaMoE）与 Muse 1.5（滑窗/全局 FIA+共享 QK Norm）

本页并列拆解三大主力架构的完整层内算子流与 5 份正式模型清单（q4 / q4_bf16 / v41 / muse15_bf16 / muse15_w8a8）：1) Qwen4 (40 层)：30 层 GDN linear_attention（绑定 alias Role）与 10 层 QSA full_attention（绑定 main_cache、qsa projection）交替，外加 256 专家 MoE 与 5D Conv3d 视觉塔；2) DeepSeek V4.1：MLA 576 维联合缓存 + 跨层共享压缩 KV 与 TopK 索引，projection 绑定首索引源层 replicated wq_b，MoE 同时覆盖融合 MegaMoE 与非融合 AlltoAllV/MC2；3) Muse Glimmer 1.5 (52 层)：每 4 层交替 3 层滑窗 RoPE 注意力与 1 层全局 NoPE FIA 注意力（共 13 个全局层承载 #33/#35），共享 qk_norm 模块单层调用两次，视觉塔采用 2D Linear (conv1_linear -> ln_pre)。

> **核对要点**：数学原语 100% 共用；模型间的结构差异全部收敛到各自的 dcat.model.1 清单与共享 BranchAdapter 注册表。

## 第 20 页　第 26 层注意力同时读取第 20 层长程 KV 与第 24 层共享 TopK 索引

**本页核心**：只扫描单层模块名会漏掉跨层上游生产者；绑定与清理必须覆盖完整的源层—消费层依赖图

继承并精炼 v3.8 第 31 页：在 DeepSeek V4.1 的 DSA/MLA 架构中，并非每层都独立生成长程压缩 KV 与稀疏 TopK 块索引。以第 26 层（0 起点）为例：它的 npu_sparse_flash_mla 同时接收四路输入——本层生成的查询 q、本层滑动窗口缓存 ori_kv、第 20 层生成的长程压缩缓存 cmp_kv，以及第 24 层选出并由第 24–27 层共用的 cmp_sparse_indices。v41.model.json 显式记录 index_source_layer_ids 与 kv_source_layer_ids，使写入点定位在源层、消费核验与停注清理自动关联全部下游读者层。

> **核对要点**：改变第 26 层的稀疏检索索引必须追到第 24 层索引源；污染第 20 层长程 KV 后，清理须同步覆盖第 20..27 全部依赖层。

## 第 21 页　共享 qk_norm 按序分辨 Q/K，复制 KV 头按“跨秩结构 + 本秩字节”核验

**本页核心**：Muse 1.5 32Q/2KV 在 TP4 下每秩分得 8Q 与 1KV（Rank 0,1 复制 Head 0，Rank 2,3 复制 Head 1）

本页揭示 Muse 1.5 52 层 BF16 模型在 TP4 下的两个关键张量工程细节：1) 同一 self_attn.qk_norm 模块在每层注意力前先后被调用两次——第 1 次传入 Q [T, 8, 128]，第 2 次传入 K [T, 1, 128]。shared_qk_norm 适配器结合调用次序与头维度，仅在 Q 调用时注入归一化扰动，保证 K 分支原值不被连带放大；2) num_key_value_heads=2 在 TP4 下产生 2 份副本：Rank (0,1) 共同持有 KV Head 0，Rank (2,3) 共同持有 KV Head 1。由于上游 RowParallel AllReduce 浮点结合律，复制对之间天然存在细微 BF16 舍入差。DemonCAT 采用“跨秩结构与有限性共识（同代、同层、同槽、同形状、全有限）+ 每秩独立对照本秩写前底本 0 ULP 还原”，既彻底避免误拒天然跨卡浮点差，又严守每秩字节级精确恢复。

> **核对要点**：跨卡 AllReduce 天然存在 BF16 近零尾数差；跨秩只核离散结构与有限性，写后算术与停注还原严格对照本秩写前 0 ULP。

## 第 22 页　多 API 前端共享单主控，跨 DP 专家并行在全组 Worker 统一核验

**本页核心**：无论单前端还是多前端部署，控制面统一经 0600 control.sock 广播全体 DP EngineCore 并收齐全部秩回执

在 v3.1 第 11 页四卡图基础上全面升级至支持 --api-server-count 1..N 与 DP×TP×PCP×EP 全动态拓扑：左侧多个原生 API Server 前端并行受理业务 HTTP 流量，控制端通过同 UID 私有 0600 control.sock 直连唯一主控 Controller；主控广播全体 DP EngineCore（如 DP0 与 DP1）在步边界排空后，通过各组 collective_rpc 驱动所有 Worker（例如 8 秩 DP2×TP4/EP8 或 4 秩 DP2×TP2/EP4）同步挂载/查询/卸钩；由于 EP 跨越全部 DP 组，汇总查询与停注恢复必须收齐全部 4/8 个 Worker 的回执，不能只看收到 HTTP 请求的单个引擎。

> **核对要点**：EP 跨 DP 副本路由词元：即使某 DP 组本步无本地 HTTP 请求，其 Worker 上的专家仍可能处理远端 DP 派发来的词元。

## 第 23 页　模型和权重不变时，镜像升级可能改变 Runner、投影入口与采样算法

**本页核心**：通过 AST 方法签名与运行态补丁链扫描自动选路，不对上游 .py 文件设整文件 SHA-256 硬阻断

本页总结 vLLM-Ascend 不同版本（如 0.30 / 0.32 / 0.35 及专用定制镜像）的四处核心内部变化及 DemonCAT 的自适应机制：1) ModelRunner V1 vs V2：_prepare_inputs 返回三元组 vs prepare_inputs 返回 input_batch 对象，由 runner_api() 动态识别；2) 采样器补丁覆写：上游或镜像补丁可能将指数噪声除法（exponential_noise）替换为分类核采样（categorical / kernel_override），#24 自动检测实例真实采样器启用对应契约；3) QSA 投影融合度：分离投影、联合准备 _project_qkv_indexer_gate 与 4 分区合并权重自动按 output_partition_sizes 与方法存在性选路；4) MoE 融合开关：根据 enable_fused_mc2 与实际通信类（FusedMC2 / AlltoAllCommImpl / MC2CommImpl / AllGather）动态绑定路由与容量核验。

> **核对要点**：同一个 wheel 与同一份 .model.json 可跨多版昇腾镜像直接运行；采样器分支按实例真实加载算法自动择一。

## 第 24 页　沿产生端向下追、消费端向上溯，将核实后的读写边固化为模型清单

**本页核心**：内置 draft 工具从模型配置与权重索引生成草稿；只要算子协议在 58 条适配器内，新模型零代码接入

合并并升级 v3.1 第 9、10 页：接入新模型分为五步——解析 config.json/safetensors 头生成草稿、双向追踪生产者与首读者、核对 18 个 Role 分支、校验 model_sha256 并实机最小闭环验证。左侧给出真实的 dcat.model.1 核心结构摘录（含 layer_roles、projection.families 与 readers 契约），右侧明确界定“只改 JSON 清单即可放行”与“需要新增共享 BranchAdapter”的工程分界线。

> **核对要点**：清单只声明结构路径与期望首读者，不夹带可执行代码；自建清单与内置 5 份正式清单走完全相同的准入校验。

## 第 25 页　宿主 C/ELF dcat 与容器内 CLI 共用同一套规范名与回执状态机

**本页核心**：出包运行态采用同级 dcat/ 与 precision_fi/ 兄弟目录隔离，54 个 pfi_* 段零参数变形直通容器内主控

本页用一张清晰的进程与目录边界架构图替代冗长的命令罗列表（54 段完整拼写见随包 CSV 与手册附录）：宿主机侧 ToolRepository 打包后将 dcat/（含 C/ELF dcat 与 54 段 cfe.cnf，共 162 条动作）与 precision_fi/（含宿主包装脚本 dcatpfi-registry、pfi_aliases.json、统一 wheel 与 5 份模型清单）置于同级目录；执行 ./dcat "inject|query|clean pfi_*" 时，cfe.cnf 调用 ../precision_fi/dcatpfi-registry 经 docker exec 原样进入目标容器的 dcatpfi-registry；容器内精准线走 0600 control.sock 控制全体 DP EngineCore，通用线在场景 1 共用 control.sock、在场景 3 走回环 /collective_rpc。

> **核对要点**：宿主端只做纯净的 enable / status / disable 规范名透传，全部张量准入、多秩同步与还原审计均在容器内闭环。

## 第 26 页　先核实张量改写与首读者消费按定义发生，再独立评价模型业务回答变化

**本页核心**：即使模型依靠冗余答对同一道题，算子入口的张量变化与首读者计数也能给出确定性的注入与还原证据

对标 v3.1 最后一页（第 22 页），用五类核心机理的“具体 Tensor 注入动作 → 下游首读者生效判据 → 停注还原核验”做全篇技术收束：把“算子边界故障是否真实发生并被首读者消费”与“模型最终生成文本是否答错”严格区分记录，构成完整、可复查、零残留的工程闭环。

> **核对要点**：完整 41 条机理逐条公式与流程说明见《双线架构、Tensor 数据流与 41 条机理逐条说明》Word 手册；54 段命令见随包 CSV。
