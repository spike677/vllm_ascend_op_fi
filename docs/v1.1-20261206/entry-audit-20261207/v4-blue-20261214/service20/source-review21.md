# 两模型的源码审查与复测决策

[首批投影](projection-review.md)与 [Qwen4 其余行](review-q4.md)、[DeepSeek V4.1 其余行](review-v41.md)合在一起，每个模型覆盖 41 个原库行号。原始契约按 [41 行摘录](../../fault-contracts-41.json)中同号 reference_excerpt 和[来源](../../fault-contracts-41.source.json)追溯。后续补件取 [Qwen4 基线](../upgrade19/q4-baseline.json)及 [V4.1 基线](../upgrade19/v41-baseline.json)的 original。原文缺失、后补描述和冲突保留，尤其是 7、8、12、17、30、34、35、41。缺失的历史构建、触发形状或硬件证据不能用本次输出补齐。

手工判断计算对象、时机、传播关系、读者及必须保持的量。强度本身不决定等级。改变独立变量、只重现输出、或者缺失决定性读者时分别标记部分、代理或不足。回答文字仅作为效果记录。机理一致只对具体变体的计算关系负责。两个模型的首次审查和配置不适用项均保留。source_review21.py 只读取逐项意见、关联原件及复核身份，不在扫描阶段选点或推定等级。

## 阅读顺序与证据边界

- [Qwen4](q4-41.json) 和 [V4.1](v41-41.json) 每项的 original、review21.contract_excerpt、review21.reference_status 分别是补件、归档摘录和完整性。change、timing、consumer 记录原选点。review21 记录独立审查和原件摘要。原 mechanism 与 effect 字段只对应旧包。开发注入与恢复来自各自的活动矩阵，开发效果附原描述。首批在 product 中按公开名区分，包括未触发的共享尺度。两类证据不可合成一次新回归。
- 同一份 [SHA 索引](source-index21.json) 的 field 按旧 ZIP、包内路径和内层 wheel 定位。images 中 q2、q3、v2、v3 分别指两款模型的 A2、A3 镜像。references 的键使用原源码路径，逐行表的文件名、函数及行号与该键合用。additional 对应镜像内补取的 C/C++、自定义算子、链接和运行库。原始归档遗漏 C++，不能由归档没有文件推断镜像没有源码。
- Qwen4 旧包 28 行，另有第 41 行 V 尾列开发记录。V4.1 旧包 25 行，另有第 3 行独立 BF16 开发记录。两项均无旧包执行资格。第 27 行只复用第 15 行，不重复计数。第 25 行按决定不支持。第 29、36 行不改硬件。未试项只给出候选读者及反例，不承诺已经发生。
- 全部已测行仍须满足各自恢复要求。临时操作数必须保持原对象不变、确认真实读取、撤销所有包装。持久状态逐成员原址校验主副本和派生副本。直接 KV 写须证明槽位归属、所有在途读者和回收。私有替代区须核原页未变。通信要求成员同序、流完成、缓冲释放。所有路径还要证明在途归零、租约及绑定清空、下游缓存失效或隔离和新请求健康。旧样本证据不能证明大容量、并发、异步及前缀复用都安全。

## 从注册到实际分派

**Qwen4。** vllm_ascend/models/__init__.py:18–19 注册 Qwen4MoeForConditionalGeneration，Q/model.py:121、230、278 包装上游模型。基础 Decoder 在 N/model.py:197–370 分出 HC 序列并行和普通 MLP。Q/model.py:138–188 还共享候选索引缓存，不能把模块枚举次数当作独立物理对象。视觉由真实图片请求触发。ops/conv.py:23–26 的 forward_oot 转入 _forward_conv。GDN 的非投机更新与融合卷积分别核对，CANN fused_causal_conv1d.cpp:53 转入 aclnnFusedCausalConv1dV2，不能代替已观测的 causal_conv1d_update。

原审查对比了两份 Qwen4 归档的 Ascend Python 文件与上游 nvidia 模型文件。复核 Q/model.py:72、121、226–230 后改按实际引入的 amd/model.py 与 amd/qsa.py 追踪。两个目标镜像中这两个上游文件分别同 SHA，仍须核现场补丁。补核两模型[四份镜像的分派源码](dispatch-source43.json)，按安装路径及文件摘要关联，S0 仅证明源码身份。原对比中，运行代码差异集中在 Q/qsa.py 和 model_state.py，另有构建及版本文件差异。A2 qsa.py:596–599、1712–1725 可直接调用 quant_method.apply，A3:596、1709、1719 改走模块。先核实共享 prepared 输入、索引支路和投影输出，再决定可否绑定。A2:1220、1326 和 A3:1217、1323 的块大小条件不同。A3 model_state.py:133–156 调整 ngram 上下文，须按实际 token 归属。QSA 的主投影、合并索引投影、Norm+MRoPE、GBSA 和门控均有独立或融合路径。入口存在只说明可能到达。A3 实例须实测实际写入、选择和消费，不要求用户关闭快速路径。

**V4.1。** vllm_ascend/models/__init__.py:51–52 注册多模态外层，V/vl_model.py:69–91 决定视觉实例，V/model.py:450–564 建层角色和共享状态。V/indexer.py:68–80 的 wq_b 是复制投影，178–189 将输出还原为各头、局部旋转并按条件量化。D:445–491、618–664 组装查询和候选，V/indexer.py:264–286 进入 npu_quant_lightning_indexer_v3。D:664–749 决定常规页、压缩页与稀疏 MLA。须核对实际源层、倍率、共享候选缓冲、查询旋转和后继读取。权重复制不意味着词表、KV 或 EP 专家也复制。两份 Ascend Python 归档中差异在构建信息，硬件能力仍可能改变调用分支。

**两款的共同差异。** device/hardware_profile.py 的 Qwen4:408–461、V4.1:276–291 分别列出 MC2 能力。ops/fused_moe/fused_moe.py 的 Qwen4:175–190、V4.1:123 建立通信组。必须实测有效专家、实际通信、归并和读者，不能把 A2 的可用实现推给 A3 或由同名包推断实际路径。临时行、词表行、KV 和通信分别用调度有效段、实际词表分片、物理槽和组成员证明。无证据时只拒绝受影响路径。

## 原生边界

1. V4.1 镜像的 posembedding/inplace_partial_rotary_mul.cpp:35 传入 x、两个旋转表、模式和切片，框架 op_kernel/inplace_partial_rotary_mul.cpp:67–319 有多种 tiling 和交错分支。attention/sparse_flash_mla.cpp:165 将原页、压缩页、稀疏索引和两套块表交给 ACLNN。mhc/mhc_post.cpp:26 明确包含 residual。Qwen4 的 op_kernel/hc_post.cpp:34–63 和 attention/sparse_flash_attention.cpp:99 也提供对应调用边界。源码存在与本次二进制实际命中分开记录。未获得内部累加树和调度的项目留给现场。
2. 镜像中 _cann_ops_custom 的运行时 liboptiling.so 与 csrc/build/compat 下的构建链接分开核实。后者指向不存在的构建产物，不能据此宣布运行库缺失。HCOMM 头文件链接原在采集根之外，单独补查。见 [Qwen4 A2](links-q2.json)、[Qwen4 A3](links-q3.json)、[V4.1 A2](links-v2.json)、[V4.1 A3](links-v3.json)。
3. 第 38 行使用旧包内 native/libblue_hccl_quant.so 的实际摘要、符号及数值对照。参照 experiments/blue_rows14_40_38_20261201/hccl_quant.cpp:15–27、76–109，量化步长是最大绝对值除 127，调用真实归约后记录完成。fault_injection/b3/hccl_quant.cpp:15–26 使用三值。两文件的摘要见 native_comparison。旧库和源码的逐字节重构没有完成，不将其中任何一个仅凭同名直接登记到新制品。

## 下一批验证

[准入改动](admission21.md)影响两个部署所有已交付的量化变体。原机理回执与首错保留，准备新制品的逐项 dcat 和 CFE，不以旧服务的七项结果代替。优先核真实几何和投影读者、单成员拒绝和失效授权后的 clean。只在真实同批证明后计入共享尺度。V4.1 单序列拒绝不外推到模型。真实 ELF、现场命令、A3 TP8 与闭源路径独立跟踪。后续大规模自动接续保持关闭。

## A3 容器补证

同一 [Qwen4 A3 构建](q4-a3-import21.json) 的索引、ARM64 清单、配置 ID 和 17 个压缩层已核对。[dev1503 原生启动参数预检](qan2-review.json)与 [dev1504 TP8 无设备预检](tp8-q3-dev4.json)分别保留。后者和 A2 的动态量化与矩乘 schema 相同。新增 C++ 源码复核中，两个构建的 lightning_indexer.cpp、fused_causal_conv1d.cpp、sparse_flash_attention.cpp、hc_post.cpp 和 all_gather_quant_matmul.cpp 对应文件摘要相同。它们的实际调用仍由硬件和运行参数决定。

[原 ZIP 检查](../review19/findings.md)已覆盖四组入口及 28 个旧条目。当时两镜像在无设备下直接加载框架 Native 扩展均退出 134，本轮没有把 schema 检查解释为该问题已解决。A3 权重加载、实际参与的插件和通信库、真实设备上的扩展加载和八成员调度仍需独立验证。
