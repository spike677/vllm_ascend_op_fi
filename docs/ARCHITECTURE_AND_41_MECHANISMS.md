# 双线架构与 41 条机理

下文简写的 `bindings/`、`effects/` 和 `service_release/` 分别位于 [fault_injection/b3/](../fault_injection/b3/)、[dcatpfi_tools/](../dcatpfi_tools/) 和 [tools/](../tools/)。

[首页](../README.md) · [部署](../MANUAL.md) · [开发](DEVELOPER_GUIDE.md) · [机理](ARCHITECTURE_AND_41_MECHANISMS.md) · [宿主](TOOLREPOSITORY_INTEGRATION.md) · [A5](A5_ADAPTATION.md)

从[两条线的差异](#compare)、[覆盖边界](#limits)和[分行索引](#catalogue)开始。每条需求分别记录公式、核对对象、首读、可选注入位置和恢复依据。下文的四模型窗口是冻结的适用性记录，黄区、A5 和后续实测分开统计。

<a id="compare"></a>

## 两条产品线的 12 个区别

同一颗 wheel 提供 dcat 与 dcatpfi-registry。测试人员先选证据对象，再决定运行条件。

| 比较项 | 通用现象 Effects | 精准机理 Precision |
| --- | --- | --- |
| 验证目标 | 复现复读、生僻字、乱码和输出退化等用户可见异常。 | 验证特定错误对象、时序、首个消费者及恢复。 |
| 扰动对象 | 前向后的私有 logits，原生采样器决定词元。 | 层间实参、量化码和尺度、路由、缓存或持久参数。 |
| 入口 | MRv2 的 apply_sampling_params 或 MRv1 的 sample。 | 36 个操作通过 18 个 Role 选择已审核算子调用。 |
| 模型依赖 | 按 tokenizer 筛候选，无需逐层清单。 | 外置 dcat.model.1 revision 2 指定结构、路径与首读者。 |
| 图执行 | 评分发生在图外，保留经验证的原生图配置。 | 必须 --enforce-eager，保证 Python 读边可见。 |
| 投机解码 | 支持可核验线性 MTP 3、DFlash 5。NaN 拒绝投机。 | 关闭投机，保证真实有效位置与首读可核对。 |
| 外部共享 KV | 监控在途传输，忙时阻止卸钩。缺少观测字段不证明远端读回。 | 默认阻断，避免上游改值传播到共享池。 |
| 思考段 | 有限操作默认 scope=auto，识别协议后保护思考与工具段。 | 按前向有效行触发，思考和正文可能都受影响。 |
| 部署 | 场景 3 只挂扩展，或复用场景 1。 | 场景 1 另挂 Middleware，逐项 permit。 |
| 多 DP 通道 | 场景 1 由 Socket 确认全组。场景 3 HTTP 首组返回 3。 | 全组准备、暂停排空、挂载或回滚，清理受影响缓存。 |
| 多卡一致性 | 请求、位置与种子用 blake2s 取键，按全局词元编号计算噪声。 | ReplicaDiscovery 区分分片与复制。属主秩改写，复制组核对一致字节。 |
| 恢复 | 等待 pending=0，恢复原方法，全员 attached=false。 | 核对原址字节、派生副本和四类资源。终止式实例隔离重建。 |

依据《双线对比》第一节及 W7 MANUAL.md。选用场景 1 时，两线均受该实例的 eager 和无投机等条件约束。

## 通用现象如何定位一次真实采样

### 从请求到原生采样

RuntimeBridge 在本次启用时核对 Runner、采样器、签名、验证器和分片方法。Sampling 负责安装和撤回包装。MRv2 在原生采样参数处理前替换私有分数，MRv1 在原生 sample 边界处理，不直接指定返回词元。

| 时刻 | 动作 | 必须保留的事实 |
| --- | --- | --- |
| 请求加入 | add_request 登记请求和提示。runner.sample 建立本次采样上下文。 | 换槽后按请求归属核对，禁止借用上一请求状态。 |
| 投机验证 | _verify 和 shard_sampler_inputs 记录本秩核验区间。expand 对齐对应行。 | 线性草稿每层仅一个前驱。只改目标模型，不触碰辅助模型草稿缓存。 |
| 候选改分 | apply_sampling_params 读取替换后的私有 logits，随后继续原生惩罚与采样。 | 保持不合法候选、停止规则和原始张量。空分片不虚记命中。 |
| 结果结算 | reconcile 依据原生返回区分接受的草稿、拒绝尾部和补采位置。 | 候选改分行数可包含未返回的行。TP 副本计数不能相加当作输出长度。 |

### 思考与正文如何区分

PairedTag 跟踪配对标签，Recipient 核对接收者。auto 保护能识别的思考、工具及不明段。当前轮合法闭合的空思考块可以进入正文。无协议、旧 Runner 或裸文本请求回退 generation。显式 body 缺少可证明边界时拒绝。

非部分预填时，返回数加拒绝数等于本次行宽。MTP 3 的 4 行中若仅接受首个草稿并补采一个词元，计入用户返回前缀的只有两行。API 停止规则还可能进一步截短。

### 为什么原生贪心可能保持原答案

Muse 的 softcap=20 限制头部得分，但候选间仍可能相差很大。高档 MRv2 复读与指定文字混写考虑领先差距，单项上限 32。降准仅在前四名中竞争，保留第五名边界。领先差距至少 4 时用 min(0.84 × 分差, 22) 调整压力。加分、翻转第一名、最终选中和可见正文分开统计。

实现见 dcatpfi_tools/effects/runtime.py、effect_sampling.py、effect_target.py、effect_channels.py 和 effect_distribution.py 的 budget_for 与 _degrade。

## 精准机理的三层契约与四维解析

### 契约确定错误对象，运行时确定真实调用

| 层次 | 定义 | 验证依据 |
| --- | --- | --- |
| 公共契约 | service_catalogue.py 说明变体、数学动作、保持量、命中与恢复。 | 需求行号与公开名分开。#20 文本和图像由不同消费者读取。 |
| 语义角色 | 18 个 Role 固定生产者、注入时机与首读者。BranchAdapter 连接候选边界。 | W10、W11 各 54 条适配记录，展开为 65、87 个分支名，去重后为 50、68 个。候选分支数不表示执行通过。 |
| 运行时绑定 | 四维核实可达分支。CompositePlan.resolve() 按实际目标去重。 | 唯一 CompositeSession 管理全员挂载、消费、停注与失败回滚。 |

### 同一条契约在不同部署上如何落位

| 维度 | 检查内容 | 现场判据 |
| --- | --- | --- |
| 模型与权重 | 模型身份、几何、层族、投影布局、张量类型、真实零偏移及清单自身摘要。 | 仅模型目录元数据采用 audit_only。结构不符、许可缺失仍阻断。 |
| 镜像源码 | Interface.review() 核对位置参数和 AST 调用边。检查 patch_* 生效后的对象。 | 核对 msProbe 包装与 .default 的真实注册身份。注释变化不单独拒绝。 |
| 硬件与融合 | HardwareProfile 核对 A2/A3 分派、ND/NZ、QSA 分离或融合、FIA 与分页路径。 | 仅对命中的候选计数。融合源不可见时按分支报 FUSED_SOURCE_UNEXPOSED。 |
| 并行拓扑 | 实读 DP、TP、EP、PCP 的有序成员，核对分片归属和 GQA 复制组。 | 空载秩可替对端计算专家。需按真实派发域结算，不能仅看本地请求。 |

> 缺结构记 not_applicable。尚无真实读边证据记 blocked。运行时条件不满足另计跳过，不能计为通过。

依据 EXTENDING_MODELS_AND_FAULTS.md、models/README.md 与 fault_injection/b3/bindings/ 下的 registry、interfaces、branches、declarations 和 topology。

## 四模型各自验证了哪些物理路径

| 模型清单 | 分支与保持量 | 实卡边界 |
| --- | --- | --- |
| q4 | QSA 分离路径共享量化输入。融合分支按实际布局审查。线性注意力状态和路由专家各有独立读者。 | 124 使用完整 W4A8 真权重。TP2 常规覆盖 35 操作，TP1×PCP2 另验 #8。 |
| muse15_w8a8 | 52 层清单，39 层滑窗 RoPE 与 13 层全局 NoPE。5 类物理线性层支持动态量化。 | 合成四层包含 3 个滑窗层、1 个全局层及一层视觉塔。另测 1KV 双卡复制。 |
| muse15_bf16 | 共享无权重 qk_norm 先 Q 后 K。#20 用浮点私有输入，#39 用末层输出投影。 | 合成四层验证 BF16。没有动态激活码或整数投影权重。 |
| v41 | 40 层清单中索引查询与 MLA 联合缓存分开。MoE 按真实专家域验证。 | 取原层 0、2、20、21 的语言 dummy。视觉仅核验完整清单及镜像。 |

### 复制头与分片不能按卡号猜测

Muse 完整几何为 32Q / 2KV。若 TP4，每秩 8Q 与 1KV，kv_partition() 得到头序列 (0,0,1,1)。有序组内第 0、1 秩复制头 0，第 2、3 秩复制头 1。按复制组核对本次读者和浮点误差。本秩恢复按原始字节核验。124 只用 TP2 的 1KV 夹具验证一个复制对。

### 切换时如何维持互斥

本机控制端校验 UID、目标、启动代和 Socket 权限。call_utility_all_async 向全部 EngineCore 提交请求。精准切换前暂停和排空，清理后重置前缀与适用的编码器缓存。任何成员未决都保留原代，禁止并发重试另一条线。

六套 A2/A3 镜像为 Qwen4 开发栈、V4.1 0.32、Muse 0.35 的无卡预检。0.34 只有接口源码证据。未验证 A3 全量实卡或完整 52 层、40 层真权重。

<a id="limits"></a>

## 当前架构的适用边界

通用现象的 8 项复用可见采样边界，不需要特定层结构。受审图模式与 MRv2 线性 MTP、DFlash、DSpark 可用。非线性草稿树、投机 effect.nan、Watermark 并用受阻。显式 body 依赖可确认的协议，外接 KV 还须证明在途传输可安全清理。

精准目录有 36 项。专用 --enforce-eager，PP=1，关闭投机和共享外部 KV。单实例串行互斥。REGISTRY 的证据来自 Qwen4、V4.1、Muse 1.5 与无偏置 Llama，涉及 q4、0.32、0.35 及单列的 A5 模拟。模型名相似不能替代读者核验。

### 哪些变化需要新增代码

| 遇到的架构 | 失效的假设 | 最小增量与必测反例 |
| --- | --- | --- |
| 线性层带 bias | 如 Qwen2.5 的 qkv_bias。矩阵乘后仍可能加偏置。 | 显式绑定偏置和加法次序，核非目标切片与首读。拒绝偏置漏加或重复。 |
| 共享词表头 | tie_word_embeddings=True 时 #12 可能影响输入嵌入。 | 查真实存储、偏移和别名。无法隔离读写时拒绝。 |
| 标准 GQA + 普通 MoE | Mixtral、Qwen3-MoE 的路由及合并布局不同。 | 补专家域、权重回溯和首读适配。空载侧和远端贡献单测。 |
| 非 DSA 的 V3/R1 | 现有 V4.1 索引与窗口契约不能外推。 | 独立审查 MLA 源、页布局、分区及真实读者。 |
| ALiBi、sinks、attn_softcap | 改变分数偏置、可见集合或归一化顺序。 | 重建注意力分数与基线。不能套用词表 softcap。 |
| GELU、GeGLU、LayerNorm | SwiGLU 门控、RMSNorm 公式不成立。 | 核激活、均值、偏置与归一化轴，逐变体补测试。 |

> 仅已审算子、读者和恢复边界一致时可只写 JSON。其余情况按 Role 在 bindings/ 补局部适配器，工作量取决于可见性与验证成本。

## 从固定卡数组合转到真实拓扑

W9 解除二卡组合白名单，允许任意 DP ≥ 1 × TP ≥ 1 与可选 EP。实际准入取决于整除、头复制、真实进程组、角色分支及许可。

### bindings/topology.py 的 geometry 与 pin

| 对象 | 验证式 | 例子与拒绝情形 |
| --- | --- | --- |
| DP 与 TP | 均为正整数。常规 PP、DCP、PCP 为 1。Q 头数须能被 TP 整除。 | DP2×TP4 需要 8 名成员。PCP2 另限 DP1×TP1、无 EP、独立清单。 |
| K/V 头 | KV 能被 TP 整除时分片。否则 TP 必须能被 KV 整除并按头复制。 | KV2/TP4 产生两对。KV3/TP4 拒绝 TP_HEAD_PARTITION。 |
| 投影与专家 | 检查前馈宽度整除。EP 打开时按 DP×TP 核专家总数，核对真实所有者。 | 不整除报 TP_PARTITION 或 EP_PARTITION。Dense 不强取 EP 组。 |
| 组与身份 | service_replicas.observed_groups 取物理成员，control_groups 可给独立 Dense 引擎编号。 | 逻辑标签仅作控制对账。张量通信必须用本地真实组，不拼接虚拟通信组。 |

### V4.1 双栈的分支核对

0.32 MRv1 与 0.35 MRv2 分别核对行抽取、索引投影与采样。W4A8、W8A8 分别核实际量化方法、权重存储、scale 编码和专家本地范围。W4 专家与 W8 投影可共存，标签不决定单个模块的数据类型。

在 86 的 DP2×TP2/EP4、87 的 DP2×TP4/EP8 上，逐项收集多引擎能力交集、分支、全员清理证据及各自消费。零本地请求的专家属主也可能贡献远端结果。DP、TP 和 EP 的几何合格只说明容许继续绑定。

> 现场 V4.1 场景 3 通过不等于场景 1 全操作通过。正式包 W8 的 topology.pin 对多 DP 路径还有限制。W9 逐项结果不与 W6 或 W8 相加。

## W9 读边核查　V4.1 的运行栈与权重

> W9 同时核验 0.32 MRv1 与 0.35 MRv2。两栈分别检查真实输入、索引投影、采样器和专家权重。

### 先找真实输入轴，再核对采样器

| 维度 | 0.32 MRv1 路径 | 0.35 MRv2 路径 |
| --- | --- | --- |
| 准备输入 | quant_squeeze_v1.SqueezeV1._bind 沿 _prepare_inputs 观察原生输入。 | 切到 prepare_inputs 与 prepare_v2，调用 SqueezeV2.prepare，补入 batch.positions。 |
| 索引与缓存 | service_v41_rows.QueryRows.spans 核索引的有效区间。 | service_v41_v2_rows.V2ReplayRows.observe 只给出行证据。真实读者要另查 service_v41_cache.JointReader。 |
| 采样 | service_sampling_site.candidate 配合 inspect_reader 核指数除法。 | 检查 categorical 或 kernel_override 的随机读者。两个公开名仍按同一 #24 槽位记。 |

带分片的 Runner 不自动获得所有投影资格。例如 SqueezeV1 对应的 MRv2 兼容桥显式排除 batch_sharder，命中 D032_SHARDED_ROWS 时应保留原因。通用现象在投机验证轴上的分片能力与此不同。

### 专家编码与线性投影分别验证

bindings/adapters.upgrade 为适用的既有联合缓存清单补充专家格式。service_expert_domain 与 service_expert_storage 仍区分 W4A8_DYNAMIC 的打包码和 W8A8_DYNAMIC 的整数域。检查 _get_mlp_weights 返回实物、专家属主与本地数量，不能从模型名推算每层格式。

### 单独授权的专家变体

service_catalogue.py 将 weight.bitflip.int8 独立列为第 21 行的现场候选。bindings/expert_codes.py 的 candidate 要求显式许可及 expert_codes 适配器。source 根据实际方案区分 W4 打包 INT32 与 W8 INT8。

Tiles.install 对首个选中路由层每个本地专家的 W13 首个 65,536 字节块执行逐字节 XOR 1。W4 仅改变低半字节。ExpertCodes.read 检查 apply_gmm1 或 apply_gmm1_act_quant 的真实消费，Tiles.restore 反查所有权并逐块还原。

W9 已核验 W4A8 W13 快照。这一变体独立于 weight.scale_corruption，不占 W10 的静态 36 项，不能用尺度操作许可代替。

## 41 行如何计数与查表

5 大工程批次管理验收顺序，16 类计算机理标签标注首次错误，5 档保真度说明可证明的关系，18 个运行时 Role 负责定位。四种分类彼此独立。

| 保真度 | 主行 | 能证明的范围 |
| --- | --- | --- |
| 原机理一致 | 9 | 对象、受损关系及首读时序一致，仍须逐次验证恢复。 |
| 算子边界等价近似 | 18 | 在可见边界构造操作数或选择错误，保留实际读者。 |
| 输出效果代理 | 4 | #23、#26、#28、#39 只验证可见效果或替代关系。 |
| 核内离线诊断 | 3 | #33、#34、#35。另有 #31-C 子例，无新增主行。 |
| 配置或部署范围外 | 7 | #1、#4、#5、#25、#27、#29、#36。 |

### 五批验收索引

| 批次 | 需求行 | 验证重点 |
| --- | --- | --- |
| 1 量化投影 | 2、9、10、11、20 文本、21、31、37 | 编码、尺度及持久写 |
| 2 归一化与位置 | 6、18、22、30 | 位置与输出、二阶矩 |
| 3 缓存与状态 | 14、15、40。41 在第 4 批后补验 | 别名、槽位与字节 |
| 4 专家与路由 | 7、13 | 贡献与路由选择 |
| 5a 计算与采样 | 3、12、19、23、24、34、39 | 激活、词表、归约与随机性 |
| 5b 注意力与布局 | 8、26、28、33、35 | 恢复索引、残差和分母 |
| 5c 视觉与通信 | 16、17、20 图像、32、38 | 图块、卷积与 TP 通信 |

前三档合计 31 行。#7、#10、#20、#30、#31 各多一个操作，共 36 个。普通清单 30 行 35 操作，#8 单独声明。#19 共名，#24 二选一。标签按 PRIMARY 统计，SECONDARY 不增加行数。

下表 L 表示实测解码层索引。W6 cycles.csv 给出代表绑定点和窗口。消费者列优先采用实测字段，空项按对应契约补注“（约）”，#8 按派生清单解释。窗口是实测范围，不表示全层均已命中。sat8 表示饱和到有符号 8 位整数范围。

<a id="catalogue"></a>

## 分行索引

| 需求 | 机理 | 在线公开名或边界 |
| --- | --- | --- |
| [#1](#row-1) | RoPE 伸缩配置错误 | 无运行时命令 |
| [#2](#row-2) | 持久整数权重偏移 | weight.requant_bias |
| [#3](#row-3) | SwiGLU 门控精度损失 | activation.swiglu_precision |
| [#4](#row-4) | 离线校准集失配 | 无运行时命令 |
| [#5](#row-5) | 模型缺少所需 RoPE 形态 | 无运行时命令 |
| [#6](#row-6) | 旋转位置超过上限后截断 | rope.position_clip |
| [#7](#row-7) | MLP 贡献丢失与专家容量溢出 | mlp.contribution_loss<br>moe.expert_overflow |
| [#8](#row-8) | PCP2 恢复索引错读填充行 | pcp.restore_padding |
| [#9](#row-9) | 重量化饱和 | quant.saturation |
| [#10](#row-10) | 批次尺度拥挤与单行尺度高估 | quant.batch_scale_crowding<br>quant.scale_overestimate |
| [#11](#row-11) | 激活编码与尺度失配 | quant.activation_requant |
| [#12](#row-12) | 词表权重坍塌 | lm_head.vocabulary_collapse |
| [#13](#row-13) | 专家路由分数舍入 | moe.router_round |
| [#14](#row-14) | 旋转后的 K 缓存精度损失 | kv.key_quant.int4.token_post |
| [#15](#row-15) | 状态别名写入丢失 | attention.alias_write_loss |
| [#16](#row-16) | 视觉卷积操作数精度下降 | vision.compute_precision |
| [#17](#row-17) | 卷积空间补边错位 | vision.spatial_padding |
| [#18](#row-18) | 归一化输出增益异常 | norm.output_gain |
| [#19](#row-19) | 矩阵乘部分积累加顺序改变 | lm_head.accumulation_precision |
| [#20](#row-20) | 文本行或图像补丁错用前驱 | projection.input_buffer_swap<br>vision.image_previous |
| [#21](#row-21) | 持久权重尺度损坏 | weight.scale_corruption |
| [#22](#row-22) | 位置编码读取前一行 | rope.position_row_swap |
| [#23](#row-23) | 投影结果出现正无穷 | projection.nonfinite |
| [#24](#row-24) | 随机采样中的计数或噪声偏差 | sampling.repeat_counter / sampling.exponential_noise |
| [#25](#row-25) | 独立 HCCL 通信故障 | 无运行时命令 |
| [#26](#row-26) | 注意力输出错入残差通道 | attention.destination_misdirect |
| [#27](#row-27) | 与 #15 同源的别名缺陷 | 无运行时命令 |
| [#28](#row-28) | 注意力归一化分母重复计入 | attention.denominator_proxy |
| [#29](#row-29) | 特定硬件条件下的缺陷 | 无运行时命令 |
| [#30](#row-30) | 归一化二阶矩高估与低估 | norm.variance_over<br>norm.variance_under |
| [#31](#row-31) | 前驱尺度误归属与固定倍率对照 | quant.previous_token_scale<br>quant.scale_transfer_corruption |
| [#32](#row-32) | 视觉图块输入低精度往返 | vision.input_quant |
| [#33](#row-33) | 分页解码内部累加 | 无运行时命令 |
| [#34](#row-34) | 图融合内部精度差异 | 无运行时命令 |
| [#35](#row-35) | 形状改变分块与浮点累加顺序 | 无运行时命令 |
| [#36](#row-36) | BIOS 部署配置 | 无运行时命令 |
| [#37](#row-37) | 量化舍入方向偏差 | quant.rounding_bias |
| [#38](#row-38) | 跨卡求和前的本地量化误差 | comm.allreduce_quant.entry |
| [#39](#row-39) | 矩阵乘累加范围异常 | matmul.accumulation_range |
| [#40](#row-40) | 同页缓存更新错槽 | kv.misdirect.in_block |
| [#41](#row-41) | 缓存尾列清零 | kv.tail_corruption |

源码按 [fault_injection/b3](../fault_injection/b3/) 定位。W6 统计为四模型同包历史核验，31 个在线主行、36 个槽位、117 个适用格，260 代。W10 以新包和实际实例重新发现。

<a id="row-2"></a>

## #2  持久整数权重偏移

> 批次 1     /     数值编码与重量化     /     原机理一致     /     1 个操作

`weight.requant_bias`     Role  `projection`

权重码整体偏移会影响该投影的每次前向。Qwen4 主模型虽为 W4A8，默认样例指向审核过的 W8 投影。

### 注入方法与保持量

排空后对目标整数权重原址写入 W′ = clamp(W + 96, −128, 127)，保持 weight_scale。读取 QMM 实参时核对同一存储。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>q10 |
| Muse W8A8 | L0.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>w860 / w803 |
| Muse BF16 | 无整数量化投影 | 无在线读者 | 不适用 |
| V4.1 | L1.self_attn.indexer.wq_b | npu_quant_matmul（约） | 通过<br>v03 |

### 实现位置与可选注入点

[`service_projection.py:179`](../fault_injection/b3/service_projection.py#L179)  PersistentOperands.install   /   [`bindings/projections.py:67`](../fault_injection/b3/bindings/projections.py#L67)  WriteSet.install   /   [`bindings/linear.py:106`](../fault_injection/b3/bindings/linear.py#L106)  projection_set

Dense W8 可改 weight_target 的层与角色。Qwen4 和 V4.1 沿各自受审整数投影，禁止把 W4 打包码当 INT8。

### 清理与验收

单对象 32 MiB、每秩合计 128 MiB。核对写后摘要变化、还原摘要等于写前及地址未变。Muse gate_up_proj 每秩 126.75 MiB，已超过单对象上限。

W6 双入口共 8 代，两秩消费 48 次。恢复文本与基线相同 8 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-3"></a>

## #3  SwiGLU 门控精度损失

> 批次 5a     /     操作数精度损失     /     算子边界等价近似     /     1 个操作

`activation.swiglu_precision`     Role  `shared_gate`

门控分量精度降低会改变非线性开度，随后与未变的 Up 分量相乘。

### 注入方法与保持量

对有效行的 Gate 私有副本向零截断至 1 位有效二进制位，计算 SiLU(Gate′) × Up。Muse 走稠密 MLP，另外两类架构走共享专家。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.mlp.shared_expert | npu_swiglu | 通过<br>q60 |
| Muse W8A8 | L0.mlp.act_fn | SiluAndMul.forward（约） | 通过<br>w860 |
| Muse BF16 | L0.mlp.act_fn | SiluAndMul.forward（约） | 通过<br>bf60 |
| V4.1 | L2.mlp.shared_experts | npu_dequant_swiglu_quant | 通过<br>v60 |

### 实现位置与可选注入点

[`service_gate_ops.py:24`](../fault_injection/b3/service_gate_ops.py#L24)  reduce_gate   /   [`service_gate_call.py:128`](../fault_injection/b3/service_gate_call.py#L128)  GateCall.activation   /   [`bindings/decoder.py:148`](../fault_injection/b3/bindings/decoder.py#L148)  Decoder.gate

按结构在共享专家 SwiGLU 与 Dense act_fn 间选。只降 Gate 精度，Up 是对照。

### 清理与验收

核对 Up、填充行和原存储保持，真实激活算子只读一次替换值。退出后释放临时输入并撤钩。

W6 双入口共 8 代，两秩消费 120 次。恢复文本与基线相同 8 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-6"></a>

## #6  旋转位置超过上限后截断

> 批次 2     /     索引与映射错误     /     原机理一致     /     1 个操作

`rope.position_clip`     Role  `rotary`

长上下文中的多个词元错误地读取同一个旋转角。

### 注入方法与保持量

在旋转调用前令 p′ = min(p, 4095)。仅 p ≥ 4096 改变。W6 的 Qwen4 长输入为 4,102 token。Muse 完整清单仅 39 个滑窗层带旋转，Micro4 仅前三层。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn.rotary_emb | _forward_prepared | 通过<br>q60 |
| Muse W8A8 | L0.self_attn.rotary_emb | attn.forward（约） | 通过<br>w860 |
| Muse BF16 | L0.self_attn.rotary_emb | attn.forward（约） | 通过<br>bf60 |
| V4.1 | L0.self_attn | npu_sparse_flash_mla | 通过<br>v60 |

### 实现位置与可选注入点

[`service_position_ops.py:47`](../fault_injection/b3/service_position_ops.py#L47)  rotary_operand   /   [`bindings/decoder.py:138`](../fault_injection/b3/bindings/decoder.py#L138)  Decoder.rope

按层族切到 indexed_rope、sliding_rope、standard_rope 或 MLA 旋转读边。不能在 NoPE 层模拟截断。

### 清理与验收

以 4095 和 4096 为相邻对照。检查逻辑位置和 cos_sin_cache 原件不变，线性注意力和全局 NoPE 层跳过。用完私有索引即释放。

W6 双入口共 8 代，两秩消费 100 次。恢复文本与基线相同 8 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-7"></a>

## #7  MLP 贡献丢失与专家容量溢出

> 批次 4     /     专家与路由错误     /     算子边界等价近似     /     2 个操作

① `mlp.contribution_loss`     Role  `mlp_output`

② `moe.expert_overflow`     Role  `expert_capacity`

分支一丢掉特定位置的整行 MLP 贡献。分支二只丢弃最热专家的超额贡献。

### 注入方法与保持量

① 残差合并前，将有效绝对位置 p mod 2 = 0 的 MLP 输出置零。② 按真实派发域去重，最热专家并列取最小编号，容量 C = ceil(有效路由数 / 专家数)。仅在合并时把它的超额权重清零，不重归一化。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| ① Qwen4 | L3.mlp | attn_hyper_connection | 通过<br>q60 |
| ① Muse W8A8 | L0.post_feedforward_layernorm | residual.add（约） | 通过<br>w860 |
| ① Muse BF16 | L0.post_feedforward_layernorm | residual.add（约） | 通过<br>bf60 |
| ① V4.1 | L0.mlp | npu_hc_post | 通过<br>v60 |
| ② Qwen4 | L0.mlp<br>路由专家合并 | npu_moe_token_unpermute | 通过<br>q60 / dp10 |
| ② Muse W8A8 | Dense 无专家 | 无在线读者 | 不适用 |
| ② Muse BF16 | Dense 无专家 | 无在线读者 | 不适用 |
| ② V4.1 | L2.mlp<br>路由专家合并 | npu_moe_token_unpermute | 通过<br>v60 / ve60 |

### 实现位置与可选注入点

① [`service_mlp.py:143`](../fault_injection/b3/service_mlp.py#L143)  MLPOperand.producer   /   [`bindings/decoder.py:193`](../fault_injection/b3/bindings/decoder.py#L193)  Decoder.post   /   [`bindings/rms.py:122`](../fault_injection/b3/bindings/rms.py#L122)  CarriedResidual.read_mlp

① 沿 MLP 到超连接、标准残差或下一层归一化。② 容量只在已证明槽位顺序的合并端清零，不能挪到路由前。

② [`service_dispatch_ops.py:97`](../fault_injection/b3/service_dispatch_ops.py#L97)  overflow_weights   /   [`service_moe_call.py:350`](../fault_injection/b3/service_moe_call.py#L350)  Forward.weighted   /   [`bindings/combine.py:95`](../fault_injection/b3/bindings/combine.py#L95)  private_combine

AllGather、AllToAllV 与 MC2 分别核有效行和逆排列。W12 在 FusedMC2 的路由选择与 fused_experts 首读处核验 #13。反排列槽不可见时仅 #7b 返回 FUSED_SOURCE_UNEXPOSED。

### 清理与验收

保留残差和共享专家。逐次核对派发顺序及空载秩代算的远端贡献。合并返回后释放副本。Dense 只适用①。

W6 双入口共 16 代，两秩消费 900 次。恢复文本与基线相同 14 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-8"></a>

## #8  PCP2 恢复索引错读填充行

> 批次 5b     /     索引与映射错误     /     原机理一致     /     1 个操作

`pcp.restore_padding`     Role  `residual_destination`

预填分块汇聚后，末个有效位置读到已初始化的 padding 行。

### 注入方法与保持量

仅 Qwen4 的独立清单启用 TP1×PCP2。真实汇聚后复制恢复索引和缓冲。84 行中有 81 行有效时，把索引 80 的源行从 38 改为 39。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | pcp_manager | pcp.restore_hidden_states | 通过<br>q860 |
| Muse W8A8 | 未核验 PCP2 恢复读边 | 无在线读者 | 阻断 |
| Muse BF16 | 未核验 PCP2 恢复读边 | 无在线读者 | 阻断 |
| V4.1 | 未核验 PCP2 恢复读边 | 无在线读者 | 阻断 |

### 实现位置与可选注入点

[`bindings/pcp.py:101`](../fault_injection/b3/bindings/pcp.py#L101)  PCP.restore   /   [`bindings/pcp.py:23`](../fault_injection/b3/bindings/pcp.py#L23)  redirect   /   [`service_restore_index.py:59`](../fault_injection/b3/service_restore_index.py#L59)  substitute_index

Qwen4 专用 TP1×PCP2 清单。切回第 26 行必须恢复解码器残差绑定，不能同名互换。

### 清理与验收

只接收单请求、真实存在填充的预填。保留原索引并在读后逐位核验。无填充跳过，缺少恢复读边则 blocked。

W6 双入口共 2 代，两秩消费 4 次。恢复文本与基线相同 0 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-9"></a>

## #9  重量化饱和

> 批次 1     /     数值编码与重量化     /     算子边界等价近似     /     1 个操作

`quant.saturation`     Role  `projection`

激活步长偏小，正常值挤到整数边界。

### 注入方法与保持量

在动态量化后按 s′ = s / 256 和 q′ = sat8(round(x / s′)) 重编码。真实量化矩阵乘接收新码与新尺度。QSA 分离路径的共享输入只改一次，主投影和索引投影分别核读。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn.qkv_proj<br>另验跨引擎组合 | npu_quant_matmul（约） | 通过<br>q10 / dp10 |
| Muse W8A8 | L0.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>w860 / w803 |
| Muse BF16 | 无整数量化投影 | 无在线读者 | 不适用 |
| V4.1 | L1.self_attn.indexer.wq_b | npu_quant_matmul（约） | 通过<br>v03 |

### 实现位置与可选注入点

[`service_projection.py:50`](../fault_injection/b3/service_projection.py#L50)  transform_projection   /   [`quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75)  invoke_qmm   /   [`service_qsa_production.py:99`](../fault_injection/b3/service_qsa_production.py#L99)  QsaProduction.qmm

可选受审独立 DQ，或 QSA 共用输入。分离和第四片融合分别核对实参，禁重复改码。

### 清理与验收

核对饱和比例、有效前缀和实际读者。保留原激活、权重及 padding，清理时移除包装。dp10 另验跨引擎路径。

W6 双入口共 10 代，两秩消费 2664 次。恢复文本与基线相同 8 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-10"></a>

## #10  批次尺度拥挤与单行尺度高估

> 批次 1     /     数值编码与重量化     /     算子边界等价近似     /     2 个操作

① `quant.batch_scale_crowding`     Role  `projection`

② `quant.scale_overestimate`     Role  `projection`

同批峰值会挤压小幅值行的分辨率。单行高估也会让细节归零。

### 注入方法与保持量

① 取当步全部有效行的最大绝对值除以 127，所有行共用该尺度。单行跳过。② 令 s′ = 64s。两个变体都重算 q′ = sat8(round(x / s′))，再一起传入 q′ 和 s′。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| ① Qwen4 | L3.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>q60 |
| ① Muse W8A8 | L0.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>w860 |
| ① Muse BF16 | 无整数量化投影 | 无在线读者 | 不适用 |
| ① V4.1 | L1.self_attn.indexer.wq_b | npu_quant_matmul（约） | 通过<br>v60 |
| ② Qwen4 | L3.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>q60 |
| ② Muse W8A8 | L0.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>w860 |
| ② Muse BF16 | 无整数量化投影 | 无在线读者 | 不适用 |
| ② V4.1 | L1.self_attn.indexer.wq_b | npu_quant_matmul（约） | 通过<br>v60 |

### 实现位置与可选注入点

① [`quant_squeeze.py:68`](../fault_injection/b3/quant_squeeze.py#L68)  shared_codes   /   [`quant_squeeze.py:110`](../fault_injection/b3/quant_squeeze.py#L110)  transform   /   [`quant_squeeze_join.py:10`](../fault_injection/b3/quant_squeeze_join.py#L10)  local_spans

① 只在同一步的有效行间共享峰值。② 仅在同一投影读者处增大行尺度，二者互为对照。

② [`quant_squeeze.py:79`](../fault_injection/b3/quant_squeeze.py#L79)  _encode   /   [`quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75)  invoke_qmm

W8 动态量化路径。静态权重尺度另见第 21 行。

### 清理与验收

核实原码未直接配给放大尺度。对比大小幅值两行和单行反例，回收私有实参并移除读边。

W6 双入口共 12 代，两秩消费 656 次。恢复文本与基线相同 10 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-11"></a>

## #11  激活编码与尺度失配

> 批次 1     /     数值编码与重量化     /     算子边界等价近似     /     1 个操作

`quant.activation_requant`     Role  `projection`

激活编码前放大了输入，反量化仍使用旧尺度。

### 注入方法与保持量

在目标读边计算 q′ = sat8(round(256x / s))，仅把 (q′, s) 交给真实 QMM。与 #9 的区别在于该算子仍收到原尺度。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>q60 |
| Muse W8A8 | L0.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>w860 |
| Muse BF16 | 无整数量化投影 | 无在线读者 | 不适用 |
| V4.1 | L1.self_attn.indexer.wq_b | npu_quant_matmul（约） | 通过<br>v60 |

### 实现位置与可选注入点

[`service_projection.py:50`](../fault_injection/b3/service_projection.py#L50)  transform_projection   /   [`quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75)  invoke_qmm   /   [`bindings/projections.py:246`](../fault_injection/b3/bindings/projections.py#L246)  Projections.product

只在实际读 activation code 的 QMM 前换码。不能把改动落到 weight_scale。

### 清理与验收

核对旁路读者、原始激活和源尺度未改，清理私有输入并撤销绑定。

W6 双入口共 6 代，两秩消费 264 次。恢复文本与基线相同 6 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-12"></a>

## #12  词表权重坍塌

> 批次 5a     /     数值编码与重量化     /     算子边界等价近似     /     1 个操作

`lm_head.vocabulary_collapse`     Role  `vocabulary`

相邻词向量在粗量化网格上重合，候选得分趋同。

### 注入方法与保持量

默认选词元 10、11、12。持有分片的秩按特征均值居中，步长放大 256 倍，执行有符号 INT8 重编码和反量化并原址写回。核对线性层与跨卡汇聚。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | language_model.lm_head | torch.nn.functional.linear | 通过<br>q60 |
| Muse W8A8 | lm_head | lm_head.apply（约） | 通过<br>w860 |
| Muse BF16 | lm_head | lm_head.apply（约） | 通过<br>bf60 |
| V4.1 | language_model.lm_head | torch.nn.functional.linear | 通过<br>v60 |

### 实现位置与可选注入点

[`service_vocabulary_ops.py:94`](../fault_injection/b3/service_vocabulary_ops.py#L94)  VocabularyPatch.install   /   [`service_vocabulary_ops.py:116`](../fault_injection/b3/service_vocabulary_ops.py#L116)  VocabularyPatch.restore   /   [`bindings/outputs.py:109`](../fault_injection/b3/bindings/outputs.py#L109)  Outputs.head

模型级独立词表头。只有归属该词表行的秩写入。排查嵌入权重别名，不能改成中间层。

### 清理与验收

非属主秩零写入。局部快照上限 1 MiB。检查原址、形状与字节 SHA256，不以张量版本计数代替字节校验。

W6 双入口共 8 代，两秩消费 48 次。恢复文本与基线相同 6 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-13"></a>

## #13  专家路由分数舍入

> 批次 4     /     专家与路由错误     /     算子边界等价近似     /     1 个操作

`moe.router_round`     Role  `expert_routing`

分数靠近时，粗舍入会导致并列或改变选择集合。

### 注入方法与保持量

只处理有真实分数读者的非哈希层。逐行取 d = max(abs(score)) / 3，在原生 TopK 选择前将分数变为 round(score / d) × d。记录原集合、派发和合并。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L0.mlp | 原生选择器，随后合并<br>npu_moe_token_unpermute | 通过<br>q60 / dp10 |
| Muse W8A8 | Dense 无路由 | 无在线读者 | 不适用 |
| Muse BF16 | Dense 无路由 | 无在线读者 | 不适用 |
| V4.1 | L2.mlp | 原生选择器，随后合并<br>npu_moe_token_unpermute | 通过<br>v60 / ve60 |

### 实现位置与可选注入点

[`service_dispatch_ops.py:15`](../fault_injection/b3/service_dispatch_ops.py#L15)  quantize_scores   /   [`service_moe_call.py:158`](../fault_injection/b3/service_moe_call.py#L158)  Forward.gate   /   [`service_moe_call.py:163`](../fault_injection/b3/service_moe_call.py#L163)  Forward.linear

外部 gate 或内部线性真正产分后舍入，核对 TopK 的分数输入。纯哈希或无分数读者拒绝。

### 清理与验收

核对选择器实参和真实反排列。TopK 不变也要如实记录。归还分数副本、释放分支并撤钩。

W6 双入口共 8 代，两秩消费 1500 次。恢复文本与基线相同 5 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-14"></a>

## #14  旋转后的 K 缓存精度损失

> 批次 3     /     操作数精度损失     /     原机理一致     /     1 个操作

`kv.key_quant.int4.token_post`     Role  `main_cache`

已发布的键向量失真，后续注意力按错误的键计算分数。

### 注入方法与保持量

写后读前对新解码槽逐 token 做对称 INT4 往返，量化步长再缩至 1/16，写回 BF16。V4.1 只改 SWA 联合行末尾 64 维旋转区。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn | generic_block_sparse_attention | 通过<br>q10 |
| Muse W8A8 | L0.self_attn | attn.impl.forward（约） | 通过<br>w860 / w803 |
| Muse BF16 | L0.self_attn | attn.impl.forward（约） | 通过<br>bf60 |
| V4.1 | L0.self_attn | npu_sparse_flash_mla | 通过<br>v03 |

### 实现位置与可选注入点

[`bindings/paged.py:119`](../fault_injection/b3/bindings/paged.py#L119)  changes   /   [`bindings/paged.py:278`](../fault_injection/b3/bindings/paged.py#L278)  Paged.published   /   [`service_qsa_cache.py:241`](../fault_injection/b3/service_qsa_cache.py#L241)  QsaCache.read   /   [`service_swa_write.py:130`](../fault_injection/b3/service_swa_write.py#L130)  JointWrite.route_joint

标准分页、QSA 主池和 SWA 联合池各自定位旋转 K。索引池及非旋转部分不动。

### 清理与验收

标准分页要求单请求、单有效解码词元。核对物理槽、复制组与真实读者，读后原址恢复，停注按启用状态重置前缀缓存。保护非旋转区。

W6 双入口共 10 代，两秩消费 152 次。恢复文本与基线相同 10 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-15"></a>

## #15  状态别名写入丢失

> 批次 3     /     存储别名错误     /     原机理一致     /     1 个操作

`attention.alias_write_loss`     Role  `alias`

实际写者更新了临时副本，持久状态保留了旧值。

### 注入方法与保持量

先完成原生解码预热，再把目标引用指向已初始化的私有克隆。写者执行一次，验证副本发生变化、原槽仍是旧值。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L0.linear_attn | causal_conv1d_update | 通过<br>q60 |
| Muse W8A8 | 无对应状态 | 无在线读者 | 不适用 |
| Muse BF16 | 无对应状态 | 无在线读者 | 不适用 |
| V4.1 | L0.self_attn | npu_sparse_flash_mla | 通过<br>v60 |

### 实现位置与可选注入点

[`service_gdn.py:287`](../fault_injection/b3/service_gdn.py#L287)  Q4Alias.update   /   [`service_v41_alias.py:90`](../fault_injection/b3/service_v41_alias.py#L90)  AliasReader.scatter   /   [`service_alias.py:77`](../fault_injection/b3/service_alias.py#L77)  private_window

选择 GDN 状态更新或 MLA 的已审别名写者，必须先有旧状态。普通 Dense attention 无此角色。

### 清理与验收

核对后续状态读取，排空并失效相关缓存。Muse 没有对应递归或联合状态，不能借普通分页槽替代。

W6 双入口共 4 代，两秩消费 20 次。恢复文本与基线相同 4 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-16"></a>

## #16  视觉卷积操作数精度下降

> 批次 5c     /     操作数精度损失     /     算子边界等价近似     /     1 个操作

`vision.compute_precision`     Role  `image_patches`

视觉塔首层卷积输入、权重与偏置精度损失。

### 注入方法与保持量

在真实 Conv3d 调用中把三种私有操作数转成 FP16，截去 10 位尾数小数，执行卷积后转回原类型。W6 用 224×224 PNG 走真实视觉路径。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | visual.patch_embed.proj | visual.position_add | 通过<br>q60 |
| Muse W8A8 | 无 Conv3d | 无在线读者 | 不适用 |
| Muse BF16 | 无 Conv3d | 无在线读者 | 不适用 |
| V4.1 | 无 Conv3d | 无在线读者 | 不适用 |

### 实现位置与可选注入点

[`service_visual_ops.py:47`](../fault_injection/b3/service_visual_ops.py#L47)  patch_operands   /   [`service_visual.py:92`](../fault_injection/b3/service_visual.py#L92)  Visual.project   /   [`service_visual.py:99`](../fault_injection/b3/service_visual.py#L99)  Visual.read

仅已登记的 Conv3d 操作数。线性视觉塔只复用第 20 图像或第 32 行。

### 清理与验收

检查卷积输出和位置加法，持久权重保持。排空并重置编码器和前缀缓存。无偏置 Linear 不满足卷积几何。

W6 双入口共 2 代，两秩消费 4 次。恢复文本与基线相同 2 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-17"></a>

## #17  卷积空间补边错位

> 批次 5c     /     计算几何参数错误     /     算子边界等价近似     /     1 个操作

`vision.spatial_padding`     Role  `image_patches`

空间边界参数错误使图像特征平移并引入零值。

### 注入方法与保持量

在 Conv3d 输入顶部和左侧各补 15 个零，保持时间步幅和输出网格尺寸。核对位置加法和后续 blocks.0.norm1。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | visual.patch_embed.proj | visual.position_add | 通过<br>q60 |
| Muse W8A8 | 无 Conv3d | 无在线读者 | 不适用 |
| Muse BF16 | 无 Conv3d | 无在线读者 | 不适用 |
| V4.1 | 无 Conv3d | 无在线读者 | 不适用 |

### 实现位置与可选注入点

[`service_visual_ops.py:47`](../fault_injection/b3/service_visual_ops.py#L47)  patch_operands   /   [`service_visual.py:104`](../fault_injection/b3/service_visual.py#L104)  Visual.encode

仅卷积空间补边，保留时间及图块布局。不能只改线性投影输出。

### 清理与验收

不改变原模块参数，归还输入并重置编码器及前缀缓存。仅认可已核验的卷积几何。

W6 双入口共 2 代，两秩消费 4 次。恢复文本与基线相同 2 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-18"></a>

## #18  归一化输出增益异常

> 批次 2     /     归一化计算错误     /     原机理一致     /     1 个操作

`norm.output_gain`     Role  `norm`

RMSNorm 或 Q-Norm 的输出增益传参错误，改变下游输入幅值。

### 注入方法与保持量

正常归一化后将有效行私有输出改成 y′ = 256y。Muse 的共享无权重 qk_norm 先处理 Q，再处理 K，按调用次序与形状只替换 Q。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn.q_norm | rotary_emb.forward | 通过<br>q10 |
| Muse W8A8 | L0.self_attn.qk_norm | attn.forward（约） | 通过<br>w860 |
| Muse BF16 | L0.self_attn.qk_norm | attn.forward（约） | 通过<br>bf60 |
| V4.1 | L0.input_layernorm | dsa_v41_forward | 通过<br>v60 |

### 实现位置与可选注入点

[`service_position_ops.py:63`](../fault_injection/b3/service_position_ops.py#L63)  normalized_operand   /   [`bindings/decoder.py:32`](../fault_injection/b3/bindings/decoder.py#L32)  shared_norm   /   [`bindings/rms.py:82`](../fault_injection/b3/bindings/rms.py#L82)  CarriedResidual.weighted

标准带权重输入或注意力后 RMSNorm，Qwen4 加权 Q，Muse 共享 Q/K 的 Q 次。各自更换 reader。

### 清理与验收

用 K、残差、原权重和 padding 作保持量。验证下一算子实际读取增益结果。调用后释放副本，停注撤钩。

W6 双入口共 8 代，两秩消费 120 次。恢复文本与基线相同 8 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-19"></a>

## #19  矩阵乘部分积累加顺序改变

> 批次 5a     /     归约与分区错误     /     算子边界等价近似     /     1 个操作

`lm_head.accumulation_precision`     Role  `head_reduction`

BF16 加法不满足结合律，同一批部分积用不同顺序求和会得到不同结果。

### 注入方法与保持量

沿 K 维等分 32 段，复用同组部分积，逆序串行 BF16 累加。对照正序、二分树和原 GEMM。默认交给词表汇聚，Qwen4 派生门控清单交给 router._compute_routing。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | language_model.lm_head<br>L0.mlp（门控） | logits_processor._gather_logits<br>router._compute_routing | 通过<br>q60 / q960 |
| Muse W8A8 | lm_head | logits_processor._gather_logits（约） | 通过<br>w860 |
| Muse BF16 | lm_head | logits_processor._gather_logits（约） | 通过<br>bf60 |
| V4.1 | language_model.lm_head | logits_processor._gather_logits | 通过<br>v60 |

### 实现位置与可选注入点

[`service_reduction_ops.py:29`](../fault_injection/b3/service_reduction_ops.py#L29)  reduce_vocab   /   [`service_reduction.py:99`](../fault_injection/b3/service_reduction.py#L99)  OrderBinding.read   /   [`bindings/outputs.py:135`](../fault_injection/b3/bindings/outputs.py#L135)  Outputs.gather

Qwen4 可切 mlp 的 router_reduction，首读改为 router._compute_routing。多层实际命中须分项复核。

### 清理与验收

核验 order_deltas，保持输入及权重。q960 两入口各 83 行有差，TopK 分别变化 28、30 行，最终文本均未变。移除归约包装。

W6 双入口共 10 代，两秩消费 60 次。恢复文本与基线相同 9 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-20"></a>

## #20  文本行或图像补丁错用前驱

> 批次 1 / 5c     /     输入来源错误     /     算子边界等价近似     /     2 个操作

① `projection.input_buffer_swap`     Role  `projection`

② `vision.image_previous`     Role  `image_patches`

双缓冲或步进错误使当前输入误用前一个位置。

### 注入方法与保持量

① 同一请求的连续有效区间长度至少为 2 时，用倒数第二行替换末行。② 每幅图独立定位，在同一图块内用上一补丁替换末补丁。两者都使用私有副本。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| ① Qwen4 | L3.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>q60 |
| ① Muse W8A8 | L0.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>w860 |
| ① Muse BF16 | L0.self_attn.qkv_proj | linear（约） | 通过<br>bf60 |
| ① V4.1 | L1.self_attn.indexer.wq_b | npu_quant_matmul（约） | 通过<br>v60 |
| ② Qwen4 | visual.patch_embed.proj | visual.position_add | 通过<br>q60 |
| ② Muse W8A8 | vision_encoder.conv1_linear | ln_pre（约） | 通过<br>w860 |
| ② Muse BF16 | vision_encoder.conv1_linear | ln_pre（约） | 通过<br>bf60 |
| ② V4.1 | vision.patch_embed.proj | vision.blocks.0.norm1 | 仅镜像和 CPU |

### 实现位置与可选注入点

① [`service_projection.py:50`](../fault_injection/b3/service_projection.py#L50)  transform_projection   /   [`bindings/projections.py:95`](../fault_injection/b3/bindings/projections.py#L95)  private_previous   /   [`bindings/projections.py:171`](../fault_injection/b3/bindings/projections.py#L171)  Projections.linear_apply

① 请求内前驱。BF16 用私有连续副本，W8 核对码和行尺度。② 同图内前驱，不能跨图。

② [`service_visual_ops.py:35`](../fault_injection/b3/service_visual_ops.py#L35)  previous_patches   /   [`service_visual.py:65`](../fault_injection/b3/service_visual.py#L65)  Visual.images   /   [`bindings/outputs.py:164`](../fault_injection/b3/bindings/outputs.py#L164)  Outputs.patch

可选卷积或已审线性视觉塔。第一个图块保留，同波多图按独立范围绑定。

### 清理与验收

单行和跨请求边界跳过。BF16 保留门控、残差和原输入。图像路径按同波真实图像配对，读后释放副本并失效编码器缓存。

W6 双入口共 14 代，两秩消费 324 次。恢复文本与基线相同 14 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-21"></a>

## #21  持久权重尺度损坏

> 批次 1     /     尺度损坏与传递错误     /     原机理一致     /     1 个操作

`weight.scale_corruption`     Role  `projection`

权重码保持不变，受污染的尺度会让反量化幅值失真。

### 注入方法与保持量

同步修改 BF16 weight_scale 及派生 FP32 weight_scale_fp32，按原最大绝对值的 64 倍写入。逐投影核实两种实际读者。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>q10 |
| Muse W8A8 | L0.self_attn.qkv_proj 等 20 个投影 | npu_quant_matmul（约） | 通过<br>w860 / w803 |
| Muse BF16 | 无整数量化投影 | 无在线读者 | 不适用 |
| V4.1 | L1.self_attn.indexer.wq_b | npu_quant_matmul（约） | 通过<br>v03 |

### 实现位置与可选注入点

[`service_projection.py:115`](../fault_injection/b3/service_projection.py#L115)  PersistentOperands.operands   /   [`service_projection.py:234`](../fault_injection/b3/service_projection.py#L234)  PersistentOperands.restore   /   [`bindings/projections.py:78`](../fault_injection/b3/bindings/projections.py#L78)  WriteSet.restore

申请受审集合中的全部尺度和实际 FP32 副本。不能借 weight_target 把多点清单截短。

### 清理与验收

每对象 1 MiB、每秩合计 4 MiB。Muse 四层 20 投影共 40 张量，每秩 903,168 字节。两类尺度逐位还原。20 层隔离例每秩 4,515,840 字节，超限须另行批准并重建。

W6 双入口共 8 代，两秩消费 504 次。恢复文本与基线相同 8 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-22"></a>

## #22  位置编码读取前一行

> 批次 2     /     索引与映射错误     /     原机理一致     /     1 个操作

`rope.position_row_swap`     Role  `rotary`

索引偏移导致下一步沿用上一位置的旋转角。

### 注入方法与保持量

对实际旋转层的有效位置使用 p′ = max(p − 1, 0)，保留原位置张量与旋转表。仅变更此读者所见索引。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn.rotary_emb | _forward_prepared | 通过<br>q60 |
| Muse W8A8 | L0.self_attn.rotary_emb | attn.forward（约） | 通过<br>w860 |
| Muse BF16 | L0.self_attn.rotary_emb | attn.forward（约） | 通过<br>bf60 |
| V4.1 | L0.self_attn | npu_sparse_flash_mla | 通过<br>v03 |

### 实现位置与可选注入点

[`service_position_ops.py:47`](../fault_injection/b3/service_position_ops.py#L47)  rotary_operand   /   [`bindings/decoder.py:138`](../fault_injection/b3/bindings/decoder.py#L138)  Decoder.rope

同第 6 行旋转位置源。前驱是位置值的前一格，不是上一请求或上一物理槽。

### 清理与验收

位置 0 保持，位置 1 读 0。验证全局 NoPE 层未进入该路径，调用后释放私有索引。

W6 双入口共 8 代，两秩消费 96 次。恢复文本与基线相同 6 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-23"></a>

## #23  投影结果出现正无穷

> 批次 5a     /     中间精度与溢出     /     输出效果代理     /     1 个操作

`projection.nonfinite`     Role  `projection_output`

中间溢出可传播到词表汇聚、截断或残差通道。

### 注入方法与保持量

每个有效行在私有投影输出首列置 +inf。Muse 样本本地出现 3 个 +inf，双卡汇聚得 6 个，final_logit_softcapping=20 后读到 +20。V4.1 改末层共享专家输出。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | language_model.lm_head | logits_processor._gather_logits | 通过<br>q60 |
| Muse W8A8 | lm_head | compute_logits（约） | 通过<br>w860 |
| Muse BF16 | lm_head | compute_logits（约） | 通过<br>bf60 |
| V4.1 | L3.mlp.shared_experts.down_proj | torch._foreach_add | 通过<br>v60 |

### 实现位置与可选注入点

[`service_nonfinite_ops.py:15`](../fault_injection/b3/service_nonfinite_ops.py#L15)  substitute   /   [`service_nonfinite_ops.py:30`](../fault_injection/b3/service_nonfinite_ops.py#L30)  confirm   /   [`bindings/outputs.py:85`](../fault_injection/b3/bindings/outputs.py#L85)  Outputs.compute

可选词表汇聚、softcap 前或共享专家 down_proj 的真实输出读边。必须保留实际截幅。

### 清理与验收

核对三段计数或真实相加实参。其他列和权重保持，归还输出并撤钩。只能证明非有限值传播，无法定位核内溢出。

W6 双入口共 8 代，两秩消费 48 次。恢复文本与基线相同 8 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-24"></a>

## #24  随机采样中的计数或噪声偏差

> 批次 5a     /     采样随机性错误     /     算子边界等价近似     /     1 个操作

Role  `sampler`   MRv2  `sampling.repeat_counter`     MRv1  `sampling.exponential_noise`

随机采样重复使用分位点，或某些词元的指数噪声分母偏大。

### 注入方法与保持量

MRv2 对私有随机位置计数器按 1 取模，复用同一种子下的分位点。MRv1 在 probs / noise 之前将奇数词表列的指数噪声乘 65,536。按真实算法选择一个公开名。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | sampler.categorical_sample | categorical_sample | 通过<br>q10 |
| Muse W8A8 | sampler.categorical_sample | categorical_sample | 通过<br>w860 |
| Muse BF16 | sampler.categorical_sample | categorical_sample | 通过<br>bf60 |
| V4.1 | sampler.exponential_noise | probs.div_.argmax | 通过<br>v03 |

### 实现位置与可选注入点

[`service_sampling_ops.py:33`](../fault_injection/b3/service_sampling_ops.py#L33)  repeat_counter   /   [`service_sampling_cdf.py:28`](../fault_injection/b3/service_sampling_cdf.py#L28)  CategoricalRead.call   /   [`service_sampling_noise.py:26`](../fault_injection/b3/service_sampling_noise.py#L26)  DivisionRead.prepare   /   [`service_sampling_ops.py:16`](../fault_injection/b3/service_sampling_ops.py#L16)  scale_exponentials

按实际 categorical_sample 或指数噪声除法二选一。正温随机实测，禁止用贪心代验。

### 清理与验收

温度须大于 0。以贪心请求为反例，保留掩码和原生全局 RNG。归还私有参数并卸钩。两个名字只占一个槽位。

W6 双入口共 8 代，两秩消费 48 次。恢复文本与基线相同 7 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-26"></a>

## #26  注意力输出错入残差通道

> 批次 5b     /     写入目的错误     /     输出效果代理     /     1 个操作

`attention.destination_misdirect`     Role  `residual_destination`

写入目的错位会让未经门控或逆旋转的特征过早进入残差分支。

### 注入方法与保持量

取同位置的 QSA 门控前值、MLA 逆旋转前值或标准注意力输出，按头顺序覆盖私有残差第 1 通道可容纳的前缀。由原生合并算子读取。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn | mlp_hyper_connection.combine_and_mix | 通过<br>q60 |
| Muse W8A8 | L0.post_attention_layernorm | residual.add（约） | 通过<br>w860 |
| Muse BF16 | L0.post_attention_layernorm | residual.add（约） | 通过<br>bf60 |
| V4.1 | L0.self_attn | npu_hc_post.residual | 通过<br>v60 |

### 实现位置与可选注入点

[`service_destination.py:95`](../fault_injection/b3/service_destination.py#L95)  Q4Destination.attention   /   [`service_destination.py:118`](../fault_injection/b3/service_destination.py#L118)  V41Destination.attention   /   [`bindings/decoder.py:188`](../fault_injection/b3/bindings/decoder.py#L188)  Decoder.read_add   /   [`bindings/rms.py:146`](../fault_injection/b3/bindings/rms.py#L146)  CarriedResidual.add_destination

超连接、hc_post、标准残差或融合归一化。切到 pcp_manager 后只剩第 8 行恢复契约。

### 清理与验收

保留原地址和无关通道，合并后释放私有实参。该代理仅验证错位传播，不证明发生越界写。

W6 双入口共 8 代，两秩消费 120 次。恢复文本与基线相同 8 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-28"></a>

## #28  注意力归一化分母重复计入

> 批次 5b     /     归约与分区错误     /     输出效果代理     /     1 个操作

`attention.denominator_proxy`     Role  `attention_key_mass`

分块 Softmax 重放一组键的分母质量，使输出缩小。

### 注入方法与保持量

在首个可分组的有效因果行按每 4 键一组，统一指数最大值，sink 仅计一次。令总质量为 D、首组为 G，交给门控或逆旋转的私有结果为 y′ = y × D / (D + G)。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn | qsa.gate.o_proj | 通过<br>q60 |
| Muse W8A8 | L0.self_attn | sigmoid_gate.o_proj（约） | 通过<br>w860 / w803 |
| Muse BF16 | L0.self_attn | sigmoid_gate.o_proj（约） | 通过<br>bf60 |
| V4.1 | L0.self_attn | mla.inverse_rotary.project | 通过<br>v60 |

### 实现位置与可选注入点

[`service_replay.py:192`](../fault_injection/b3/service_replay.py#L192)  Q4Replay.gbsa   /   [`service_replay.py:255`](../fault_injection/b3/service_replay.py#L255)  V41Replay.mla   /   [`bindings/paged.py:105`](../fault_injection/b3/bindings/paged.py#L105)  proxy   /   [`bindings/paged.py:400`](../fault_injection/b3/bindings/paged.py#L400)  Paged.gated_read

可选 QSA 门控、MLA 逆旋转、Muse 后门控或 Llama 直连。只替换送往下游的私有结果。

### 清理与验收

Muse 输入 2,181 token 的样本末次可见键为滑窗 2,049、全局 2,183。核实门控与输出投影，释放副本。未修改 Softmax 核。

W6 双入口共 10 代，两秩消费 120 次。恢复文本与基线相同 9 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-30"></a>

## #30  归一化二阶矩高估与低估

> 批次 2     /     归一化计算错误     /     算子边界等价近似     /     2 个操作

① `norm.variance_over`     Role  `norm`

② `norm.variance_under`     Role  `norm`

二阶矩偏差改变归一化分母，接近零时 epsilon 的影响尤其明显。

### 注入方法与保持量

令 m = mean(x²)，由真实输入、权重和原始 ε 计算 y′ = x × rsqrt(a × m + ε) × w。① a = 64。② a = 1/64。无权重时 w = 1。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| ① Qwen4 | L3.self_attn.q_norm | rotary_emb.forward | 通过<br>q60 |
| ① Muse W8A8 | L0.self_attn.qk_norm | attn.forward（约） | 通过<br>w860 |
| ① Muse BF16 | L0.self_attn.qk_norm | attn.forward（约） | 通过<br>bf60 |
| ① V4.1 | L0.input_layernorm | dsa_v41_forward | 通过<br>v60 |
| ② Qwen4 | L3.self_attn.q_norm | rotary_emb.forward | 通过<br>q60 |
| ② Muse W8A8 | L0.self_attn.qk_norm | attn.forward（约） | 通过<br>w860 |
| ② Muse BF16 | L0.self_attn.qk_norm | attn.forward（约） | 通过<br>bf60 |
| ② V4.1 | L0.input_layernorm | dsa_v41_forward | 通过<br>v60 |

### 实现位置与可选注入点

① [`service_position_ops.py:63`](../fault_injection/b3/service_position_ops.py#L63)  normalized_operand   /   [`bindings/rms.py:49`](../fault_injection/b3/bindings/rms.py#L49)  normalized   /   [`bindings/decoder.py:132`](../fault_injection/b3/bindings/decoder.py#L132)  Decoder.norm

与第 18 行共用核验部位。① 放大二阶矩，② 缩小二阶矩，二者都保留真实 epsilon。

② [`service_position_ops.py:63`](../fault_injection/b3/service_position_ops.py#L63)  normalized_operand   /   [`bindings/rms.py:49`](../fault_injection/b3/bindings/rms.py#L49)  normalized

切换增益方向要换公开名。不得通过修改第 18 行常数冒充二阶矩误差。

### 清理与验收

两种变体分别核对输出与首读，保持 ε、权重、K 支路和非目标行。释放重算输出并卸钩。不能用 #18 的固定倍率代验。

W6 双入口共 16 代，两秩消费 240 次。恢复文本与基线相同 15 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-31"></a>

## #31  前驱尺度误归属与固定倍率对照

> 批次 1     /     尺度损坏与传递错误     /     算子边界等价近似     /     2 个操作

① `quant.previous_token_scale`     Role  `projection`

② `quant.scale_transfer_corruption`     Role  `projection`

相同整数码可因读取错误尺度而产生不同幅值。四个证据对象必须分开判定。

### 注入方法与保持量

① 31-B 保持 qₜ，实际 QMM 读取同请求上一有效位置的 sₜ₋₁。MRv1 索引投影仅取本步连续行。② F36 保持 qₜ 与源尺度，仅向目标读者传 sₜ / 256。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| ① Qwen4 | L3.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>q60 |
| ① Muse W8A8 | L0.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>w860 |
| ① Muse BF16 | 无整数量化投影 | 无在线读者 | 不适用 |
| ① V4.1 | L1.self_attn.indexer.wq_b | npu_quant_matmul（约） | 通过<br>v60 |
| ② Qwen4 | L3.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>q60 |
| ② Muse W8A8 | L0.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>w860 |
| ② Muse BF16 | 无整数量化投影 | 无在线读者 | 不适用 |
| ② V4.1 | L1.self_attn.indexer.wq_b | npu_quant_matmul（约） | 通过<br>v60 |

### 实现位置与可选注入点

① [`service_scale_history.py:23`](../fault_injection/b3/service_scale_history.py#L23)  predecessor   /   [`service_scale_history.py:163`](../fault_injection/b3/service_scale_history.py#L163)  History.commit   /   [`bindings/qsa.py:114`](../fault_injection/b3/bindings/qsa.py#L114)  PreviousScale.prepare

① 同请求已确认的前驱行尺度，换槽必须核身份。② 固定传输损坏独立启用。

② [`service_projection.py:50`](../fault_injection/b3/service_projection.py#L50)  transform_projection   /   [`quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75)  invoke_qmm

A 类提前反量化与 C 类核内同步无可替换在线点。F36 只作固定倍率对照。

### 清理与验收

请求结束或清理即丢弃 History，禁止串请求。31-A 提前反量化尚无独立公开实现。31-C 是融合核写回与归约同步问题，见独立规范。两者均不能靠 F36 代验。

W6 双入口共 12 代，两秩消费 528 次。恢复文本与基线相同 11 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-32"></a>

## #32  视觉图块输入低精度往返

> 批次 5c     /     操作数精度损失     /     算子边界等价近似     /     1 个操作

`vision.input_quant`     Role  `image_patches`

首层投影前的图像补丁经历一次低精度转换。

### 注入方法与保持量

将私有图块输入转换为 FP8 E4M3FN，再回到原计算类型。让原生卷积或无偏置线性投影读取。Muse 两种精度均用 224×224 PNG 产生 256 个补丁。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | visual.patch_embed.proj | visual.position_add | 通过<br>q60 |
| Muse W8A8 | vision_encoder.conv1_linear | ln_pre（约） | 通过<br>w860 |
| Muse BF16 | vision_encoder.conv1_linear | ln_pre（约） | 通过<br>bf60 |
| V4.1 | vision.patch_embed.proj | vision.blocks.0.norm1 | 仅镜像和 CPU |

### 实现位置与可选注入点

[`service_visual_ops.py:28`](../fault_injection/b3/service_visual_ops.py#L28)  e4m3fn_inputs   /   [`service_visual.py:92`](../fault_injection/b3/service_visual.py#L92)  Visual.project   /   [`bindings/outputs.py:164`](../fault_injection/b3/bindings/outputs.py#L164)  Outputs.patch

Conv3d 或线性图块输入。保留原权重、图块次序与首个下游读者。

### 清理与验收

核实图像序号、位置加法或 ln_pre。归还原输入，排空并重置编码器和前缀。V4.1 语言缩模没有视觉塔。

W6 双入口共 6 代，两秩消费 12 次。恢复文本与基线相同 5 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-37"></a>

## #37  量化舍入方向偏差

> 批次 1     /     数值编码与重量化     /     算子边界等价近似     /     1 个操作

`quant.rounding_bias`     Role  `projection`

向下取整会使量化误差持续偏向负值。

### 注入方法与保持量

只选能复算出原最近舍入码的元素，保持 s 不变，改用 q′ = sat8(floor(x / s))。例如 −1.2 向下取整得到 −2，向零截断得到 −1。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>q60 |
| Muse W8A8 | L0.self_attn.qkv_proj | npu_quant_matmul（约） | 通过<br>w860 |
| Muse BF16 | 无整数量化投影 | 无在线读者 | 不适用 |
| V4.1 | L1.self_attn.indexer.wq_b | npu_quant_matmul（约） | 通过<br>v60 |

### 实现位置与可选注入点

[`service_projection.py:50`](../fault_injection/b3/service_projection.py#L50)  transform_projection   /   [`quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75)  invoke_qmm

仅动态 INT8 投影。负数反例区分向下取整和截向零，不改原始浮点输入。

### 清理与验收

核验可复算掩码、未选中元素与源尺度，真实 QMM 读后释放临时码并撤钩。

W6 双入口共 6 代，两秩消费 264 次。恢复文本与基线相同 6 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-38"></a>

## #38  跨卡求和前的本地量化误差

> 批次 5c     /     通信数据错误     /     算子边界等价近似     /     1 个操作

`comm.allreduce_quant.entry`     Role  `tp_local_quant_sum`

各秩的行并行部分和在汇聚前经过低精度压缩，误差会进入跨卡总和。

### 注入方法与保持量

仅对业务 TP SUM 的 BF16 局部量取 s = max(abs(x)) / 127，最近偶数舍入为 INT8，再反量化为 BF16，交给原生 all_reduce。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn.o_proj | TP SUM<br>mlp_hyper_connection.combine_and_mix.prev_block_output | 通过<br>q60 |
| Muse W8A8 | L0.self_attn.o_proj | tp_group.all_reduce（约） | 通过<br>w860 |
| Muse BF16 | L0.self_attn.o_proj | tp_group.all_reduce（约） | 通过<br>bf60 |
| V4.1 | L0.self_attn.wo_b | TP SUM<br>hc_post.x | 通过<br>v60 |

### 实现位置与可选注入点

[`service_tp_operand.py:58`](../fault_injection/b3/service_tp_operand.py#L58)  prepare   /   [`service_tp_operand.py:133`](../fault_injection/b3/service_tp_operand.py#L133)  decide   /   [`service_tp_sum.py:156`](../fault_injection/b3/service_tp_sum.py#L156)  TPSum.collective   /   [`bindings/decoder.py:222`](../fault_injection/b3/bindings/decoder.py#L222)  Decoder.reduce

行并行 o_proj 或 wo_b。仅真实 TP SUM，排除辅助 MAX、无关 DP/EP 通信与 TP1。

### 清理与验收

逐秩记录尺度和汇聚后读者，排除尺度 MAX 及无关通信。归还私有发送实参。通信库保持原状。

W6 双入口共 8 代，两秩消费 120 次。恢复文本与基线相同 8 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-39"></a>

## #39  矩阵乘累加范围异常

> 批次 5a     /     中间精度与溢出     /     输出效果代理     /     1 个操作

`matmul.accumulation_range`     Role  `matmul_inputs`

单项有限且精确和为零的内积，在有限精度累加时仍可能产生非有限值。

### 注入方法与保持量

全部行有效时为原生 BF16 GEMM 构造全 K 抵消实参，前半段部分积为正、后半段为负。保留真实 GEMM 返回值。Muse BF16 末层 o_proj 样本记录 6,656 个 +inf。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | language_model.lm_head | 原生 GEMM<br>logits_processor._gather_logits | 通过<br>q60 |
| Muse W8A8 | 超出操作数预算 | 无在线读者 | 不适用 |
| Muse BF16 | L3.self_attn.o_proj | 原生 GEMM<br>linear（约） | 通过<br>bf60 |
| V4.1 | L0.self_attn.wo_b | 原生 GEMM<br>wo_b.all_reduce | 通过<br>v60 |

### 实现位置与可选注入点

[`service_matmul_call.py:61`](../fault_injection/b3/service_matmul_call.py#L61)  OperandCall.prepare   /   [`service_matmul_ops.py:73`](../fault_injection/b3/service_matmul_ops.py#L73)  cancellation_vectors   /   [`service_matmul_v41.py:130`](../fault_injection/b3/service_matmul_v41.py#L130)  V41Range.apply   /   [`bindings/projections.py:171`](../fault_injection/b3/bindings/projections.py#L171)  Projections.linear_apply

按模型切换 head_gemm、bf16_gemm 或 output_gemm。必须是可见 BF16 GEMM 并核临时内存。

### 清理与验收

检查原始输入及持久权重，归还私有实参。该结果不能证明累加寄存器损坏。Muse W8A8 的 o_proj 为 QMM，词表超 512 MiB 运算预算。

W6 双入口共 6 代，两秩消费 36 次。恢复文本与基线相同 5 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-40"></a>

## #40  同页缓存更新错槽

> 批次 3     /     写入目的错误     /     算子边界等价近似     /     1 个操作

`kv.misdirect.in_block`     Role  `main_cache`

新 K/V 覆盖前一个历史位置，本应写入的新槽残留旧内容。

### 注入方法与保持量

同请求同一物理页具备两步可核实历史时，用前两步内容预置新槽，把本步新值放到前一槽。MLA 按联合行处理。跨页、跨请求或历史不足时跳过。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn | generic_block_sparse_attention | 通过<br>q60 |
| Muse W8A8 | L0.self_attn | attn.impl.forward（约） | 通过<br>w860 / w803 |
| Muse BF16 | L0.self_attn | attn.impl.forward（约） | 通过<br>bf60 |
| V4.1 | L0.self_attn | npu_sparse_flash_mla | 通过<br>v60 |

### 实现位置与可选注入点

[`bindings/paged.py:89`](../fault_injection/b3/bindings/paged.py#L89)  addresses   /   [`bindings/paged.py:119`](../fault_injection/b3/bindings/paged.py#L119)  changes   /   [`service_qsa_pages.py:192`](../fault_injection/b3/service_qsa_pages.py#L192)  main_rows   /   [`service_swa_write.py:130`](../fault_injection/b3/service_swa_write.py#L130)  JointWrite.route_joint

只在同请求同页相邻槽成立时错写。跨页、回收、索引池冲突或无历史均不能替代。

### 清理与验收

核验真实两槽地址、所有权和注意力读者，返回前恢复原字节，停注失效前缀缓存。历史 previous_seed 对照不另计。

W6 双入口共 10 代，两秩消费 524 次。恢复文本与基线相同 9 代。按 cycles.csv 中该行所有公开名合并，含复测。

<a id="row-41"></a>

## #41  缓存尾列清零

> 批次 4 后补验     /     存储内容损坏     /     原机理一致     /     1 个操作

`kv.tail_corruption`     Role  `main_cache`

尾块掩码或搬运对齐异常使已发布缓存末端丢失。

### 注入方法与保持量

发布后、注意力核读取前，按受审核的头宽将标准 V 的逐头尾 32 列或 MLA 联合行的尾部置零。区分本地分片和复制槽。

### 四模型绑定与首读

| 模型 | W6 注入位置或限制 | 实际读者或契约读者 | 124 结果与窗口 |
| --- | --- | --- | --- |
| Qwen4 | L3.self_attn | generic_block_sparse_attention | 通过<br>q60 |
| Muse W8A8 | L0.self_attn | attn.impl.forward（约） | 通过<br>w860 / w803 |
| Muse BF16 | L0.self_attn | attn.impl.forward（约） | 通过<br>bf60 |
| V4.1 | L0.self_attn | npu_sparse_flash_mla | 通过<br>v03 |

### 实现位置与可选注入点

[`bindings/paged.py:119`](../fault_injection/b3/bindings/paged.py#L119)  changes   /   [`bindings/paged.py:138`](../fault_injection/b3/bindings/paged.py#L138)  temporary   /   [`service_tail.py:90`](../fault_injection/b3/service_tail.py#L90)  TailLease.call   /   [`service_v41_cache.py:153`](../fault_injection/b3/service_v41_cache.py#L153)  V41Cache.execute

标准分页逐头 V 尾列、QSA 主池或联合槽尾部。原址还原并核未选列与读取范围。

### 清理与验收

保留其他列，验证真实读取消费后立即逐位归还刚发布的字节，检查复制组与清理摘要。第 4 批后补验，主标签为存储内容损坏。

W6 双入口共 10 代，两秩消费 152 次。恢复文本与基线相同 8 代。按 cycles.csv 中该行所有公开名合并，含复测。

## 核内离线诊断

> 本节各项在所有模型均无正式公开命令、Role、在线写者、首读函数或可切换注入点。以下列出正确的调查入口。

<a id="row-33"></a>

### #33  分页解码内部累加

5b     /     归约与分区错误     /     核内离线诊断

分页注意力核跨页块归约时产生累加差异。固定输入和页表，独立比较参考累加与分页内核输出。仅限核内离线诊断。无在线首读或恢复命令。

核查　分页核分块与片内归约。见 docs/PRECISION_41_TAXONOMY.md 第 33 行。

<a id="row-34"></a>

### #34  图融合内部精度差异

5a     /     中间精度与溢出     /     核内离线诊断

图编译器融合和重排改变了中间有限精度计算。保留图、编译参数和相同输入，对照融合前后结果。eager 路径不提供该核内读边，离线记录。

核查　融合图与非融合精度对照。见 docs/PRECISION_41_TAXONOMY.md 第 34 行。

<a id="row-35"></a>

### #35  形状改变分块与浮点累加顺序

5b     /     归约与分区错误     /     核内离线诊断

相同数值在不同批量或序列形状下触发不同 tiling 和并行粒度。固定有效值，对照形状、分块计划与核内归约顺序。离线保留对照数据，不能从最终输出直接认定根因。

核查　输入形状与分块顺序。见 docs/PRECISION_41_TAXONOMY.md 第 35 行。

W6 diagnostics.csv 同列 31-C 核内子例，不增主行。诊断结果不能映射成精准运行时命令。

## 配置与独立工具

> 本节各项在所有模型均无正式公开命令、Role、在线写者、首读函数或可切换注入点。以下列出正确的调查入口。

<a id="row-1"></a>

### #1  RoPE 伸缩配置错误

范围     /     配置和制品错误     /     配置或部署范围外

启动时的 rope_scaling 与训练约定不符，位置角度随长度偏离。对照模型配置和长上下文基准。用正确配置重建实例后复测。#6、#22 只验证运行时索引。配置由加载器读取，四模型均无在线注入点。

核查　模型 config 与 RoPE 参数。见 docs/PRECISION_41_TAXONOMY.md 第 1 行。

<a id="row-4"></a>

### #4  离线校准集失配

范围     /     配置和制品错误     /     配置或部署范围外

校准样本偏离生产分布，权重制品携带不合适的量化尺度。固定模型和评估集，替换校准集后重新量化。恢复已批准的制品并核验摘要。制品生成环节负责。#2、#12、#21 不能代验校准质量。

核查　校准制品与量化描述。见 docs/PRECISION_41_TAXONOMY.md 第 4 行。

<a id="row-5"></a>

### #5  模型缺少所需 RoPE 形态

范围     /     配置和制品错误     /     配置或部署范围外

实现或静态配置缺少训练时使用的位置编码变体。对照框架支持列表、配置与长序列行为，修复模型实现或配置后重启。模型构造阶段处理，无在线首读者。

核查　模型旋转结构与层族。见 docs/PRECISION_41_TAXONOMY.md 第 5 行。

<a id="row-25"></a>

### #25  独立 HCCL 通信故障

范围     /     通信数据错误     /     配置或部署范围外

链路丢包、超时等问题由独立通信工具处理。用通信测试的链路证据定位，按该工具的流程恢复。#38 只改变求和前的数值，无法覆盖链路问题。

核查　独立通信诊断，不能用 #38 代验。见 docs/PRECISION_41_TAXONOMY.md 第 25 行。

## 同源条目与平台条件

> 本节各项在所有模型均无正式公开命令、Role、在线写者、首读函数或可切换注入点。以下列出正确的调查入口。

<a id="row-27"></a>

### #27  与 #15 同源的别名缺陷

范围     /     存储别名错误     /     配置或部署范围外

原始条目描述了同一种临时别名更新丢失。复用 #15 的读写和恢复证据，按实际结构判定适用性。四模型均不增加第二个操作。

核查　复用 #15 的 service_alias.py 与别名读者，按原命令验收。见 docs/PRECISION_41_TAXONOMY.md 第 27 行。

<a id="row-29"></a>

### #29  特定硬件条件下的缺陷

范围     /     配置和制品错误     /     配置或部署范围外

问题依赖特定设备或指令路径，例如 310P 条件。在匹配设备、驱动与精度的独立环境复核，恢复原设备配置。不能将 910B 上的软件改值认作硬件缺陷。

核查　硬件预检与实际分派。见 docs/PRECISION_41_TAXONOMY.md 第 29 行。

<a id="row-36"></a>

### #36  BIOS 部署配置

范围     /     配置和制品错误     /     配置或部署范围外

宿主机 BIOS、NUMA 或电源管理不在推理进程内。由运维核验配置基线和变更记录，按平台流程恢复。模型中没有相应生产者或首读者。

核查　平台固件与配置变更记录。见 docs/PRECISION_41_TAXONOMY.md 第 36 行。

## 第 5 个模型怎样接入

> 只有物理布局、分片、生产者与首读者都能由注册表表达时，才能只增补一份 JSON。静态检查不授予现场许可。

### 在对应版本源码根目录生成草稿

准备独立空目录 /review，APPROVED_WHEEL 指向已核验的配套 wheel。W8 包也分发 tools/model_manifest 和 examples。新模型先比对标准 Llama 示例。

```bash
python -m pip install --no-index --no-deps --target /review/site "$APPROVED_WHEEL"
python -I -B tools/model_manifest --site /review/site draft /models/fifth \
  --profile custom_hybrid --output /review/fifth.model.json \
  --report /review/draft.json
```

只读 config.json。可补充量化说明与标准或量化索引。双索引须映射一致。工具不打开分片，不执行模型代码。可用 --reference 限定参考清单，用 --modules 传入可信 CPU 实例的 module_tree(model) 结果，并保留别名。

| 核对对象 | 定稿条件 |
| --- | --- |
| identity 与 geometry | 核验外层、文本架构、层数、头数、层型数组、来源层及索引共享。同名 full_attention 可能对应完全不同的运行分支。 |
| projection 与 paths | 核对 families、binding_groups、Q/K/V 各自的 weight、scale、offset 及零偏移实值。paths.capabilities 引用物理投影族。 |
| layer_roles.roles | 全部 18 个槽位声明 scope、path、reader、adapters 与层族，缺结构用 null 或 not_applicable，证据不足用 blocked。 |
| 审核与授权 | 保留 dcat.model.1、revision=2、projection.metadata_policy=audit_only。独立审批原文件 SHA256 后复验。 |

```bash
python -I -B tools/model_manifest --site /review/site check /review/fifth.model.json \
  --expected-sha256 "$APPROVED_SHA256" --metadata /models/fifth \
  --report /review/check.json
```

返回 0 后逐项检查 Selection、validate_roles、candidates、proposal、errors、todo 和 qualification_granted=false。返回 2 时修复草稿。先省略 permit 做只读发现，再逐项授权并重启验证。

## 新算子契约与 31-C 的接入边界

### 张量边界可见时

在 service_catalogue.py 定义数学动作、保持量、首读和恢复，复用已有 Role 并同步 b3_public_names.py。仅在现有 ABI 无法表达时于 bindings 内扩展 BranchAdapter。清单禁止执行回调或按模型名选择实现。

复核 patch 覆写、硬件分派、拓扑和真实消费。更新 contract_trace.product、implementation_map 的 PRIMARY、SECONDARY 与 locations()。测试分支漂移、缺秩、未命中和失败恢复。两套 CLI 与 CFE 分代核验，构建两次比较字节，补齐离库、镜像和实卡证据。

### 31-C 仅有独立算子对照

A2 的 A8W4 MSD 专家 W13 在 grouped_matmul_swiglu_quant_v2 内部先写回 SwiGLU，再按行归约绝对值。同步缺失可能同时破坏 INT8 码与 FP32 尺度。固定路由、合成输入的隔离试验不能证明设备逐周期时序、历史根因或在线命中。

| 受控阶段 | Native Provider 验收要求 |
| --- | --- |
| 构建 | 固定 CANN、SoC、编译器、ABI、tiling、差异和输入。分别构建参考与试验 Custom OPP/DSO，独立加载。禁止替换现场 CANN 或并入通用 wheel。 |
| 启动 S2 | 每秩核实实际路径、build-id、摘要、导出符号、签名、设备核与分派。只读发现不启用。错库、错版本或缺边拒绝。 |
| 启用 | 私有 SHM 记录 owner、generation、rank、hit_budget。全员准备后原子预留。TLS 仅传调用上下文，未授权、重入和超额走原路径。 |
| 异步结算 | 不可变代号和预留号绑定执行流与完成事件。分记预留、提交、完成、首读、失配和失败。完成不明不得复用额度。 |
| 停注 | 关新预留，排空后解绑并收回 SHM/TLS。核验原址、缓存、迟到事件和重复 clean。恢复不明即关流隔离。 |

验收须有未启用基线、故障、修复、超额和跨代反例及全员停注复验。依据 EXTENDING_MODELS_AND_FAULTS.md 第三节。当前 31-C 没有在线命令。

## 分页 KV 的两个独立误判

87 A3 的 Muse BF16 完整 52 层在 TP4 上首轮通过 17/21。其余 #14、#28、#40、#41 经过同一条分页路径。先确认本次读者的长度，再决定哪些复制头应当一致。

### 地址按实际消费者反查

FIA 读取冻结的 seq_lens_list，PA 使用 seq_lens。对非滑窗层结合 using_paged_attention 的真实分派判定。seq_lens_cpu、seq_lens_gpu 等仅作镜像诊断。取当前流阻塞回读的槽与块表，禁止把任意镜像默认为长度真源。

例如块长 128，L=129，物理块表为 [7,19]。末词逻辑位置 128，实际槽为 19×128+0=2432。若误读 L=128 就会期待余数 127，引发 PAGED_SLOT。地址吻合后仍要校验可见区、页号范围、末页和块表唯一性。

### 复制一致性与本秩恢复

32Q/2KV、TP4 下每秩 8Q/1KV。按 TP 组内部顺序分 [0,1] 与 [2,3]，不同 KV 头之间不能比较。W12 在复制组内只对齐步身份、分片、布局与有限性。哈希不同才分块记录 max_abs、max_rel、max_ulp。浮点差异不参与拒绝判定。#40 任一秩缺少可区分的相邻槽时全组跳过。

14 跨 INT4 量化阈值时以各自原始 K 重算并核实写后离散映射。#28 只改私有输出，验证输入页不变。#40 核相邻两槽，#41 核每头尾列。本秩读后恢复与写前原件逐字节一致，不允许浮点容差。

### 两轮蓝区验证分别计数

内测 100 代含 0.32/0.35 双开与双关的 32 代分页正例、60 代其他正例和 8 代定向反例。92 个正例零失败，8 个反例按设计产生拒绝计数。全 100 代完成 clean。前缀缓存明确关闭可跳过重置，未知状态必须阻断。

W8 另有 16 代双开分页实测，832 对通过。124 的四层单对可复现 TP4 的一对复制头。87 双对、52 层的修复后结果应独立核验，不能把首轮结果改写成同包 21/21。

依据 muse87-bf16-async-20261228/DIAGNOSIS.md、cycles.csv 与 W8 pairs.csv。以上为历史数据。W12 在本秩核对源张量与物理槽位，并在全 TP 组核对步身份、分区、布局与有限性。仅凭复制值差异不能识别错头。

## W9 的六个实卡窗口

> 0.5.0.dev2026122902 验证合法 DP × TP 与可选 EP 的发现和执行。六套无卡镜像检查 84 个布局。下表只统计 124 两张 910B4 上的同一 wheel。

| 模型 | Runner 与并行域 | 精准代 | 消费数 | 恢复同文 |
| --- | --- | --- | --- | --- |
| V4.1 四层 | 0.35 MRv2，DP2×TP1/EP2 | 58 | 1,044 | 51/58 |
| V4.1 四层 | 0.35 MRv2，DP1×TP2/EP2 | 62 | 484 | 62/62 |
| V4.1 四层 | 0.32 MRv1，DP1×TP2/EP2 | 24 | 252 | 24/24 |
| Muse BF16 四层 | 0.32 MRv2，TP2 | 8 | 832 | 8/8 |
| Muse BF16 四层 | 0.35 MRv2，TP2 | 8 | 832 | 8/8 |
| Qwen4 真权重 | 开发栈，DP2×TP1/EP2 | 8 | 144 | 0/8 |

### 怎样读 168 代与 6 代

精准 168 代均有实际首读，失败、拒绝均为零。两入口分别验证 V4.1 0.35 的 TP2 适用 31 项与双 DP 适用 29 项，均含单独授权的专家码字变体。TP1 不计真实 TP 归约。另有 6 代通用验证，两场景各自核回执。

50 个本地快照合计 67,588,096 字节，含 12 份 W4A8 W13。停注的 hooks、leases、bindings、owners 均归零。153/168 代恢复同文。V4.1 双 DP 有 7 代、Qwen4 有 8 代文本不同，独立对照只解释了部分现象。

### 可以迁移哪些结论

V4.1 使用原层 0、2、20、21 与 64 个路由专家的四层 dummy。专家为 INT32 打包 W4A8_DYNAMIC，索引 wq_b 为 W8A8_DYNAMIC。实际通信是 AllGather。未覆盖完整视觉塔、长位置、八 die HCCL、Engram 卸载与全量 1214-w4a8 权重。

86 Qwen4 DP2×TP2/EP4 与 87 V4.1 DP2×TP4/EP8 属合法目标布局。精准线仍须现场按角色验证。场景 3 的通过记录独立保存。

来源　W9 README.md、topologies.csv、cycles.csv、recovery.csv 与 verification.json。各行消费计量单位不同。

当前宿主目录见 [44 条映射](TOOLREPOSITORY_INTEGRATION.md#aliases)。A5 的格式、模拟周期与物理签认请见 [Ascend950](A5_ADAPTATION.md)。
