# .87 / 0.30 契约工作量估算

这是源码审查后的工作预算，未做 .87 现场绑定，不是可用性或重编需求的实测结论。

|类别|契约数|含义|
|---|---:|---|
|可直接复用候选|6|协议未见需要改写；仍须绑定现场角色/schema/对象。|
|调参数/契约复审|17|参数、行/页、词表、流与控制关系重核；包含 M05 已处理而现场待确认的分支。|
|同层换位置/分支复审|4|GDN、视觉、MLA、TP 路由；无同层可观察边界则不支持。|
|先查 ABI，必要时重编|2|HCCL 与 postwrite；已确认必须重编的数量目前为0。|
|未知，先核前提|9|alias、错槽、Native读完成、固定宽度、权重/ACL布局等。前提不满足应判不可用，不产生适配承诺。|

**实际安排：38 个契约做一次只读普查；其中21个优先复审参数或执行位置，2个先查ABI，9个先判前提，6个作为可复用候选。** 这是按共享协议预算，不是65项分别开发。现场数据回来后可能从“要调整”降为复用，也可能因缺前提转为不适用。M05 已有 Prepared 七类、norm 等分支，不把已有工作再算成从零实现。

13个拒绝的源码守卫映射到11个共享契约，表在下方。这是已知源码阻塞的归属；不包括模型前提、二进制schema、并行布局和真实消费者的未知项，因此不能据此保证只改11处或只审13个入口。

附件39839cdc修订：C20页屏障移出公共底座，TP8页协议缺证只阻止KV。其余项是否可开启仍取决于C23/C36/C37/C38和各自契约/模型前提；.87未做本轮现场验证，不能宣称已解锁。公开源码一致不覆盖torch_npu/CANN二进制、插件和实际启动选项。

|契约|预算类别|依据与待核事项|
|---|---|---|
|C01 真实模块返回替换|可直接复用候选|M05 的模块返回协议可保留；.87 实际角色/返回边界未知。隐藏融合边界不自动下沉。|
|C02 结果到数值消费者的关联|可直接复用候选|复制链与数值消费区别可复用；新二进制 schema/alias 必须采实物，名字不能放行。|
|C03 不透明 GDN 数值读取|同层换位置/分支复审|0.30 DeviceOperator 由硬件工厂选 adaptor；在同一消费观测层重定位实际 reader。没有 GDN 时不强加依赖。|
|C04 量化线性调用及输入角色|调参数/契约复审|apply 可接 PreparedLinearInput；需选真实浮点 producer。M05 未开放 input_gain 的 Prepared 路径。|
|C05 真实 DynamicQuant→QMM 配对|调参数/契约复审|0.30 scale squeeze、output dtype 与 output unsqueeze；M05 已处理已审定七类，.87 需证实实际量化路径。|
|C06 Prepared 浮点生产与一次消费|调参数/契约复审|M05 已有真实浮点 producer ledger；需审该部署 prepare/apply 关联和分支覆盖，不从零重写。|
|C07 真实 QMM 返回的替换|调参数/契约复审|输出形状/消费者关联受 Prepared/unsqueeze 影响；row39 保持当前范围，不借此修其故障数学。|
|C08 LM-head 实际矩阵乘边界|调参数/契约复审|三份词表硬 SHA 不匹配；核对 shard、参数角色、真实 linear 与派生权重，不仅更换 SHA。|
|C09 汇总 logits 到实际采样|调参数/契约复审|0.30 compute_logits/sample_tokens 的实际请求行/分离采样需绑定；V4 实际 gathered 词表未知。|
|C10 真实视觉 Conv3d 参数与消费|同层换位置/分支复审|以实际 forward_oot/卷积数据流重新定位；若实际为 linear 且没有所需 Conv3d，现配方不可用，不自动换数学实现。|
|C11 天然 attention base/view 丢写边界|未知/先核前提|V4 是否存在天然 base/view/output 丢写边界未知；模块返回替换不能替代 alias 机理。|
|C12 实际 FIA 返回边界|可直接复用候选|公开 FIA 入口已有可审分支；.87 是否执行 FIA、有效行与返回结构待观测。|
|C13 融合 QKV RoPE 的参数消费|调参数/契约复审|M-RoPE positions 展开/cache dtype-device；已有审定分支可复用。V4 无该前提时不是待写 adapter。|
|C14 MLA 预处理内 Q/K rotary 消费|同层换位置/分支复审|MLA preprocess 新增 written_kv，非空绕过 K writer；同层寻找真正消费点，不吞掉新增参数。|
|C15 pre-RoPE 量化参考的只读重算|调参数/契约复审|pre-RoPE 参考需证明与真实 fused 输入同源；不是仅有同名 cache 即可。|
|C16 实际新 K/V 写入边界|调参数/契约复审|PCP gather 与临时 slot_mapping/actual_tokens 改变角色；.87 cache/MLA 前提先普查，不放宽 ND/BF16 条件。|
|C17 调度请求到 token/slot/page 的拥有者关联|调参数/契约复审|Engine notice 到 rank/request/slot/page 的生命周期关系需要重审，不借用 Qwen TP2 映射。|
|C18 FIA 对真实 KV 的读取|调参数/契约复审|FIA 完整 schema、cache 指针和 blocktable/长度在新二进制现场重核。|
|C19 paged-attention 对真实 KV 的读取|调参数/契约复审|paged-attention/splitfuse 分支需独立参数/读取证明；不能扩展 row41 的 FIA-only 契约。|
|C20 页释放前 drain/restore/free 协议|调参数/契约复审|三份 Engine/Scheduler/KVManager 硬 SHA 拒绝；TP2/同步屏障限制还需独立解决。当前 .87 TP8+EP 全部署不能开启。|
|C21 writer 完成后的同请求错槽写|未知/先核前提|V4 cache 形态与同主可用目的槽未知；不把压缩 cache 强行当 K/V 四维布局。|
|C22 真实随机噪声 division 边界|调参数/契约复审|噪声改在 global_stream 生成，需保留 wait/record_stream 顺序；division 仍有，源码守卫却拒绝。|
|C23 实际 TP 组与全 rank 元数据协议|调参数/契约复审|TP 两份源码契约拒绝；绑定实际 TP/EP/CP 成员和元数据交换，不用 world_size=8 代替组证据。|
|C24 TP all_reduce 真实发送入口|同层换位置/分支复审|GroupCoordinator→custom-op/device communicator 可能换路径；同层实际 collective 数据流决定可见边界。|
|C25 Native HcclAllReduce arm→call→disarm|查 ABI；不符才重编|复用 M5-r2 HCCL 库/构建工具先查 ABI、依赖和符号；仅不兼容时重编。真实 HCCL 拦截还需现场命中。|
|C26 有主区域 acquire/submit ABI|查 ABI；不符才重编|复用 postwrite 库先查 ABI/符号/驱动设备；仅不兼容时重编。无设备 dlopen 不能证明 live storage 安全。|
|C27 consumed→restore→release ABI|未知/先核前提|Native consumed/event/version/restore 在 V4 的实际并发生命周期未知；不以临时 Tensor.copy_ 替代证明。|
|C28 row20 同 storage 临时输入覆盖|未知/先核前提|V4 的实际 norm 源与 DQ 输入等宽、BF16、连续独立等前提未证实；Prepared 路径当前拒绝。|
|C29 FIA 全部有效行捕获|未知/先核前提|V4 的 FIA 全有效行输出以及同层/同帧关联未证实；MoE 模块7行/8行观察不能代替 attention 数据。|
|C30 row26 residual 整块临时覆盖|未知/先核前提|现配方固定 FIA3072/residual5120、T≤3276；不满足即 unavailable；改宽度/范围需新版本，不算普通适配。|
|C31 row41 post-writer V 尾部短租约|未知/先核前提|V4 独立 V cache、单 decode token、尾32列/head 和 FIA reader 未证实；不因有 cache 属性就放行。|
|C32 INT8 实权重的物理区域写入|未知/先核前提|INT8 权重格式/物理存储/全部 full-attention o_proj 角色未证实；不是 W8A8 或非 INT8 则不可用。|
|C33 ND scale/词表分片写入|调参数/契约复审|词表归属与 ND scale 的参数角色需重核，三份词表守卫纳入统一契约；缺 scale/untied ND 前提直接不可用。|
|C34 物理存储快照及 ACL 恢复|未知/先核前提|不需要自建.so但直接依赖 ACL ABI 和物理布局；现场分配/恢复尚未知，不能称 Native 无关。|
|C35 ND 子区域快照与恢复|可直接复用候选|ND 区域恢复协议可保留；C33 必须先证明同身份、非共享及读完成。|
|C36 真实执行步/采样/请求帧|调参数/契约复审|真实执行步/采样与请求元数据的读取需绑定0.30；空步和 padding 不计故障调用。|
|C37 宿主入口与全局绑定所有权|可直接复用候选|严格 bound-self/function 和所属绑定协议保留；需要部署注册表接线，插件实际包装仍现场检查。|
|C38 clean/fence/audit 的统一关闭协议|可直接复用候选|现有标准关闭顺序复用；关联子契约/全rank恢复没通过时不能报告可继续服务。|

## 拒绝守卫到共享契约（内部审计）

|守卫|契约|
|---|---|
|sampling.exponential|C22|
|gdn.device|C03|
|tp.parallel_state|C23, C24, C25|
|tp.communicator|C23, C24, C25|
|engine.step|C17, C20, C36|
|engine.free_request|C20|
|engine.free|C20|
|lm.vocab|C08, C33|
|lm.ascend_vocab|C08, C33|
|lm.utils|C08, C33|
|mla.backend|C14|
|mla.rotary|C14|
|mla.model|C14|

来源：[逐契约定义与源码引用](entry-contract-catalog.md)、[原始审计](entry-inventory.json)。预算 JSON：[onsite87-contract-work.json](onsite87-contract-work.json)。

V4 MoE 的 post-prepare FUSED_MC2/MC2/ALLTOALL 契约仍是独立候选草稿，不计入当前65名的38契约。公共8与库行13的新增能力不得通过扩大本清单混入；它们保留原现场观测与单独批准流程。
